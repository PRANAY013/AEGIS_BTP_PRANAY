#!/usr/bin/env python3
"""Live smoke check against the configured real provider (e.g. Groq).

Run from the repo root after putting credentials in ``.env``:

    python scripts/live_check.py

It makes a small number of real API calls and verifies:
  1. small_model basic completion
  2. large_model basic completion
  3. multi-turn system/user/assistant/user context is forwarded
  4. tool schema + forced tool_choice returns parseable tool_calls
  5. the same tool call through Gateway.chat is cached (exact hit, 0 tokens/cost)
  6. response_format JSON mode is accepted (warning only if provider rejects it)

Exit code is non-zero if any required check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from aegis.config import MODEL_PRESETS, AegisConfig, apply_model_preset
from aegis.gateway import Gateway
from aegis.providers import ChatRequest, content_to_text, get_provider
from aegis.schema import CACHE_EXACT_HIT, CACHE_MISS
from aegis.store import TraceStore

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _run(checks: list, name: str, fn) -> bool:
    print(f"[live] {name} ... ", end="", flush=True)
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001 - surface the real failure
        print(f"FAIL: {type(exc).__name__}: {exc}")
        checks.append((name, False, str(exc)))
        return False
    print(f"OK{f' ({detail})' if detail else ''}")
    checks.append((name, True, detail or ""))
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="aegis.toml")
    parser.add_argument("--preset", default=None, choices=sorted(MODEL_PRESETS),
                        help="swap the configured small/large models (e.g. qwen)")
    args = parser.parse_args(argv)

    cfg = AegisConfig.load(args.config)
    if args.preset:
        apply_model_preset(cfg, args.preset)
    print(f"[live] provider={cfg.provider} base_url={cfg.provider_base_url or cfg.local_base_url}")
    print(f"[live] preset={cfg.model_preset or 'custom'} small={cfg.small_model} large={cfg.large_model}")
    if cfg.provider == "mock":
        print("[live] ERROR: config selects the offline mock provider; set "
              "AEGIS_PROVIDER=openai (etc.) in .env", file=sys.stderr)
        return 2
    if cfg.provider in ("openai", "anthropic", "azure") and not os.environ.get("AEGIS_API_KEY"):
        print("[live] ERROR: AEGIS_API_KEY is empty; paste your key into .env "
              "(gitignored) and re-run", file=sys.stderr)
        return 2

    provider = get_provider(cfg)
    checks: list = []
    effort = cfg.reasoning_effort or None

    def small_basic():
        r = provider.complete(ChatRequest(
            model=cfg.small_model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
            max_tokens=128,
            reasoning_effort=effort,
        ))
        text = content_to_text(r.text)
        if not text.strip():
            raise AssertionError(f"empty text (finish_reason={r.finish_reason!r})")
        return f"model={r.model} tokens={r.tokens_in}+{r.tokens_out} text={text[:40]!r}"

    def large_basic():
        r = provider.complete(ChatRequest(
            model=cfg.large_model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
            max_tokens=128,
            reasoning_effort=effort,
        ))
        text = content_to_text(r.text)
        if not text.strip():
            raise AssertionError(f"empty text (finish_reason={r.finish_reason!r})")
        return f"model={r.model} tokens={r.tokens_in}+{r.tokens_out} text={text[:40]!r}"

    def multi_turn():
        r = provider.complete(ChatRequest(
            model=cfg.small_model,
            messages=[
                {"role": "system", "content": "Answer very briefly."},
                {"role": "user", "content": "My favorite number is 42."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "What is my favorite number? Reply with digits only."},
            ],
            temperature=0.0,
            max_tokens=256,
            reasoning_effort=effort,
        ))
        text = content_to_text(r.text)
        if "42" not in text:
            raise AssertionError(f"context not followed: {text!r}")
        return f"text={text[:40]!r}"

    def tool_call():
        r = provider.complete(ChatRequest(
            model=cfg.small_model,
            messages=[{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            tools=[WEATHER_TOOL],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            temperature=0.0,
            max_tokens=256,
            reasoning_effort=effort,
        ))
        if not r.tool_calls:
            raise AssertionError(
                f"no tool_calls (finish_reason={r.finish_reason!r}, text={r.text!r})"
            )
        fn = r.tool_calls[0].get("function", {})
        if fn.get("name") != "get_weather":
            raise AssertionError(f"unexpected tool call: {r.tool_calls!r}")
        return f"tool={fn.get('name')} args={fn.get('arguments')}"

    def gateway_tool_cache():
        with tempfile.TemporaryDirectory() as td:
            live_cfg = cfg
            live_cfg.db_path = os.path.join(td, "live.sqlite")
            live_cfg.default_cache_mode = "exact"
            store = TraceStore(live_cfg.db_path)
            try:
                gw = Gateway(live_cfg, store, provider=provider)
                kwargs = dict(
                    trace_id="live-tr", session_id="live-se", agent_id="live-agent",
                    cache_mode="exact",
                    tools=[WEATHER_TOOL],
                    tool_choice={"type": "function", "function": {"name": "get_weather"}},
                    temperature=0.0,
                    max_tokens=256,
                )
                msgs = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
                first = gw.chat(msgs, **kwargs)
                if first.cache_result != CACHE_MISS:
                    raise AssertionError(f"first call not a miss: {first.cache_result}")
                if not first.response.tool_calls:
                    raise AssertionError("gateway dropped tool_calls")
                second = gw.chat(msgs, **kwargs)
                if second.cache_result != CACHE_EXACT_HIT:
                    raise AssertionError(f"second call not exact hit: {second.cache_result}")
                if second.response.tokens_in or second.response.tokens_out:
                    raise AssertionError("cache hit billed tokens")
                if second.response.tool_calls != first.response.tool_calls:
                    raise AssertionError("cache hit lost tool_calls")
                return (
                    f"route={first.route_chosen} origin={second.origin_route} "
                    f"hit_cost={second.response.cost}"
                )
            finally:
                store.close()

    def json_mode():
        r = provider.complete(ChatRequest(
            model=cfg.small_model,
            messages=[{
                "role": "user",
                "content": 'Return a JSON object with exactly one field "ok": true.',
            }],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=256,
            reasoning_effort=effort,
        ))
        parsed = json.loads(content_to_text(r.text))
        if parsed.get("ok") is not True:
            raise AssertionError(f"unexpected JSON: {parsed!r}")
        return f"json={parsed}"

    required = [
        ("small_model completion", small_basic),
        ("large_model completion", large_basic),
        ("multi-turn context", multi_turn),
        ("tool_calls parsing", tool_call),
        ("gateway exact cache + tools", gateway_tool_cache),
    ]
    for name, fn in required:
        _run(checks, name, fn)

    # Supplier-specific feature: report but do not fail the whole smoke run.
    try:
        print(f"[live] json response_format ... ", end="", flush=True)
        detail = json_mode()
        print(f"OK ({detail})")
        checks.append(("json response_format", True, detail))
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: {type(exc).__name__}: {exc}")
        checks.append(("json response_format", True, f"warning: {exc}"))

    try:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
    except Exception:
        pass

    failed = [c for c in checks if not c[1]]
    print(f"\n[live] {len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print("[live] FAILED: " + ", ".join(c[0] for c in failed), file=sys.stderr)
        return 1
    print("[live] provider + gateway smoke check PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
