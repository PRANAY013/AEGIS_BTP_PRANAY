#!/usr/bin/env python3
"""Live smoke run for the simple tool-calling agent through AEGIS Gateway.

Uses the configured real provider (.env). Runs a deterministic local calculator
tool call and prints the result. Exit non-zero on failure.

Swap model family without editing .env:
    python scripts/tool_agent_live.py --preset qwen
    AEGIS_MODEL_PRESET=qwen python scripts/tool_agent_live.py
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile

from aegis.config import MODEL_PRESETS, AegisConfig, apply_model_preset
from aegis.gateway import Gateway
from aegis.providers import get_provider
from aegis.store import TraceStore
from aegis.tool_agent import ToolLoopAgent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="aegis.toml")
    parser.add_argument("--preset", default=None, choices=sorted(MODEL_PRESETS),
                        help="swap the configured small/large models (e.g. qwen)")
    args = parser.parse_args(argv)

    cfg = AegisConfig.load(args.config)
    if args.preset:
        apply_model_preset(cfg, args.preset)
    if cfg.provider == "mock":
        print("ERROR: provider is mock; configure real provider in .env", file=sys.stderr)
        return 2
    if cfg.provider in ("openai", "anthropic", "azure") and not os.environ.get("AEGIS_API_KEY"):
        print("ERROR: AEGIS_API_KEY missing", file=sys.stderr)
        return 2

    print(f"[tool-agent] preset={cfg.model_preset or 'custom'} "
          f"small={cfg.small_model} large={cfg.large_model}")
    provider = get_provider(cfg)
    try:
        with tempfile.TemporaryDirectory() as td:
            cfg.db_path = os.path.join(td, "tool_agent.sqlite")
            store = TraceStore(cfg.db_path)
            try:
                gw = Gateway(cfg, store, provider=provider)
                agent = ToolLoopAgent(gw, store, max_steps=4)
                result = agent.run("Use the calculator tool to compute (17 * 23) + 5. Return only the final number.")
            finally:
                store.close()
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()

    print(f"outcome={result.outcome} steps={result.steps} tool_calls={result.tool_calls_made}")
    print(f"answer={result.answer!r}")
    if result.outcome != "ok" or result.tool_calls_made < 1:
        print("FAILED: expected a completed tool call loop", file=sys.stderr)
        return 1
    if "396" not in (result.answer or ""):
        print("FAILED: expected answer to contain 396", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
