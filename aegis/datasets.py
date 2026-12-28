"""Load REAL conversation/agent traces into AEGIS :class:`Scenario` objects.

The offline mock corpora (`workload.generate_workload` / `generate_tier_b`) are
synthetic-by-construction: their duplication and hardness are either dialed
(Tier A) or emergent from a fixed intent bank (Tier B). This module is the
external-validity upgrade — it turns REAL captured traffic (OpenAI-shaped chat
logs or ShareGPT-style conversations) into the same :class:`Scenario` shape the
rest of AEGIS already consumes, so the whole baseline -> treatment -> eval
pipeline can be pointed at genuine data with one command.

Key honesty property (DESIGN.md §11.1): duplication and difficulty are NEVER
injected here. They EMERGE from the real prompts — two identical user turns
across conversations produce identical exact-cache keys, so the measured
cache-hit rate is a property of the data, not a knob. Use :func:`corpus_stats`
to report the natural duplication rate so external validity is stated honestly.

Loading is deterministic: the same JSONL file always yields the same ordered
list of Scenarios. Malformed lines are skipped and counted (logged), never
allowed to crash a run over real, messy data.
"""
from __future__ import annotations

import json
import logging

from .workload import Scenario

logger = logging.getLogger("aegis.datasets")

#: Tier tag for real (externally-sourced) traces — kept distinct from the
#: synthetic "A"/"B"/"C" tiers so the eval never pools real with synthetic.
TIER_REAL = "B-real"

# roles/speaker labels that count as a user turn (-> an llm-step prompt)
_USER_ROLES = {"user", "human"}
_SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


def _content_to_str(value) -> str:
    """Best-effort extraction of a plain-text prompt from a message content field.

    Accepts a plain string, or the newer OpenAI "content parts" list shape
    (``[{"type": "text", "text": "..."}, ...]``). Returns "" for anything with
    no usable text so the caller can skip it.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):  # content-parts array
        parts: list[str] = []
        for p in value:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts).strip()
    return ""


def _normalized_message(role: str, content, extra: dict | None = None) -> dict:
    msg: dict = {"role": role, "content": content}
    if extra:
        for k in ("tool_calls", "tool_call_id", "name"):
            if k in extra and extra[k] is not None:
                msg[k] = extra[k]
    return msg


def _turns_from_record(obj: dict) -> list[dict]:
    """Extract ordered user-turn requests WITH full conversation history.

    Supports two shapes:
      * OpenAI chat:  ``{"messages": [{"role", "content"}, ...]}``
      * ShareGPT:     ``{"conversations": [{"from", "value"}, ...]}``
    Each returned turn is ``{"prompt": str, "messages": [...]}`` where
    ``messages`` is the full prefix up to and including that user turn (system,
    assistant, tool history preserved). Optional evaluation labels on the record
    (``expected``/``expected_answers``) are propagated onto the corresponding
    turn(s) so exact-match oracles can grade real-provider runs. Returns [] if
    unusable.
    """
    raw: list[dict] = []
    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            if not role:
                continue
            raw.append(_normalized_message(role, m.get("content"), m))
    elif isinstance(obj.get("conversations"), list):
        for m in obj["conversations"]:
            if not isinstance(m, dict):
                continue
            src_role = str(m.get("from", "")).lower()
            role = _SHAREGPT_ROLE_MAP.get(src_role, src_role)
            if not role:
                continue
            raw.append(_normalized_message(role, m.get("value"), m))

    turns: list[dict] = []
    history: list[dict] = []
    for m in raw:
        history.append(m)
        if m.get("role") in _USER_ROLES:
            text = _content_to_str(m.get("content"))
            if text:
                turns.append({
                    "prompt": text,
                    "messages": [dict(h) for h in history],
                })

    if turns:
        expected_answers = obj.get("expected_answers")
        expected = obj.get("expected")
        if isinstance(expected_answers, list) and len(expected_answers) == len(turns):
            for turn, value in zip(turns, expected_answers):
                if value is not None:
                    turn["expected"] = str(value)
        elif isinstance(expected, list) and len(expected) == len(turns):
            for turn, value in zip(turns, expected):
                if value is not None:
                    turn["expected"] = str(value)
        elif isinstance(expected, (str, int, float)) and not isinstance(expected, bool):
            # Record-level expected answer belongs to the final user turn.
            turns[-1]["expected"] = str(expected)
    return turns


def _user_prompts_from_record(obj: dict) -> list[str]:
    """Backward-compatible helper: just the ordered user texts."""
    return [t["prompt"] for t in _turns_from_record(obj)]


def _real_scenario(index: int, turns: list[dict] | list[str]) -> Scenario:
    """A minimal ``plan -> llm[, llm ...]`` Scenario for one real conversation.

    One llm step per real user turn, carrying the full multi-turn ``messages``
    history so system/assistant/tool context is preserved at gateway call time.
    Labels carry NO injected signal — duplication is discovered downstream.
    """
    steps: list[dict] = [{"type": "plan", "name": f"real-{index}"}]
    for turn in turns:
        if isinstance(turn, str):
            steps.append({"type": "llm", "prompt": turn})
        else:
            step = {"type": "llm", "prompt": turn["prompt"],
                    "messages": turn["messages"]}
            if turn.get("expected") is not None:
                step["expected"] = turn["expected"]
            steps.append(step)
    labels = {
        # Same shape the mock generator uses, but everything held-out is empty:
        # nothing is planted, so mechanism scoring reports no injected failures
        # and duplication is measured (not recovered against a known key).
        "dup_group": None,
        "hard": None,
        "injected_failures": [],
        "redundant": False,
        "source": "real-trace",
    }
    return Scenario(task=f"real-{index}", steps=steps, tier=TIER_REAL, labels=labels)


def llm_prompts(scenarios) -> list[str]:
    """All llm-step prompts across a scenario list, in order (public helper)."""
    out: list[str] = []
    for sc in scenarios:
        for step in sc.steps:
            if step.get("type") == "llm" and step.get("prompt"):
                out.append(step["prompt"])
    return out


def llm_items(scenarios) -> list[dict]:
    """Structured llm-step items (prompt + full multi-turn messages) in order."""
    out: list[dict] = []
    for sc in scenarios:
        for step in sc.steps:
            if step.get("type") != "llm" or not step.get("prompt"):
                continue
            messages = step.get("messages")
            if not isinstance(messages, list) or not messages:
                messages = [{"role": "user", "content": step["prompt"]}]
            item = {
                "prompt": step["prompt"],
                "messages": [dict(m) for m in messages if isinstance(m, dict)],
            }
            if step.get("expected") is not None:
                item["expected"] = step["expected"]
            out.append(item)
    return out


def load_trace_corpus(path: str) -> list[Scenario]:
    """Load a JSONL trace file into ``Tier B-real`` :class:`Scenario` objects.

    Each line is one conversation, in either the OpenAI ``{"messages": [...]}``
    shape or the ShareGPT ``{"conversations": [...]}`` shape. Every user turn
    becomes an llm step with full multi-turn history on a minimal
    ``plan -> llm`` Scenario.

    Robust and deterministic: blank lines, non-JSON lines, records matching
    neither shape, and records with no user turn are skipped and counted (the
    skip count is logged), so a run over real, messy data never crashes.
    """
    scenarios: list[Scenario] = []
    skipped = 0
    index = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                skipped += 1
                continue
            if not isinstance(obj, dict):
                skipped += 1
                continue
            turns = _turns_from_record(obj)
            if not turns:
                skipped += 1
                continue
            scenarios.append(_real_scenario(index, turns))
            index += 1
    if skipped:
        logger.warning("load_trace_corpus(%s): skipped %d malformed/empty record(s)",
                       path, skipped)
    return scenarios


def corpus_stats(scenarios) -> dict:
    """Measured, honest structure of a real corpus (for external-validity reporting).

    Returns the number of conversations, the number of llm-step prompts, the
    number of UNIQUE prompts, and the NATURAL (measured, not injected)
    duplication rate = ``(n_prompts - n_unique) / n_prompts`` — the fraction of
    prompts that are exact repeats of an earlier one. This is what a semantic
    exact-cache can hit for free; reporting it keeps the headline honest.
    """
    prompts = llm_prompts(scenarios)
    n = len(prompts)
    n_unique = len(set(prompts))
    dup_rate = (n - n_unique) / n if n else 0.0
    return {
        "n_conversations": len(scenarios),
        "n_prompts": n,
        "n_unique_prompts": n_unique,
        "natural_duplication_rate": dup_rate,
        "tier": TIER_REAL,
        "note": ("Duplication is MEASURED from the real prompts, not injected "
                 "(DESIGN.md §11.1); it is the emergent exact-cache opportunity."),
    }
