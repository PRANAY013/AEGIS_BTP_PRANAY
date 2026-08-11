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


def _user_prompts_from_record(obj: dict) -> list[str]:
    """Extract the ordered user-turn prompts from one trace record.

    Supports two shapes:
      * OpenAI chat:  ``{"messages": [{"role", "content"}, ...]}``
      * ShareGPT:     ``{"conversations": [{"from", "value"}, ...]}``
    Returns [] if the record matches neither shape or has no user turns.
    """
    prompts: list[str] = []
    if isinstance(obj.get("messages"), list):
        for m in obj["messages"]:
            if not isinstance(m, dict):
                continue
            if str(m.get("role", "")).lower() in _USER_ROLES:
                text = _content_to_str(m.get("content"))
                if text:
                    prompts.append(text)
    elif isinstance(obj.get("conversations"), list):
        for m in obj["conversations"]:
            if not isinstance(m, dict):
                continue
            if str(m.get("from", "")).lower() in _USER_ROLES:
                text = _content_to_str(m.get("value"))
                if text:
                    prompts.append(text)
    return prompts


def _real_scenario(index: int, prompts: list[str]) -> Scenario:
    """A minimal ``plan -> llm[, llm ...]`` Scenario for one real conversation.

    One llm step per real user turn (so multi-turn conversations issue multiple
    gateway calls, exactly like the mock agent's llm steps). Labels carry NO
    injected signal — duplication is discovered downstream from the prompts.
    """
    steps: list[dict] = [{"type": "plan", "name": f"real-{index}"}]
    for prompt in prompts:
        steps.append({"type": "llm", "prompt": prompt})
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


def load_trace_corpus(path: str) -> list[Scenario]:
    """Load a JSONL trace file into ``Tier B-real`` :class:`Scenario` objects.

    Each line is one conversation, in either the OpenAI ``{"messages": [...]}``
    shape or the ShareGPT ``{"conversations": [...]}`` shape. Every user turn
    becomes an llm-step prompt on a minimal ``plan -> llm`` Scenario.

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
            prompts = _user_prompts_from_record(obj)
            if not prompts:
                skipped += 1
                continue
            scenarios.append(_real_scenario(index, prompts))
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
