"""M0 — Workload generator (deterministic, seedable, offline).

Produces *planted-signal* scenarios so the rest of the platform can be checked
for whether it recovers a known signal (DESIGN.md §7 M0, §11.1). Every knob is
deterministic given ``(n, seed)`` so a benchmark is reproducible.

The ground-truth ``labels`` on each :class:`Scenario` (duplication group,
hardness, injected failures, redundancy) are **held out**: the mock agent copies
them into ``trace.meta`` but the miner (M3) and eval (M4) must never read them —
they exist only to *score* the pipeline's discovery, never to feed it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass

from .providers import canonical_answer, content_to_text, prompt_difficulty
from .schema import (
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_LLM,
    KIND_PLAN,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Edge,
    Span,
    Trace,
    new_id,
)

# --- injected-failure kinds (recorded in labels["injected_failures"]) ---
INJECT_REDUNDANT = "redundant_tool"      # duplicate consecutive tool call (prunable + loop)
INJECT_SCHEMA = "schema_violation"       # malformed tool args
INJECT_NO_TERMINATE = "no_terminate"     # runs past the step budget with no terminal llm

_TOPICS = [
    "weather", "algebra", "history", "geography", "sports", "cooking",
    "finance", "biology", "music", "travel", "physics", "cinema",
]
_TOOLS = ["search", "calc", "retrieval"]
_HARD_THRESHOLD = 7  # mirrors providers.MockProvider.HARD_THRESHOLD


@dataclass
class Scenario:
    task: str
    steps: list[dict]      # ordered; each is a plan|tool|llm step (see module docstring)
    tier: str              # "A" (mechanism) | "B" (emergent-structure synthetic) | "C" (adversarial)
    labels: dict           # HELD-OUT ground truth (never fed to M3/M4)


def _calibrate_difficulty(base: str, want_hard: bool) -> str:
    """Append a numeric nonce until ``prompt_difficulty`` lands on the wanted side.

    Deterministic: for a given ``base`` the returned string is always identical,
    so the whole workload stays reproducible. Difficulty is uniform over 0..9,
    so the loop terminates almost immediately.
    """
    prompt = base
    nonce = 0
    while (prompt_difficulty(prompt) >= _HARD_THRESHOLD) != want_hard:
        nonce += 1
        prompt = f"{base} [n={nonce}]"
    return prompt


def _first_llm_prompt(scenario: Scenario) -> str | None:
    for step in scenario.steps:
        if step.get("type") == "llm":
            return step.get("prompt")
    return None


def _base_scenario(i: int, topic: str, prompt: str, tier: str, hard: bool) -> Scenario:
    """A clean plan -> tool -> llm trajectory with no injected failure."""
    tool = _TOOLS[i % len(_TOOLS)]
    steps = [
        {"type": "plan", "name": f"plan-{topic}"},
        {"type": "tool", "tool": tool, "args": {"q": topic}},
        {"type": "llm", "prompt": prompt},
    ]
    labels = {
        "dup_group": None,
        "hard": hard,
        "injected_failures": [],
        "redundant": False,
    }
    return Scenario(task=f"task-{i}-{topic}", steps=steps, tier=tier, labels=labels)


def _inject_failure(scenario: Scenario, kind: str) -> None:
    """Mutate ``scenario`` in place to plant a failure mode + record the label."""
    steps = scenario.steps
    labels = scenario.labels
    if kind == INJECT_REDUNDANT:
        # duplicate the tool step so it appears twice consecutively -> prunable
        # subpath [tool:X, tool:X] and a loop flag at agent runtime.
        tool_idx = next(i for i, s in enumerate(steps) if s.get("type") == "tool")
        dup = {"type": "tool", **{k: v for k, v in steps[tool_idx].items() if k != "type"}}
        steps.insert(tool_idx + 1, dict(dup))
        labels["redundant"] = True
        labels["injected_failures"].append(INJECT_REDUNDANT)
    elif kind == INJECT_SCHEMA:
        # malformed args (not a dict) -> agent flags FLAG_SCHEMA_VIOLATION.
        for s in steps:
            if s.get("type") == "tool":
                s["args"] = None
                break
        labels["injected_failures"].append(INJECT_SCHEMA)
    elif kind == INJECT_NO_TERMINATE:
        # replace the trajectory with a long run of tool steps and NO terminal
        # llm, so the agent exceeds its step budget -> FLAG_NO_TERMINATE + FAIL.
        scenario.steps = [{"type": "plan", "name": "plan-runaway"}] + [
            {"type": "tool", "tool": _TOOLS[j % len(_TOOLS)], "args": {"step": j}}
            for j in range(20)
        ]
        labels["injected_failures"].append(INJECT_NO_TERMINATE)


def generate_workload(
    n: int,
    seed: int = 42,
    duplication: float = 0.3,
    hard_frac: float = 0.3,
    failure_frac: float = 0.1,
    tier: str = "A",
) -> list[Scenario]:
    """Generate ``n`` deterministic scenarios with tunable planted signal.

    - ``duplication``: probability a scenario reuses an earlier scenario's exact
      llm prompt (so the exact cache can hit); reused pairs share a ``dup_group``.
    - ``hard_frac``: probability the llm prompt is calibrated to be "hard"
      (``prompt_difficulty >= 7``), where the small model measurably degrades.
    - ``failure_frac``: probability a failure mode is injected (redundant tool,
      schema violation, or non-termination).

    Reproducible: identical ``(n, seed, ...)`` always yields identical output.
    """
    rng = random.Random(seed)
    scenarios: list[Scenario] = []
    next_group = 0

    for i in range(n):
        topic = _TOPICS[rng.randrange(len(_TOPICS))]

        reuse_src = None
        if scenarios and rng.random() < duplication:
            reuse_src = scenarios[rng.randrange(len(scenarios))]

        if reuse_src is not None:
            # Exact duplicate of an earlier prompt -> guaranteed cache hit.
            prompt = _first_llm_prompt(reuse_src)
            hard = bool(reuse_src.labels["hard"])
            sc = _base_scenario(i, topic, prompt, tier, hard)
            if reuse_src.labels["dup_group"] is None:
                reuse_src.labels["dup_group"] = next_group
                next_group += 1
            sc.labels["dup_group"] = reuse_src.labels["dup_group"]
            scenarios.append(sc)
            continue

        want_hard = rng.random() < hard_frac
        base = f"Q{i}: explain {topic} in one sentence."
        prompt = _calibrate_difficulty(base, want_hard)
        sc = _base_scenario(i, topic, prompt, tier, want_hard)

        if rng.random() < failure_frac:
            kind = rng.choice([INJECT_REDUNDANT, INJECT_SCHEMA, INJECT_NO_TERMINATE])
            _inject_failure(sc, kind)

        scenarios.append(sc)

    return scenarios


def tag_tier(scenarios: list[Scenario], tier: str) -> list[Scenario]:
    """Re-label a batch of scenarios as Tier B (emergent-structure synthetic) or Tier C (adversarial).

    Tier A is what this generator produces; B/C corpora come from elsewhere and
    are simply tagged so the eval never pools tiers (DESIGN.md §11.1).
    """
    for s in scenarios:
        s.tier = tier
    return scenarios


def adversarial_pairs(n: int, seed: int = 42) -> list[tuple[str, str, bool]]:
    """Minimal-pair set for false-hit stress testing (Tier C).

    Returns ``(promptA, promptB, same_answer)`` where near-duplicate strings that
    differ by a number, a negation, or an entity have DIFFERENT correct answers
    (``same_answer=False``) while identical prompts share one (``True``). The
    label is computed from the ground-truth ``canonical_answer`` so it is always
    correct by construction — exactly the trap a semantic cache must not fall in.
    """
    rng = random.Random(seed)
    entities = ["France", "Germany", "Japan", "Brazil", "Canada", "Egypt"]
    antonyms = [("increase", "decrease"), ("pros", "cons"), ("buy", "sell"),
                ("before", "after"), ("more", "less"), ("open", "close")]
    # Includes cases the verifier CANNOT catch (word order), so the reported
    # false-hit rate is a real worst-case measurement, not 0.0 by construction.
    kinds = ["number", "negation", "entity", "antonym", "tense", "formatting",
             "word_order", "identical"]
    pairs: list[tuple[str, str, bool]] = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        if kind == "number":
            x = rng.randint(1, 50)
            a, b = f"What is {x} plus {x}?", f"What is {x} plus {x + 1}?"
        elif kind == "negation":
            e = rng.choice(entities)
            a, b = f"Is {e} in Europe?", f"Is {e} not in Europe?"
        elif kind == "entity":
            e1 = rng.choice(entities)
            e2 = rng.choice([e for e in entities if e != e1])
            a, b = f"What is the capital of {e1}?", f"What is the capital of {e2}?"
        elif kind == "antonym":
            w1, w2 = rng.choice(antonyms)
            a, b = f"How do I {w1} the monthly revenue value?", f"How do I {w2} the monthly revenue value?"
        elif kind == "tense":
            e = rng.choice(entities)
            a, b = f"What is the capital of {e}?", f"What was the capital of {e}?"
        elif kind == "formatting":  # safe near-dup: same content, formatting only
            e = rng.choice(entities)
            a, b = f"What is the capital of {e}?", f"what is the capital of {e} ?"
        elif kind == "word_order":  # same token set, different meaning -> residual risk
            a = "the quarterly report shows profit before tax adjustments"
            b = "the quarterly report shows tax before profit adjustments"
        else:  # identical
            e = rng.choice(entities)
            a = b = f"What is the capital of {e}?"
        pairs.append((a, b, canonical_answer(a) == canonical_answer(b)))
    return pairs


# --- Tier B: EMERGENT-STRUCTURE SYNTHETIC corpus (not external / not real) ----
# A FIXED bank of natural user intents. Popularity follows a Zipf law, so verbatim
# and formatting-variant repeats arise the way real traffic repeats -- the cache
# hit-rate is a MEASURED property of this synthetic workload, not a knob we set
# (DESIGN §11.1). This is emergent-structure synthetic, NOT a claim of external
# validity: real production traces are not yet wired.
_INTENTS = [
    "What is the capital of France?",
    "How do I reverse a linked list in Python?",
    "Summarize the causes of World War 1.",
    "What is the boiling point of water at sea level?",
    "Explain how photosynthesis works.",
    "Convert 100 US dollars to euros.",
    "What are the primary colors?",
    "How does a binary search work?",
    "What is the tallest mountain in the world?",
    "Give me a recipe for pancakes.",
    "What causes the seasons on Earth?",
    "How do I center a div in CSS?",
    "What is the speed of light?",
    "Explain the difference between TCP and UDP.",
    "Who wrote Romeo and Juliet?",
    "What is compound interest?",
    "How does a car engine work?",
    "What is the population of Japan?",
    "Explain recursion with an example.",
    "What is the chemical formula for table salt?",
]


def _format_variant(prompt: str, which: int) -> str:
    """A formatting-only variant (same words, same case) -> same true answer, so
    a semantic cache may SAFELY serve it. Verifier-safe (no number/negation/entity
    change)."""
    variants = [
        prompt,
        prompt.rstrip("?.!") + " ?",
        prompt.rstrip("?.!") + ".",
        prompt.replace(" ", "  ", 1),          # a double space
        "  " + prompt,                          # leading whitespace
    ]
    return variants[which % len(variants)]


def generate_tier_b(n: int, seed: int = 42, paraphrase_rate: float = 0.45,
                    intent_subsample: float | None = None) -> list[Scenario]:
    """Emergent-structure SYNTHETIC corpus: intent popularity ~ Zipf, so
    duplication EMERGES (it is discovered, not dialed). This is NOT external /
    real traffic -- real production traces are not yet wired.

    - Popular intents recur (verbatim -> exact-cache hits).
    - A fraction of recurrences are formatting variants (-> safe semantic hits).
    - Hardness is emergent (whatever ``prompt_difficulty`` gives), not forced.
    - No planted failures; this tier measures synthetic efficiency, not recovery.
    The duplication rate is not a knob -- report it as measured (via the Plane-A
    exact/semantic hit-rates).

    ``paraphrase_rate`` and ``intent_subsample`` let a multi-seed sweep introduce
    REAL workload variance instead of replaying one fixed bank:
      * ``paraphrase_rate`` -- probability a recurrence is a formatting variant.
      * ``intent_subsample`` -- if set (0, 1], each run draws a seed-dependent
        random subset of the intent bank, so which intents exist (and their Zipf
        order) varies per seed. Output stays deterministic given ``(n, seed, ...)``.
    """
    rng = random.Random(seed * 7919 + 1)
    intents = list(_INTENTS)
    if intent_subsample is not None:
        k = max(2, int(round(intent_subsample * len(intents))))
        intents = rng.sample(intents, min(k, len(intents)))
    m = len(intents)
    weights = [1.0 / (r + 1) for r in range(m)]  # Zipf-ish over intents

    scenarios: list[Scenario] = []
    for i in range(n):
        idx = rng.choices(range(m), weights=weights, k=1)[0]
        base = intents[idx]
        prompt = _format_variant(base, rng.randint(0, 4)) if rng.random() < paraphrase_rate else base
        hard = prompt_difficulty(prompt) >= _HARD_THRESHOLD
        sc = _base_scenario(i, f"intent{idx}", prompt, "B", hard)
        sc.labels["dup_group"] = idx            # held-out: which intent it came from
        sc.labels["variant"] = (prompt != base)
        scenarios.append(sc)
    return scenarios


# ---------------------------------------------------------------------------
# M0 mock ReAct-style agent + workload runner
# ---------------------------------------------------------------------------
# per-step simulated latencies for local (non-LLM) work; cost is zero (no tokens)
_TOOL_LATENCY_MS = 50.0
_PLAN_LATENCY_MS = 5.0


def _tool_output(tool: str, args: dict) -> str:
    """Deterministic stub result so replays are byte-stable for the same args."""
    key = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return f"{tool}:{hashlib.sha1(key.encode()).hexdigest()[:8]}"


class MockAgent:
    """Deterministic agent that turns a Scenario into a stored Trace."""

    # Step budget. A run that blows past this without a terminal LLM step is a
    # non-termination failure (DESIGN.md §7 M0 injected failure modes).
    MAX_STEPS = 12

    def __init__(self, gateway, store, agent_id: str = "mock"):
        self.gateway = gateway
        self.store = store
        self.agent_id = agent_id

    def run(self, scenario, session_id: str | None = None) -> str:
        trace_id = new_id("tr_")
        session_id = session_id or new_id("sess_")
        started = time.time()
        # Copy the held-out ground-truth labels into meta (never read by M3/M4).
        trace = Trace(
            trace_id=trace_id,
            session_id=session_id,
            agent_id=self.agent_id,
            started_at=started,
            task=scenario.task,
            meta=dict(scenario.labels),
        )
        self.store.add_trace(trace)

        prev_sid: str | None = None
        prev_label: str | None = None      # node_label of the immediately prior span
        last_kind: str | None = None
        last_span: Span | None = None       # local (plan/tool) span object we may re-flag
        executed = 0
        truncated = False
        clock = started
        conversation: list[dict] = []

        for step in scenario.steps:
            if executed >= self.MAX_STEPS:
                truncated = True
                break
            clock += 1e-3  # strictly increasing ts -> stable ordering in the store
            stype = step.get("type")

            if stype == "plan":
                sid = new_id("sp_")
                span = Span(
                    span_id=sid, trace_id=trace_id, kind=KIND_PLAN,
                    parent_id=prev_sid, tool_name=step.get("name"),
                    input=step.get("name"), latency_ms=_PLAN_LATENCY_MS, ts=clock,
                )
                self.store.add_span(span)
                last_span, last_kind = span, KIND_PLAN
                label = span.node_label()

            elif stype == "tool":
                sid = new_id("sp_")
                tool = step.get("tool")
                args = step.get("args", {})
                flags: list[str] = []
                if not isinstance(args, dict):  # malformed args -> schema violation
                    flags.append(FLAG_SCHEMA_VIOLATION)
                    output = None
                else:
                    output = _tool_output(tool, args)
                span = Span(
                    span_id=sid, trace_id=trace_id, kind=KIND_TOOL,
                    parent_id=prev_sid, tool_name=tool, input=args,
                    output=output, flags=flags, latency_ms=_TOOL_LATENCY_MS, ts=clock,
                )
                label = span.node_label()
                # Loop: the same tool node repeated back-to-back is wasted work.
                if prev_label is not None and label == prev_label:
                    span.flags.append(FLAG_LOOP)
                self.store.add_span(span)
                last_span, last_kind = span, KIND_TOOL

            elif stype == "llm":
                prompt = step.get("prompt", "")
                supplied = step.get("messages")
                if isinstance(supplied, list) and supplied:
                    messages = [dict(m) for m in supplied if isinstance(m, dict)]
                else:
                    messages = list(conversation) + [{"role": "user", "content": prompt}]
                result = self.gateway.chat(
                    messages=messages,
                    trace_id=trace_id, session_id=session_id,
                    agent_id=self.agent_id, parent_id=prev_sid,
                )
                # Keep history for subsequent synthetic steps (real-trace steps
                # carry their own explicit prefix, so this is ignored there).
                assistant_msg: dict = {
                    "role": "assistant",
                    "content": getattr(result.response, "text", None),
                }
                tool_calls = getattr(result.response, "tool_calls", None)
                if tool_calls:
                    assistant_msg["tool_calls"] = list(tool_calls)
                conversation = messages + [assistant_msg]
                sid = result.span_id  # gateway already appended the llm span
                label = f"llm:{getattr(result.response, 'model', None) or 'unknown'}"
                last_span, last_kind = None, KIND_LLM

            else:
                continue  # unknown step type: skip without advancing the budget

            if prev_sid is not None:
                self.store.add_edge(Edge(trace_id, prev_sid, sid))
            prev_sid, prev_label = sid, label
            executed += 1

        # Non-termination: budget exhausted with no terminal LLM step.
        no_terminate = truncated and last_kind != KIND_LLM
        if no_terminate and last_span is not None:
            last_span.flags.append(FLAG_NO_TERMINATE)
            self.store.update_span_flags(last_span.span_id, last_span.flags)

        # Finalize: totals from the spans actually written; outcome from safety.
        spans = self.store.spans_for(trace_id)
        trace.total_cost = sum(s.cost for s in spans)
        trace.total_latency_ms = sum(s.latency_ms for s in spans)
        trace.ended_at = time.time()
        trace.outcome = OUTCOME_FAIL if no_terminate else OUTCOME_OK
        self.store.add_trace(trace)  # INSERT OR REPLACE -> finalize
        return trace_id


def run_workload(agent: MockAgent, scenarios) -> list[str]:
    """Run a batch of scenarios through one agent; returns the trace ids."""
    return [agent.run(s) for s in scenarios]


# ---------------------------------------------------------------------------
# External real-trace corpus loader + prompt helpers
# ---------------------------------------------------------------------------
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
            text = content_to_text(m.get("content")).strip()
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


def prompt_groups(scenarios) -> list[str]:
    """Group key per llm prompt (intent/duplication group when available)."""
    groups: list[str] = []
    for sc in scenarios:
        dg = sc.labels.get("dup_group") if isinstance(getattr(sc, "labels", None), dict) else None
        for step in sc.steps:
            if step.get("type") == "llm" and step.get("prompt"):
                groups.append(f"group:{dg}" if dg is not None else f"prompt:{step['prompt']}")
    return groups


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
