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

import random
from dataclasses import dataclass, field

from .providers import canonical_answer, prompt_difficulty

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
