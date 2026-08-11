"""M0 workload generator: determinism, planted-signal correctness."""
from __future__ import annotations

from aegis.providers import canonical_answer, prompt_difficulty
from aegis.workload import (
    adversarial_pairs,
    generate_tier_b,
    generate_workload,
    tag_tier,
)


def _llm_prompts(scenarios):
    out = []
    for s in scenarios:
        for step in s.steps:
            if step.get("type") == "llm":
                out.append(step["prompt"])
    return out


def test_determinism_same_seed_identical():
    a = generate_workload(30, seed=7)
    b = generate_workload(30, seed=7)
    assert a == b  # dataclass equality over all fields incl. steps + labels


def test_different_seed_differs():
    a = generate_workload(30, seed=1)
    b = generate_workload(30, seed=2)
    assert a != b


def test_duplication_repeats_prompts_and_shares_group():
    scenarios = generate_workload(40, seed=3, duplication=1.0, hard_frac=0.0,
                                  failure_frac=0.0)
    prompts = _llm_prompts(scenarios)
    # at least one prompt must recur (exact cache hit is possible)
    assert len(prompts) != len(set(prompts))
    # duplicates share a non-null dup_group
    groups = [s.labels["dup_group"] for s in scenarios if s.labels["dup_group"] is not None]
    assert groups, "expected at least one dup_group assigned"
    # a shared group must appear on >= 2 scenarios
    from collections import Counter
    assert max(Counter(groups).values()) >= 2


def test_hard_frac_produces_hard_prompts():
    scenarios = generate_workload(25, seed=11, duplication=0.0, hard_frac=1.0,
                                  failure_frac=0.0)
    for s in scenarios:
        assert s.labels["hard"] is True
        for step in s.steps:
            if step.get("type") == "llm":
                assert prompt_difficulty(step["prompt"]) >= 7


def test_easy_prompts_are_easy():
    scenarios = generate_workload(25, seed=12, duplication=0.0, hard_frac=0.0,
                                  failure_frac=0.0)
    for s in scenarios:
        for step in s.steps:
            if step.get("type") == "llm":
                assert prompt_difficulty(step["prompt"]) < 7


def test_failure_injection_recorded():
    scenarios = generate_workload(60, seed=5, failure_frac=1.0)
    injected = [s for s in scenarios if s.labels["injected_failures"]]
    assert injected, "expected injected failures with failure_frac=1.0"
    # redundant flag is consistent with the label
    for s in scenarios:
        if "redundant_tool" in s.labels["injected_failures"]:
            assert s.labels["redundant"] is True


def test_adversarial_pairs_labeled_property():
    pairs = adversarial_pairs(12, seed=9)
    assert len(pairs) == 12
    for a, b, same in pairs:
        assert (canonical_answer(a) == canonical_answer(b)) == same
    # both a true-duplicate and a false-hit trap must be present
    assert any(same for *_, same in pairs)
    assert any(not same for *_, same in pairs)


def test_tag_tier_relabels():
    scenarios = generate_workload(5, seed=1)
    tag_tier(scenarios, "B")
    assert all(s.tier == "B" for s in scenarios)


def test_tier_b_determinism_same_params():
    """Identical (n, seed, params) -> identical Tier-B corpus (reproducible)."""
    a = generate_tier_b(50, seed=3, paraphrase_rate=0.4, intent_subsample=0.8)
    b = generate_tier_b(50, seed=3, paraphrase_rate=0.4, intent_subsample=0.8)
    assert a == b


def test_tier_b_subsample_varies_across_seeds():
    """With an intent subsample, different seeds draw different intent banks, so
    the corpus (and thus its duplication structure) genuinely varies per seed."""
    a = generate_tier_b(50, seed=1, intent_subsample=0.8)
    b = generate_tier_b(50, seed=2, intent_subsample=0.8)
    assert a != b
    # subsample really shrinks the intent bank used
    groups = {s.labels["dup_group"] for s in a}
    assert len(groups) <= int(round(0.8 * 20))


def test_tier_b_all_scenarios_tier_b():
    scenarios = generate_tier_b(20, seed=7, intent_subsample=0.9)
    assert all(s.tier == "B" for s in scenarios)
