"""Unit tests for aegis.eval_plane_b — bounded quality + false-hit eval (mock)."""
from __future__ import annotations

from aegis.config import AegisConfig
from aegis.eval_plane_b import false_hit_eval, quality_eval
from aegis.providers import prompt_difficulty


def _hard_and_easy_prompts():
    """Pick prompts that the mock scores as hard / easy (difficulty on 'user: ...')."""
    hard, easy = [], []
    i = 0
    while len(hard) < 3 or len(easy) < 3:
        content = f"question number {i}"
        if prompt_difficulty(f"user: {content}") >= 7:
            if len(hard) < 3:
                hard.append(content)
        elif len(easy) < 3:
            easy.append(content)
        i += 1
    return hard, easy


def test_quality_eval_measures_downroute_cost():
    hard, easy = _hard_and_easy_prompts()
    prompts = hard + easy
    r = quality_eval(prompts, AegisConfig())
    assert r["n"] == len(prompts)
    # large model is the ground-truth oracle: always canonical on the mock
    assert r["large_correct_rate"] == 1.0
    # hard prompts degrade the small model -> a real, positive quality cost
    assert r["downroute_quality_delta"] > 0.0
    assert r["downroute_quality_delta"] == 1.0 - r["small_correct_rate"]
    assert len(r["degradations"]) == len(prompts)


def test_quality_eval_accepts_scenario_dicts():
    hard, _ = _hard_and_easy_prompts()
    scenarios = [{"prompt": p} for p in hard]
    r = quality_eval(scenarios, AegisConfig())
    assert r["n"] == len(hard)


def test_false_hit_eval_guard_blocks_number_mismatch():
    cfg = AegisConfig()
    pairs = [(
        "what is the total revenue for the year 12 in dollars",
        "what is the total revenue for the year 34 in dollars",
        False,
    )]
    r = false_hit_eval(pairs, cfg)  # default minimal-pair verifier
    assert r["n"] == 1
    assert r["hit_rate"] == 0.0          # verifier blocked the number mismatch
    assert r["false_hit_rate"] == 0.0
    assert r["false_hits"] == []


def test_false_hit_eval_detects_false_hit_when_verifier_passes():
    class _AlwaysPass:
        def verify(self, a, b):
            return True

    cfg = AegisConfig()
    pairs = [("identical looking prompt text", "identical looking prompt text", False)]
    r = false_hit_eval(pairs, cfg, verifier=_AlwaysPass())
    assert r["hit_rate"] == 1.0
    assert r["false_hit_rate"] == 1.0
    assert r["false_hits"] == [("identical looking prompt text", "identical looking prompt text")]


def test_false_hit_eval_legit_hit_is_not_false():
    cfg = AegisConfig()
    pairs = [("hello world sample prompt", "hello world sample prompt", True)]
    r = false_hit_eval(pairs, cfg)
    assert r["hit_rate"] == 1.0
    assert r["false_hit_rate"] == 0.0
