from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

from benchmarks.bfcl import aegis_bfcl

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks" / "bfcl" / "prereg_bfcl_v3.json"


class _FakeOpenAIHandler:
    def __init__(self, model_name, temperature):
        self.model_name = model_name
        self.temperature = temperature


class _FakeOpenAI:
    captured = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeOpenAI.captured.append(kwargs)


def _patch_bfcl(monkeypatch):
    monkeypatch.setattr(aegis_bfcl, "_import_bfcl", lambda: ({}, object, _FakeOpenAIHandler))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    _FakeOpenAI.captured.clear()


def test_aegis_handler_ignores_upstream_base_url(monkeypatch):
    _patch_bfcl(monkeypatch)
    monkeypatch.setenv("AEGIS_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.delenv("AEGIS_BFCL_BASE_URL", raising=False)
    monkeypatch.delenv("AEGIS_GATEWAY_API_KEY", raising=False)

    handler_cls = aegis_bfcl._make_handler(
        ("AEGIS_BFCL_BASE_URL",),
        ("AEGIS_GATEWAY_API_KEY",),
        "http://127.0.0.1:8080/v1",
        "openai/gpt-oss-120b",
    )
    handler = handler_cls("groq-openai-gpt-oss-120b-aegis-FC", 0.001)

    assert _FakeOpenAI.captured[0]["base_url"] == "http://127.0.0.1:8080/v1"
    assert _FakeOpenAI.captured[0]["api_key"] == "dummy"
    assert handler.api_model == "openai/gpt-oss-120b"


def test_register_models_supports_qwen_preset(monkeypatch):
    _patch_bfcl(monkeypatch)
    mapping = {}
    monkeypatch.setattr(
        aegis_bfcl, "_import_bfcl",
        lambda: (mapping, lambda **kw: types.SimpleNamespace(**kw), _FakeOpenAIHandler),
    )
    monkeypatch.delenv("AEGIS_BFCL_MODEL", raising=False)
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "qwen")
    names = aegis_bfcl.register_models()
    assert "groq-qwen-qwen3-8-27b-direct-FC" in names
    assert "groq-qwen-qwen3-8-27b-aegis-FC" in names


def test_direct_handler_uses_upstream_base_url(monkeypatch):
    _patch_bfcl(monkeypatch)
    monkeypatch.setenv("AEGIS_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("AEGIS_API_KEY", "test-key-only")
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    handler_cls = aegis_bfcl._make_handler(
        ("GROQ_BASE_URL", "AEGIS_BASE_URL", "OPENAI_BASE_URL"),
        ("GROQ_API_KEY", "AEGIS_API_KEY", "OPENAI_API_KEY"),
        "https://api.groq.com/openai/v1",
        "openai/gpt-oss-120b",
    )
    handler_cls("groq-openai-gpt-oss-120b-direct-FC", 0.001)

    assert _FakeOpenAI.captured[0]["base_url"] == "https://api.groq.com/openai/v1"
    assert _FakeOpenAI.captured[0]["api_key"] == "test-key-only"


# --------------------------------------------------------------- prereg/split
def _single(cat, i, names):
    return {"id": f"{cat}_{i}", "question": "q",
            "function": [{"name": n} for n in names]}


def _multi(cat, i, classes):
    return {"id": f"{cat}_{i}", "question": [{"role": "user", "content": "q"}],
            "involved_classes": classes}


def test_split_categories_parses_and_dedupes():
    assert aegis_bfcl.split_categories("simple, parallel,,simple") == ["simple", "parallel"]
    assert aegis_bfcl.split_categories(["simple", "multiple"]) == ["simple", "multiple"]
    assert aegis_bfcl.split_categories("") == []


def test_group_keys_are_schema_based():
    it = _single("simple", 0, ["b", "a"])
    assert aegis_bfcl.case_group_key("simple", it) == "simple|a,b"
    mt = _multi("multi_turn_base", 3, ["TicketAPI", "TravelAPI"])
    assert aegis_bfcl.case_group_key("multi_turn_base", mt) == \
        "multi_turn_base|TicketAPI,TravelAPI"


def test_prereg_manifest_is_deterministic_group_disjoint_and_selectable():
    # 10 schema groups x 5 cases = 50 single-turn cases + 10 classes x 5.
    items = {"simple": [], "multi_turn_base": []}
    for g in range(10):
        for j in range(5):
            items["simple"].append(_single("simple", g * 5 + j, [f"fn{g}"]))
            items["multi_turn_base"].append(
                _multi("multi_turn_base", g * 5 + j, [f"Class{g}"]))

    m1 = aegis_bfcl.build_prereg_manifest(items, seed=42, min_test=10)
    m2 = aegis_bfcl.build_prereg_manifest(items, seed=42, min_test=10)
    m3 = aegis_bfcl.build_prereg_manifest(items, seed=7, min_test=10)
    assert m1["prereg_sha256"] == m2["prereg_sha256"]
    assert m1["prereg_sha256"] != m3["prereg_sha256"]
    assert m1["counts"]["test"] >= 10
    assert m1["total_cases"] == 100
    # Splits partition all IDs exactly once.
    all_ids = m1["splits"]["train"] + m1["splits"]["cal"] + m1["splits"]["test"]
    assert len(all_ids) == len(set(all_ids)) == 100
    # Every category appears in every split; groups never cross a split.
    for cat in ("simple", "multi_turn_base"):
        assert all(m1["splits_by_category"][s][cat]
                   for s in ("train", "cal", "test"))
        group_split = {}
        for split in ("train", "cal", "test"):
            for cid in m1["splits_by_category"][split][cat]:
                if cat == "simple":
                    group = cid.split("_")[1]
                else:
                    group = str(int(cid.split("_")[-1]) // 5)
                assert group_split.setdefault(group, split) == split
    # select_prereg_ids returns the requested split/category slice.
    selected = aegis_bfcl.select_prereg_ids(m1, "test", ["simple"])
    assert selected["simple"] == m1["splits_by_category"]["test"]["simple"]
    with pytest.raises(ValueError):
        aegis_bfcl.select_prereg_ids(m1, "bogus")


def test_prereg_manifest_rejects_too_small_test_and_duplicate_ids():
    items = {"simple": [_single("simple", i, [f"fn{i}"]) for i in range(5)]}
    with pytest.raises(ValueError):
        aegis_bfcl.build_prereg_manifest(items, seed=1, min_test=250)
    dup = {"simple": [_single("simple", 0, ["a"]), _single("simple", 0, ["b"])]}
    with pytest.raises(ValueError):
        aegis_bfcl.build_prereg_manifest(dup, seed=1, min_test=1)


def test_committed_prereg_manifest_is_valid_and_has_sha():
    assert MANIFEST.exists()
    m = json.loads(MANIFEST.read_text())
    assert m["schema"] == "aegis.bfcl.prereg.v1"
    assert m["seed"] == 42
    assert m["counts"]["test"] >= 250
    assert m["total_cases"] == sum(m["counts"].values())
    assert "multi_turn_base" in m["categories"]
    assert any(c.startswith("multi_turn") for c in m["categories"])
    # Canonical hash covers the manifest with prereg_sha256 removed.
    claimed = m.pop("prereg_sha256")
    canonical = json.dumps(m, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert claimed == hashlib.sha256(canonical).hexdigest()
    # Splits are disjoint and exactly cover all cases.
    flat = []
    for split in ("train", "cal", "test"):
        assert m["counts"][split] == len(m["splits"][split])
        flat.extend(m["splits"][split])
        cat_total = sum(len(v) for v in m["splits_by_category"][split].values())
        assert cat_total == m["counts"][split]
    assert len(flat) == len(set(flat)) == m["total_cases"]
