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


# ------------------------------------------------- new hardening/regression tests
def test_verify_manifest_roundtrip_and_tamper_rejection():
    m = aegis_bfcl.load_prereg_manifest(MANIFEST)
    assert aegis_bfcl.verify_prereg_manifest(m) is m
    bad = dict(m)
    bad["counts"] = dict(m["counts"])
    bad["counts"]["test"] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        aegis_bfcl.verify_prereg_manifest(bad)
    # Recompute the hash after dropping a split: schema/partition checks reject.
    body = {k: v for k, v in m.items() if k != "prereg_sha256"}
    body["splits_by_category"] = dict(body["splits_by_category"])
    body["splits_by_category"].pop("cal")
    body["prereg_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="missing split"):
        aegis_bfcl.verify_prereg_manifest(body)


def test_model_preset_resolution_and_precedence(monkeypatch):
    assert aegis_bfcl.resolve_model_preset("Qwen") == "qwen"
    assert aegis_bfcl.resolve_model_preset("gpt") == "gpt-oss"
    with pytest.raises(ValueError, match="unknown model preset"):
        aegis_bfcl.resolve_model_preset("bogus")
    monkeypatch.setenv("AEGIS_BFCL_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("AEGIS_MODEL_PRESET", "qwen")
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    # Explicit --preset wins over env/default; env BFCL model wins over env preset.
    c_explicit = aegis_bfcl._resolve_model_choice(None, "qwen")
    assert c_explicit["api_model"] == "qwen/qwen3.8-27b"
    assert c_explicit["reasoning_effort"] == "none"
    c_env = aegis_bfcl._resolve_model_choice(None, None)
    assert c_env["api_model"] == "openai/gpt-oss-120b"
    # Unknown preset fails loudly even via env/registration.
    with pytest.raises(ValueError, match="unknown model preset"):
        aegis_bfcl._resolve_model_choice(None, "nope")


def test_qwen_handler_sets_reasoning_effort_none_for_direct_and_aegis(monkeypatch):
    mapping = {}

    class _CapturingHandler:
        def __init__(self, model_name, temperature):
            self.model_name = model_name

        def generate_with_backoff(self, **kwargs):
            return kwargs

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setattr(
        aegis_bfcl, "_import_bfcl",
        lambda: (mapping, lambda **kw: types.SimpleNamespace(**kw), _CapturingHandler),
    )
    monkeypatch.delenv("AEGIS_BFCL_MODEL", raising=False)
    monkeypatch.setenv("AEGIS_LARGE_MODEL", "openai/gpt-oss-120b")
    names = aegis_bfcl.register_models(preset="qwen")
    assert names == [
        "groq-qwen-qwen3-8-27b-direct-FC",
        "groq-qwen-qwen3-8-27b-aegis-FC",
    ]
    for name in names:
        hcls = mapping[name].model_handler
        handler = hcls(name, 0.001)
        out = handler.generate_with_backoff(model="ignored", messages=[])
        assert out["model"] == "qwen/qwen3.8-27b"
        assert out["extra_body"]["reasoning_effort"] == "none"
        assert mapping[name].model_name == "qwen/qwen3.8-27b"
    # gpt-oss preset must not inject reasoning_effort.
    mapping.clear()
    names = aegis_bfcl.register_models(preset="gpt-oss")
    hcls = mapping[names[0]].model_handler
    out = hcls(names[0], 0.001).generate_with_backoff(model="ignored", messages=[])
    assert "extra_body" not in out


def test_prepare_root_resolves_relative_before_bfcl_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BFCL_PROJECT_ROOT", "rel/root")
    root = aegis_bfcl._prepare_bfcl_root(create=False)
    assert root == (tmp_path / "rel" / "root").resolve()
    assert Path(aegis_bfcl.os.environ["BFCL_PROJECT_ROOT"]) == root
    assert not (root / "result").exists()  # deferred until generate/evaluate


def test_prereg_refuses_overwrite_without_force(monkeypatch, tmp_path):
    items = {"simple": [_single("simple", i, [f"fn{i}"]) for i in range(10)]}
    monkeypatch.setenv("BFCL_PROJECT_ROOT", str(tmp_path / "bfcl"))
    monkeypatch.setattr(aegis_bfcl, "resolve_categories", lambda raw: ["simple"])
    monkeypatch.setattr(aegis_bfcl, "_load_bfcl_items", lambda cats: items)
    out = tmp_path / "manifest.json"
    assert aegis_bfcl.main([
        "prereg", "--out", str(out), "--categories", "simple", "--min-test", "1",
    ]) == 0
    first = out.read_text()
    assert aegis_bfcl.main([
        "prereg", "--out", str(out), "--categories", "simple", "--min-test", "1",
    ]) == 2
    assert out.read_text() == first
    assert aegis_bfcl.main([
        "prereg", "--out", str(out), "--categories", "simple", "--min-test", "1",
        "--seed", "7", "--force",
    ]) == 0
    assert out.read_text() != first
    assert aegis_bfcl.load_prereg_manifest(out)["seed"] == 7


def _install_fake_eval_bfcl(monkeypatch, tmp_path):
    """Minimal fake bfcl_eval modules for _evaluate_subset unit tests."""
    prompt_dir = tmp_path / "prompt"
    possible_dir = tmp_path / "possible"
    prompt_dir.mkdir()
    possible_dir.mkdir()
    mods = {name: types.ModuleType(name) for name in [
        "bfcl_eval", "bfcl_eval.constants",
        "bfcl_eval.constants.category_mapping",
        "bfcl_eval.constants.eval_config", "bfcl_eval.utils",
        "bfcl_eval.eval_checker", "bfcl_eval.eval_checker.eval_runner",
        "bfcl_eval.eval_checker.eval_runner_helper",
    ]}
    cat = mods["bfcl_eval.constants.category_mapping"]
    cat.TEST_FILE_MAPPING = {"simple": "BFCL_v3_simple.json"}
    cat.VERSION_PREFIX = "BFCL_v3"
    cfg = mods["bfcl_eval.constants.eval_config"]
    cfg.PROMPT_PATH = prompt_dir
    cfg.POSSIBLE_ANSWER_PATH = possible_dir

    def load_file(path, sort_by_id=False):
        data = json.loads(Path(path).read_text())
        return sorted(data, key=lambda r: r["id"]) if sort_by_id else data

    helper = mods["bfcl_eval.eval_checker.eval_runner_helper"]
    helper.load_file = load_file
    utils = mods["bfcl_eval.utils"]
    utils.is_java = lambda c: False
    utils.is_js = lambda c: False
    utils.is_multi_turn = lambda c: False
    utils.is_relevance_or_irrelevance = lambda c: False
    runner = mods["bfcl_eval.eval_checker.eval_runner"]
    runner.get_handler = lambda model: object()
    runner.ast_file_runner = lambda h, res, prompt, possible, lang, cat_, model_dir, score_dir: (1.0, len(res))
    runner.multi_turn_runner = lambda *a, **k: (0.0, 0)
    runner.relevance_file_runner = lambda *a, **k: (0.0, 0)
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return prompt_dir, possible_dir


def _write_eval_files(prompt_dir, possible_dir, result_dir, result_rows,
                      prompt_rows=None, possible_rows=None):
    model = "groq-test-aegis-FC"
    (prompt_dir / "BFCL_v3_simple.json").write_text(
        json.dumps(prompt_rows if prompt_rows is not None else result_rows))
    (possible_dir / "BFCL_v3_simple.json").write_text(
        json.dumps(possible_rows if possible_rows is not None else result_rows))
    mdir = result_dir / model.replace("/", "_")
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "BFCL_v3_simple_result.json").write_text(json.dumps(result_rows))
    return model


def test_evaluate_subset_rejects_extra_and_missing_ids(monkeypatch, tmp_path):
    prompt_dir, possible_dir = _install_fake_eval_bfcl(monkeypatch, tmp_path)
    rows = [{"id": "simple_0", "result": []}, {"id": "simple_1", "result": []}]
    result_dir = tmp_path / "result"
    score_dir = tmp_path / "score"
    model = _write_eval_files(prompt_dir, possible_dir, result_dir, rows)
    # Extra ID outside expected test split (e.g. merged train rows) -> reject.
    with pytest.raises(ValueError, match="outside the selected split"):
        aegis_bfcl._evaluate_subset(
            model, "simple", result_dir, score_dir, allowed_ids=["simple_0"])
    # Missing expected ID -> reject.
    with pytest.raises(ValueError, match="missing 1 selected id"):
        aegis_bfcl._evaluate_subset(
            model, "simple", result_dir, score_dir,
            allowed_ids=["simple_0", "simple_1", "simple_2"])
    # Exact subset works and reports the file.
    model = _write_eval_files(prompt_dir, possible_dir, result_dir,
                              rows[:1])
    out = aegis_bfcl._evaluate_subset(
        model, "simple", result_dir, score_dir, allowed_ids=["simple_0"])
    assert out["accuracy"] == 1.0 and out["n"] == 1
    assert out["extra_ids_ignored"] == 0


def test_evaluate_from_prereg_continues_on_missing_category_and_writes_summary(
        monkeypatch, tmp_path):
    items = {
        "simple": [_single("simple", i, [f"fn{i}"]) for i in range(10)],
        "multi_turn_base": [_multi("multi_turn_base", i, [f"Cls{i}"])
                            for i in range(10)],
    }
    manifest = aegis_bfcl.build_prereg_manifest(
        items, categories=["simple", "multi_turn_base"], seed=42, min_test=1)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("BFCL_PROJECT_ROOT", str(tmp_path / "bfcl"))
    monkeypatch.setattr(
        aegis_bfcl, "_resolve_cli_model",
        lambda args: ("groq-test-aegis-FC",
                      {"api_model": "test/model", "preset": None},
                      ["groq-test-aegis-FC"]),
    )
    seen = {}

    def fake_eval(model, category, result_dir, score_dir, *, allowed_ids=None):
        seen[category] = list(allowed_ids or [])
        if category == "multi_turn_base":
            raise FileNotFoundError("no result file")
        return {"category": category, "accuracy": 0.5, "n": len(allowed_ids),
                "score_file": str(score_dir / "fake_score.json"),
                "extra_ids_ignored": 0}

    monkeypatch.setattr(aegis_bfcl, "_evaluate_subset", fake_eval)
    rc = aegis_bfcl.main([
        "evaluate", "--from-prereg", str(manifest_path), "--split", "test",
        "--model", "groq-test-aegis-FC",
    ])
    assert rc == 1
    expected_selected = aegis_bfcl.select_prereg_ids(
        manifest, "test", ["simple", "multi_turn_base"])
    assert seen == expected_selected
    summary = json.loads((
        tmp_path / "bfcl" / "score" / "groq-test-aegis-FC" /
        "aegis_score_summary.json").read_text())
    assert summary["schema"] == "aegis.bfcl.score_summary.v1"
    assert summary["split"] == "test"
    assert summary["seed"] == 42
    assert summary["manifest_sha256"] == manifest["prereg_sha256"]
    assert summary["model"] == "groq-test-aegis-FC"
    assert summary["api_model"] == "test/model"
    assert summary["failed_categories"] == ["multi_turn_base"]
    assert summary["total_expected"] == sum(len(v) for v in expected_selected.values())
    assert summary["total_scored"] == len(expected_selected["simple"])
    by_cat = {c["category"]: c for c in summary["categories"]}
    assert by_cat["simple"]["accuracy"] == 0.5
    assert by_cat["multi_turn_base"]["error"].startswith("FileNotFoundError")


def test_generate_rejects_manifest_limit_conflict_and_unknown_category(
        monkeypatch, tmp_path, capsys):
    items = {"simple": [_single("simple", i, [f"fn{i}"]) for i in range(10)]}
    manifest = aegis_bfcl.build_prereg_manifest(
        items, categories=["simple"], seed=42, min_test=1)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setenv("BFCL_PROJECT_ROOT", str(tmp_path / "bfcl"))
    monkeypatch.setattr(
        aegis_bfcl, "_resolve_cli_model",
        lambda args: ("groq-test-aegis-FC",
                      {"api_model": "test/model", "preset": None},
                      ["groq-test-aegis-FC"]),
    )
    monkeypatch.setattr(aegis_bfcl, "resolve_categories",
                        lambda raw: aegis_bfcl.split_categories(raw))
    gen_mod = types.ModuleType("bfcl_eval._llm_response_generation")
    gen_mod.main = lambda ns: (_ for _ in ()).throw(AssertionError("must not run"))
    pkg = types.ModuleType("bfcl_eval")
    monkeypatch.setitem(sys.modules, "bfcl_eval", pkg)
    monkeypatch.setitem(sys.modules, "bfcl_eval._llm_response_generation", gen_mod)

    rc = aegis_bfcl.main([
        "generate", "--from-prereg", str(manifest_path), "--limit", "3",
        "--model", "groq-test-aegis-FC",
    ])
    assert rc == 2
    assert "--limit cannot be combined with --from-prereg" in capsys.readouterr().err

    rc = aegis_bfcl.main([
        "generate", "--from-prereg", str(manifest_path),
        "--test-category", "parallel", "--model", "groq-test-aegis-FC",
    ])
    assert rc == 2
    assert "not present in prereg manifest" in capsys.readouterr().err


def test_tampered_manifest_rejected_by_cli(monkeypatch, tmp_path, capsys):
    m = json.loads(MANIFEST.read_text())
    m["counts"]["test"] += 1
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(m))
    monkeypatch.setenv("BFCL_PROJECT_ROOT", str(tmp_path / "bfcl"))
    rc = aegis_bfcl.main([
        "evaluate", "--from-prereg", str(path), "--model", "groq-any-aegis-FC",
    ])
    assert rc == 2
    assert "invalid prereg manifest" in capsys.readouterr().err
