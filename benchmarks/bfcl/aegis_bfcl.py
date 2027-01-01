"""BFCL v3 (bfcl-eval==2025.6.8) adapter for Groq direct vs AEGIS proxy.

Registers two model IDs:
  - groq-<slug>-direct-FC   (Groq OpenAI-compatible endpoint)
  - groq-<slug>-aegis-FC    (AEGIS /v1/chat/completions -> Groq)

Also provides an offline ``prereg`` command that writes a deterministic,
per-category, group-disjoint train/cal/test manifest (target ~40/20/40 by group
count; actual case fractions can skew) over the BFCL v3 prompt files and records
its canonical SHA-256. Run ``prereg`` and commit the manifest BEFORE any final
test-split evaluation (EXECUTION_PLAN.md Step 5).

The endpoint and key come from env vars (repo .env is loaded first, shell wins).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_CATEGORY = "simple"
# Default Step-5 evaluation pool: core single-turn + all multi-turn categories.
DEFAULT_CATEGORIES = (
    "simple,parallel,multiple,parallel_multiple,"
    "multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,"
    "multi_turn_long_context"
)
SPLIT_NAMES = ("train", "cal", "test")
# Mirror of aegis.config.MODEL_PRESETS (this adapter runs in an isolated venv).
MODEL_PRESETS = {
    "gpt-oss": "openai/gpt-oss-120b",
    "qwen": "qwen/qwen3.8-27b",
}
MODEL_PRESET_EFFORT = {"gpt-oss": "", "qwen": "none"}
_MODEL_PRESET_ALIASES = {
    "gpt": "gpt-oss", "gpt-oss": "gpt-oss", "gptoss": "gpt-oss",
    "qwen": "qwen", "qwen3": "qwen",
}


def resolve_model_preset(preset: str | None) -> str:
    key = _MODEL_PRESET_ALIASES.get(str(preset or "").strip().lower())
    if not key:
        raise ValueError(
            f"unknown model preset {preset!r}: supported values are "
            f"{', '.join(sorted(MODEL_PRESETS))}")
    return key


def _load_env_file(path: Path) -> None:
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv(path, override=False)


def _load_repo_env() -> None:
    _load_env_file(REPO_ROOT / ".env")
    # bfcl's OpenAIHandler constructor needs OPENAI_API_KEY even though we
    # replace its client immediately afterwards.
    os.environ.setdefault("OPENAI_API_KEY", os.getenv("AEGIS_API_KEY") or "dummy")


def _import_bfcl():
    try:
        from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
        from bfcl_eval.model_handler.api_inference.openai import OpenAIHandler
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "bfcl_eval is not installed in this Python environment. "
            "See benchmarks/bfcl/README.md for the isolated venv setup.\n"
            f"Import error: {exc}"
        )
    return MODEL_CONFIG_MAPPING, ModelConfig, OpenAIHandler


def split_categories(raw) -> list[str]:
    """Parse a comma-separated or list category spec into an ordered unique list."""
    if isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw]
    else:
        parts = [x.strip() for x in str(raw or "").split(",")]
    return list(dict.fromkeys([p for p in parts if p]))


def case_group_key(category: str, item: dict) -> str:
    """Deterministic leakage-guard group for a BFCL case.

    Single-turn cases group by the sorted tool-function schema names they expose;
    multi-turn cases group by their involved environment classes. Scoping by
    category keeps same-named tools in different categories independent.
    """
    funcs = item.get("function")
    names: list[str] = []
    if isinstance(funcs, list) and funcs and isinstance(funcs[0], dict):
        names = sorted(str(f.get("name", "")) for f in funcs)
    else:
        classes = item.get("involved_classes")
        if isinstance(classes, list) and classes:
            names = sorted(str(c) for c in classes)
    if not names:
        names = [str(item.get("id", ""))]
    return f"{category}|{','.join(names)}"


def _split_groups(groups: list[str], seed: int, category: str) -> dict[str, str]:
    """Per-category group-disjoint 40/20/40 assignment, stable SHA-256 ordering."""
    unique = sorted(set(groups), key=lambda g: hashlib.sha256(
        f"{seed}|{category}|{g}".encode("utf-8")).hexdigest())
    n = len(unique)
    out: dict[str, str] = {}
    if n == 0:
        return out
    if n == 1:
        return {unique[0]: "train"}
    if n == 2:
        return {unique[0]: "train", unique[1]: "test"}
    n_test = max(1, int(round(0.4 * n)))
    n_cal = max(1, int(round(0.2 * n)))
    n_train = n - n_test - n_cal
    if n_train < 1:
        n_train = 1
        n_test = max(1, n - n_train - n_cal)
    for i, g in enumerate(unique):
        if i < n_train:
            out[g] = "train"
        elif i < n_train + n_cal:
            out[g] = "cal"
        else:
            out[g] = "test"
    return out


def build_prereg_manifest(category_items: dict[str, list[dict]],
                          categories: list[str] | None = None,
                          seed: int = 42, min_test: int = 250) -> dict:
    """Build a deterministic group-disjoint BFCL v3 split manifest + SHA-256.

    Pure stdlib (no bfcl import) so it is unit-testable offline. Each category
    is split independently so every category appears in train/cal/test; groups
    never cross splits. Raises ``ValueError`` if the test split is below
    ``min_test``; raises ``ValueError`` on duplicate IDs.
    """
    cats = list(categories) if categories is not None else list(category_items)
    splits_by_category = {name: {} for name in SPLIT_NAMES}
    group_counts = {name: 0 for name in SPLIT_NAMES}
    seen_ids: set[str] = set()
    all_ids: list[str] = []

    for cat in cats:
        items = category_items.get(cat, [])
        groups = [case_group_key(cat, it) for it in items]
        assignment = _split_groups(groups, seed, cat)
        for split in SPLIT_NAMES:
            splits_by_category[split][cat] = []
        for it, grp in zip(items, groups):
            cid = str(it.get("id"))
            if not cid or cid == "None":
                raise ValueError(f"case without id in category {cat!r}")
            if cid in seen_ids:
                raise ValueError(f"duplicate case id {cid!r}")
            seen_ids.add(cid)
            all_ids.append(cid)
            splits_by_category[assignment[grp]][cat].append(cid)
        for split in SPLIT_NAMES:
            splits_by_category[split][cat].sort()
            group_counts[split] += sum(
                1 for g, s in assignment.items() if s == split)

    test_count = sum(len(v) for v in splits_by_category["test"].values())
    if test_count < min_test:
        raise ValueError(
            f"test split has {test_count} cases, below min_test={min_test}; "
            "add categories/cases or lower --min-test")

    flat_splits = {
        split: sorted(cid for ids in by_cat.values() for cid in ids)
        for split, by_cat in splits_by_category.items()
    }
    counts = {split: len(ids) for split, ids in flat_splits.items()}
    category_counts = {
        split: {cat: len(ids) for cat, ids in by_cat.items()}
        for split, by_cat in splits_by_category.items()
    }
    payload = {
        "schema": "aegis.bfcl.prereg.v1",
        "dataset": "BFCL v3 (bfcl-eval==2025.6.8)",
        "seed": int(seed),
        "categories": cats,
        "split_method": (
            "per-category group-disjoint 40/20/40 train/cal/test; groups = "
            "sorted tool function names (single-turn) or involved_classes "
            "(multi-turn), scoped by category; stable SHA-256 ordering"
        ),
        "fractions": {"train": 0.4, "cal": 0.2, "test": 0.4},
        "counts": counts,
        "category_counts": category_counts,
        "group_counts": group_counts,
        "total_cases": len(all_ids),
        "splits": flat_splits,
        "splits_by_category": splits_by_category,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["prereg_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def verify_prereg_manifest(manifest: dict) -> dict:
    """Validate schema, canonical SHA-256, and split partition integrity."""
    if not isinstance(manifest, dict):
        raise ValueError("prereg manifest must be a JSON object")
    if manifest.get("schema") != "aegis.bfcl.prereg.v1":
        raise ValueError(
            f"unsupported prereg manifest schema {manifest.get('schema')!r}")
    claimed = manifest.get("prereg_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        raise ValueError("prereg manifest missing valid prereg_sha256")
    body = {k: v for k, v in manifest.items() if k != "prereg_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected = hashlib.sha256(canonical).hexdigest()
    if claimed != expected:
        raise ValueError(
            f"prereg manifest hash mismatch: claimed {claimed}, expected {expected}")
    by_split = manifest.get("splits_by_category")
    if not isinstance(by_split, dict):
        raise ValueError("prereg manifest missing splits_by_category")
    cats = manifest.get("categories")
    if not isinstance(cats, list) or not cats:
        raise ValueError("prereg manifest missing categories")
    seen: set[str] = set()
    for split in SPLIT_NAMES:
        if split not in by_split or not isinstance(by_split[split], dict):
            raise ValueError(f"prereg manifest missing split {split!r}")
        if sorted(by_split[split].keys()) != sorted(cats):
            raise ValueError(
                f"split {split!r} categories do not match manifest categories")
        for cat in cats:
            ids = by_split[split].get(cat)
            if not isinstance(ids, list):
                raise ValueError(
                    f"split {split!r} category {cat!r} is not a list")
            for cid in ids:
                if not isinstance(cid, str) or not cid:
                    raise ValueError(f"invalid case id in {split}/{cat}")
                if cid in seen:
                    raise ValueError(f"case id {cid!r} appears in multiple splits")
                seen.add(cid)
    counts = manifest.get("counts", {})
    for split in SPLIT_NAMES:
        n_actual = sum(len(v) for v in by_split[split].values())
        if int(counts.get(split, -1)) != n_actual:
            raise ValueError(
                f"counts[{split!r}]={counts.get(split)!r} != {n_actual}")
    if int(manifest.get("total_cases", -1)) != len(seen):
        raise ValueError(
            f"total_cases={manifest.get('total_cases')!r} != {len(seen)}")
    flat = manifest.get("splits")
    if isinstance(flat, dict):
        for split in SPLIT_NAMES:
            expected_flat = sorted(
                cid for ids in by_split[split].values() for cid in ids)
            if sorted(flat.get(split, [])) != expected_flat:
                raise ValueError(f"flat splits[{split!r}] inconsistent")
    return manifest


def load_prereg_manifest(path: str | os.PathLike) -> dict:
    """Load + verify a prereg manifest (pure stdlib, fail-closed)."""
    try:
        manifest = json.loads(Path(path).read_text())
    except Exception as exc:
        raise ValueError(f"cannot read prereg manifest {path}: {exc}") from exc
    return verify_prereg_manifest(manifest)


def select_prereg_ids(manifest: dict, split: str = "test",
                      categories: list[str] | None = None) -> dict[str, list[str]]:
    """Return ``{category: [case ids]}`` for one split of a prereg manifest."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLIT_NAMES}")
    by_cat = manifest.get("splits_by_category", {}).get(split, {})
    cats = list(categories) if categories is not None else list(by_cat)
    out: dict[str, list[str]] = {}
    for cat in cats:
        ids = by_cat.get(cat)
        if not ids:
            raise ValueError(
                f"prereg manifest has no cases for category {cat!r} in split {split!r}")
        out[cat] = list(ids)
    return out


def _make_handler(
    base_url_envs: tuple[str, ...],
    api_key_envs: tuple[str, ...],
    default_base_url: str,
    api_model: str,
    reasoning_effort: str = "",
):
    _, _, OpenAIHandler = _import_bfcl()

    def _first_env(names: tuple[str, ...], default: str) -> str:
        for name in names:
            value = os.getenv(name)
            if value:
                return value
        return default

    class OpenAICompatibleBaseURLHandler(OpenAIHandler):
        def __init__(self, model_name, temperature) -> None:  # bfcl v3 signature
            super().__init__(model_name, temperature)
            from openai import OpenAI

            # Upstream OpenAIHandler sends `self.model_name.replace("-FC", "")`,
            # which would be the BFCL registry ID. Send the real API model ID.
            self.api_model = api_model
            self.reasoning_effort = reasoning_effort
            self.client = OpenAI(
                base_url=_first_env(base_url_envs, default_base_url),
                api_key=_first_env(api_key_envs, "dummy"),
            )

        def generate_with_backoff(self, **kwargs):
            kwargs["model"] = self.api_model
            if self.reasoning_effort:
                extra = dict(kwargs.get("extra_body") or {})
                extra.setdefault("reasoning_effort", self.reasoning_effort)
                kwargs["extra_body"] = extra
            return super().generate_with_backoff(**kwargs)

    return OpenAICompatibleBaseURLHandler


def _resolve_model_choice(model: str | None = None,
                          preset: str | None = None) -> dict:
    """Resolve raw API model + preset/reasoning flags for BFCL registration.

    Precedence: explicit ``--model`` > explicit ``--preset`` >
    ``AEGIS_BFCL_MODEL`` > ``AEGIS_MODEL_PRESET`` > ``AEGIS_LARGE_MODEL`` >
    default. Unknown presets raise ``ValueError`` (never silently ignored).
    """
    explicit_preset = str(preset or "").strip()
    env_preset = str(os.getenv("AEGIS_MODEL_PRESET") or "").strip()
    if explicit_preset:
        preset_key = resolve_model_preset(explicit_preset)
    elif env_preset and not (model or os.getenv("AEGIS_BFCL_MODEL")):
        preset_key = resolve_model_preset(env_preset)
    elif env_preset and os.getenv("AEGIS_BFCL_MODEL"):
        # Validate even when overridden so typos fail loudly.
        resolve_model_preset(env_preset)
        preset_key = ""
    else:
        preset_key = ""
    if model:
        api_model = model
    elif explicit_preset:
        api_model = MODEL_PRESETS[preset_key]
    elif os.getenv("AEGIS_BFCL_MODEL"):
        api_model = str(os.getenv("AEGIS_BFCL_MODEL"))
    elif env_preset and preset_key:
        api_model = MODEL_PRESETS[preset_key]
    else:
        api_model = os.getenv("AEGIS_LARGE_MODEL") or DEFAULT_MODEL
    return {
        "api_model": api_model,
        "preset": preset_key or None,
        "reasoning_effort": MODEL_PRESET_EFFORT.get(preset_key, ""),
    }


def model_slug(model: str) -> str:
    """BFCL model-ID slug; sanitize every non-alphanumeric character."""
    return re.sub(r"[^A-Za-z0-9]+", "-", str(model)).strip("-")


def registered_model_names(api_model: str) -> dict[str, str]:
    slug = model_slug(api_model)
    return {
        "direct": f"groq-{slug}-direct-FC",
        "aegis": f"groq-{slug}-aegis-FC",
    }


def register_models(model: str | None = None, preset: str | None = None) -> list[str]:
    _load_repo_env()
    mapping, ModelConfig, _ = _import_bfcl()
    choice = _resolve_model_choice(model, preset)
    api_model = choice["api_model"]
    reasoning_effort = choice["reasoning_effort"]

    # Direct uses the upstream Groq URL from .env; AEGIS uses ONLY the local
    # gateway URL (never AEGIS_BASE_URL, which points upstream).
    direct = _make_handler(
        ("GROQ_BASE_URL", "AEGIS_BASE_URL", "OPENAI_BASE_URL"),
        ("GROQ_API_KEY", "AEGIS_API_KEY", "OPENAI_API_KEY"),
        "https://api.groq.com/openai/v1",
        api_model,
        reasoning_effort=reasoning_effort,
    )
    aegis = _make_handler(
        ("AEGIS_BFCL_BASE_URL",),
        ("AEGIS_GATEWAY_API_KEY",),
        "http://127.0.0.1:8080/v1",
        api_model,
        reasoning_effort=reasoning_effort,
    )

    names = registered_model_names(api_model)
    direct_name = names["direct"]
    aegis_name = names["aegis"]
    for name, handler_class, org, display in [
        (direct_name, direct, "Groq", f"Groq {api_model} direct (FC)"),
        (aegis_name, aegis, "Groq+AEGIS", f"Groq {api_model} via AEGIS (FC)"),
    ]:
        mapping[name] = ModelConfig(
            model_name=api_model,
            display_name=display,
            url="https://console.groq.com/docs/openai",
            org=org,
            license="Provider",
            model_handler=handler_class,
            input_price=None,
            output_price=None,
            is_fc_model=True,
            underscore_to_dot=True,
        )
    return [direct_name, aegis_name]


def _project_root(*, create: bool = False) -> Path:
    """Resolve BFCL_PROJECT_ROOT (absolute, ~ expanded); optionally mkdir."""
    raw = os.getenv("BFCL_PROJECT_ROOT")
    root = (Path(raw).expanduser().resolve() if raw
            else (REPO_ROOT / "artifacts" / "bfcl").resolve())
    if create:
        (root / "result").mkdir(parents=True, exist_ok=True)
        (root / "score").mkdir(parents=True, exist_ok=True)
    return root


def _prepare_bfcl_root(*, create: bool = False) -> Path:
    """Set a resolved BFCL_PROJECT_ROOT BEFORE any bfcl_eval import."""
    root = _project_root(create=create)
    os.environ["BFCL_PROJECT_ROOT"] = str(root)
    return root


def resolve_categories(raw) -> list[str]:
    """Expand BFCL category collections and validate concrete category names."""
    tokens = split_categories(raw)
    if not tokens:
        raise ValueError("no BFCL categories specified")
    try:
        from bfcl_eval.constants.category_mapping import (
            TEST_COLLECTION_MAPPING, TEST_FILE_MAPPING,
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"bfcl_eval is not available to resolve categories: {exc}")
    out: list[str] = []
    for token in tokens:
        if token in TEST_COLLECTION_MAPPING:
            expanded = list(TEST_COLLECTION_MAPPING[token])
        elif token in TEST_FILE_MAPPING:
            expanded = [token]
        else:
            known = ", ".join(sorted(TEST_FILE_MAPPING))
            raise ValueError(
                f"unknown BFCL category/collection {token!r}. Known categories: {known}")
        for cat in expanded:
            if cat not in out:
                out.append(cat)
    return out


def _load_bfcl_items(categories: list[str]) -> dict[str, list[dict]]:
    from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING
    from bfcl_eval.constants.eval_config import PROMPT_PATH
    from bfcl_eval.utils import load_file

    out: dict[str, list[dict]] = {}
    for category in categories:
        if category not in TEST_FILE_MAPPING:
            known = ", ".join(sorted(TEST_FILE_MAPPING))
            raise SystemExit(f"Unknown BFCL category {category!r}. Known: {known}")
        prompt_file = PROMPT_PATH / TEST_FILE_MAPPING[category]
        if not prompt_file.exists():
            raise SystemExit(f"BFCL prompt file missing: {prompt_file}")
        out[category] = load_file(prompt_file, sort_by_id=True)
    return out


def _quarantine_result_files(result_dir: Path, model_name: str,
                             categories: list[str]) -> None:
    """Move stale result files aside before a fresh prereg/limited run.

    Upstream BFCL `allow_overwrite=True` + `run_ids=True` MERGES into an
    existing result file; quarantining prevents train/cal/smoke results from
    contaminating a split run.
    """
    from bfcl_eval.constants.category_mapping import VERSION_PREFIX

    model_dir = result_dir / model_name.replace("/", "_")
    for category in categories:
        path = model_dir / f"{VERSION_PREFIX}_{category}_result.json"
        if path.exists():
            backup = path.with_name(path.name + ".pre_run.bak")
            os.replace(path, backup)
            print(f"[generate] moved existing {path.name} -> {backup.name}",
                  file=sys.stderr)


def _evaluate_subset(model_name: str, category: str, result_dir: Path,
                     score_dir: Path, *, allowed_ids: list[str] | None = None
                     ) -> dict:
    """BFCL v3 scorer with strict split/ID validation (supports --limit)."""
    from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING, VERSION_PREFIX
    from bfcl_eval.constants.eval_config import POSSIBLE_ANSWER_PATH, PROMPT_PATH
    from bfcl_eval.eval_checker.eval_runner import (
        ast_file_runner,
        get_handler,
        multi_turn_runner,
        relevance_file_runner,
    )
    from bfcl_eval.eval_checker.eval_runner_helper import load_file
    from bfcl_eval.utils import (
        is_java, is_js, is_multi_turn, is_relevance_or_irrelevance,
    )

    model_dir = model_name.replace("/", "_")
    result_file = result_dir / model_dir / f"{VERSION_PREFIX}_{category}_result.json"
    if not result_file.exists():
        raise FileNotFoundError(f"no result file: {result_file}")
    raw_result = load_file(result_file, sort_by_id=True)
    if not isinstance(raw_result, list):
        raise ValueError(f"{result_file} did not load a list")
    raw_by_id: dict[str, dict] = {}
    for row in raw_result:
        cid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{result_file} has a row without a valid id")
        if cid in raw_by_id:
            raise ValueError(f"{result_file} has duplicate id {cid!r}")
        raw_by_id[cid] = row

    extra_ids: list[str] = []
    if allowed_ids is not None:
        allowed = set(allowed_ids)
        missing = sorted(allowed - set(raw_by_id))
        if missing:
            raise ValueError(
                f"{category}: result file missing {len(missing)} selected id(s): "
                f"{missing[:5]}")
        extra_ids = sorted(set(raw_by_id) - allowed)
        if extra_ids:
            raise ValueError(
                f"{category}: result file has {len(extra_ids)} id(s) outside "
                f"the selected split/manifest (e.g. {extra_ids[:5]}); refusing "
                "to score merged/stale results (quarantine or regenerate this "
                "category)")
        model_result = list(raw_result)
    else:
        model_result = list(raw_result)
    if not model_result:
        raise ValueError(f"{category}: no results to score")

    ids = {r["id"] for r in model_result}
    prompt_file = PROMPT_PATH / TEST_FILE_MAPPING[category]
    prompt_all = load_file(prompt_file, sort_by_id=True)
    prompt_by_id = {p["id"]: p for p in prompt_all}
    unknown = sorted(ids - set(prompt_by_id))
    if unknown:
        raise ValueError(
            f"{category}: {len(unknown)} result id(s) not in prompt file: "
            f"{unknown[:5]}")
    prompt = [prompt_by_id[r["id"]] for r in model_result]
    if len(model_result) != len(prompt):
        raise ValueError(f"{category}: result/prompt mismatch")

    handler = get_handler(model_name)
    out_dir = score_dir / model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_relevance_or_irrelevance(category):
        accuracy, n = relevance_file_runner(
            handler, model_result, prompt, model_dir, category, score_dir)
    else:
        possible_all = load_file(
            POSSIBLE_ANSWER_PATH / TEST_FILE_MAPPING[category], sort_by_id=True)
        possible_by_id = {p["id"]: p for p in possible_all}
        missing_possible = sorted(ids - set(possible_by_id))
        if missing_possible:
            raise ValueError(
                f"{category}: {len(missing_possible)} result id(s) missing "
                f"possible_answer: {missing_possible[:5]}")
        possible = [possible_by_id[r["id"]] for r in model_result]
        if len(model_result) != len(possible):
            raise ValueError(f"{category}: result/possible_answer mismatch")
        language = ("Java" if is_java(category)
                    else "JavaScript" if is_js(category) else "Python")
        if is_multi_turn(category):
            accuracy, n = multi_turn_runner(
                handler, model_result, prompt, possible, model_dir,
                category, score_dir)
        else:
            accuracy, n = ast_file_runner(
                handler, model_result, prompt, possible, language,
                category, model_dir, score_dir)
    score_file = out_dir / f"{VERSION_PREFIX}_{category}_score.json"
    print(f"BFCL v3 {model_name} {category}: accuracy={accuracy:.4f} "
          f"({n} cases) -> {score_file}")
    return {
        "category": category,
        "accuracy": float(accuracy),
        "n": int(n),
        "score_file": str(score_file),
        "extra_ids_ignored": len(extra_ids),
    }


def _effective_categories(args, manifest: dict | None,
                          *, require_in_manifest: bool = False) -> list[str]:
    raw = getattr(args, "test_category", None)
    if raw:
        cats = resolve_categories(raw)
    elif manifest is not None:
        cats = list(manifest["categories"])
    elif getattr(args, "categories", None):
        cats = resolve_categories(args.categories)
    else:
        cats = resolve_categories(DEFAULT_CATEGORY)
    if manifest is not None and require_in_manifest:
        allowed = set(manifest["categories"])
        unknown = [c for c in cats if c not in allowed]
        if unknown:
            raise ValueError(
                f"categories not present in prereg manifest: {unknown}; "
                f"manifest has {manifest['categories']}")
    return cats


def _ids_path(project_root: Path) -> Path:
    return project_root / "test_case_ids_to_generate.json"


def _write_ids(project_root: Path, mapping: dict[str, list[str]]) -> Path:
    project_root.mkdir(parents=True, exist_ok=True)
    path = _ids_path(project_root)
    path.write_text(json.dumps(mapping, indent=2))
    return path


def _score_summary_path(score_dir: Path, model_name: str) -> Path:
    model_dir = score_dir / model_name.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / "aegis_score_summary.json"


def _cmd_prereg(args, project_root: Path) -> int:
    categories = resolve_categories(args.categories)
    items = _load_bfcl_items(categories)
    try:
        payload = build_prereg_manifest(
            items, categories=categories, seed=args.seed,
            min_test=args.min_test)
    except ValueError as exc:
        print(f"[prereg] {exc}", file=sys.stderr)
        return 2
    out_path = Path(args.out).expanduser() if args.out else project_root / "prereg.json"
    if out_path.exists() and not args.force:
        print(
            f"[prereg] refusing to overwrite existing manifest {out_path}; "
            "pass --force to replace it (note: replacing a manifest invalidates "
            "previously generated splits)",
            file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"prereg manifest: {out_path}")
    print(f"counts: {payload['counts']}  total={payload['total_cases']}")
    print(f"prereg_sha256: {payload['prereg_sha256']}")
    return 0


def _print_arms_error(message: str) -> int:
    print(f"[aegis_bfcl] {message}", file=sys.stderr)
    return 2


def _resolve_cli_model(args) -> tuple[str, dict, list[str]]:
    """Register the requested model family and validate the CLI model ID.

    Returns ``(selected_model_id, choice, registered_names)``. ``--model`` may
    name either the direct or AEGIS registered ID. Its raw API model mapping is
    derived from the same resolved choice used to build the handlers, so the
    registry ID and sent API model can never drift apart.
    """
    try:
        choice = _resolve_model_choice(None, getattr(args, "preset", None))
        names = register_models(None, getattr(args, "preset", None))
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    expected = registered_model_names(choice["api_model"])
    if sorted(names) != sorted(expected.values()):
        raise ValueError(
            f"registered model names {names} do not match resolved API model "
            f"{choice['api_model']!r} ({expected})")
    selected = getattr(args, "model", None)
    if not selected:
        selected = expected["aegis"]
    if selected not in names:
        raise ValueError(
            f"unknown or mismatched model {selected!r} for API model "
            f"{choice['api_model']!r}; registered: {', '.join(names)} "
            "(use --preset or AEGIS_BFCL_MODEL/AEGIS_LARGE_MODEL consistently)")
    return selected, choice, names


def _cmd_generate(args, project_root: Path, manifest: dict | None) -> int:
    from bfcl_eval._llm_response_generation import main as generation_main

    model, choice, _names = _resolve_cli_model(args)
    categories = _effective_categories(
        args, manifest, require_in_manifest=manifest is not None)
    result_dir = project_root / "result"
    score_dir = project_root / "score"
    result_dir.mkdir(parents=True, exist_ok=True)
    score_dir.mkdir(parents=True, exist_ok=True)

    run_ids = False
    if manifest is not None:
        if args.limit and args.limit > 0:
            raise ValueError(
                "--limit cannot be combined with --from-prereg; use the "
                "manifest's split sizes instead")
        selected = select_prereg_ids(manifest, args.split, categories)
        _write_ids(project_root, selected)
        categories = list(selected)
        run_ids = True
    elif args.limit and args.limit > 0:
        from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING
        from bfcl_eval.constants.eval_config import PROMPT_PATH
        from bfcl_eval.utils import load_file

        mapping: dict[str, list[str]] = {}
        for category in categories:
            cases = load_file(PROMPT_PATH / TEST_FILE_MAPPING[category],
                              sort_by_id=True)
            mapping[category] = [c["id"] for c in cases[:args.limit]]
        _write_ids(project_root, mapping)
        run_ids = True

    if run_ids:
        # Upstream merges existing result files when allow_overwrite+run_ids,
        # which would contaminate a split/limited run with stale rows.
        _quarantine_result_files(result_dir, model, categories)

    print(f"[generate] model={model} api_model={choice['api_model']} "
          f"categories={categories} run_ids={run_ids} "
          f"split={args.split if manifest is not None else None}")
    generation_main(argparse.Namespace(
        model=[model],
        test_category=categories,
        temperature=args.temperature,
        include_input_log=False,
        exclude_state_log=False,
        num_gpus=1,
        num_threads=1,
        gpu_memory_utilization=0.9,
        backend="vllm",
        skip_server_setup=True,
        local_model_path=None,
        result_dir=str(result_dir),
        allow_overwrite=args.allow_overwrite,
        run_ids=run_ids,
    ))
    return 0


def _cmd_evaluate(args, project_root: Path, manifest: dict | None) -> int:
    model, choice, _names = _resolve_cli_model(args)
    categories = _effective_categories(
        args, manifest, require_in_manifest=manifest is not None)
    result_dir = project_root / "result"
    score_dir = project_root / "score"

    selected: dict[str, list[str]] | None = None
    if manifest is not None:
        selected = select_prereg_ids(manifest, args.split, categories)

    category_results: list[dict] = []
    failed: list[str] = []
    for category in categories:
        expected_ids = selected.get(category) if selected else None
        try:
            info = _evaluate_subset(
                model, category, result_dir, score_dir,
                allowed_ids=expected_ids)
            if expected_ids is not None:
                info["expected"] = len(expected_ids)
                info["scored"] = info["n"] if info.get("n") is not None else None
            else:
                info["expected"] = None
                info["scored"] = info.get("n")
            category_results.append(info)
        except Exception as exc:  # keep scoring other categories
            msg = f"{type(exc).__name__}: {exc}"
            failed.append(category)
            print(f"[evaluate] {category}: FAILED {msg}", file=sys.stderr)
            category_results.append({
                "category": category,
                "accuracy": None,
                "n": 0,
                "score_file": None,
                "error": msg,
                "expected": len(expected_ids) if expected_ids is not None else None,
                "scored": 0,
            })

    summary = {
        "schema": "aegis.bfcl.score_summary.v1",
        "model": model,
        "api_model": choice["api_model"],
        "preset": choice["preset"],
        "split": args.split if manifest is not None else None,
        "manifest": str(Path(args.from_prereg)) if args.from_prereg else None,
        "manifest_sha256": (manifest.get("prereg_sha256")
                            if manifest is not None else None),
        "seed": manifest.get("seed") if manifest is not None else None,
        "manifest_counts": (manifest.get("counts")
                            if manifest is not None else None),
        "categories": category_results,
        "failed_categories": failed,
        "total_expected": (sum(len(v) for v in selected.values())
                           if selected is not None else None),
        "total_scored": sum(int(r.get("scored") or 0)
                            for r in category_results),
    }
    summary_path = _score_summary_path(score_dir, model)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[evaluate] summary -> {summary_path}")
    if failed:
        print(f"[evaluate] failed categories: {', '.join(failed)}",
              file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("register", help="Print registered BFCL model IDs")
    reg.add_argument("--model", default=None)
    reg.add_argument("--preset", default=None,
                     help="swap model family (e.g. qwen)")
    pre = sub.add_parser("prereg", help="Write deterministic group-disjoint split manifest")
    pre.add_argument("--categories", default=DEFAULT_CATEGORIES,
                     help="comma-separated BFCL categories or collections")
    pre.add_argument("--seed", type=int, default=42)
    pre.add_argument("--min-test", type=int, default=250)
    pre.add_argument("--out", default=None,
                     help="manifest path (default: $BFCL_PROJECT_ROOT/prereg.json)")
    pre.add_argument("--force", action="store_true",
                     help="overwrite an existing manifest")
    gen = sub.add_parser("generate", help="Run BFCL v3 generation")
    gen.add_argument("--model", default=None,
                     help="registered BFCL model ID (default: AEGIS variant for the resolved preset/model)")
    gen.add_argument("--preset", default=None,
                     help="swap model family (e.g. qwen)")
    gen.add_argument("--test-category", default=None,
                     help="single category/collection or comma-separated list")
    gen.add_argument("--limit", type=int, default=0,
                     help="run only first N cases per category (0 = full category)")
    gen.add_argument("--temperature", type=float, default=0.001)
    gen.add_argument("--allow-overwrite", action="store_true")
    gen.add_argument("--from-prereg", default=None, help="prereg manifest JSON path")
    gen.add_argument("--split", choices=SPLIT_NAMES, default="test",
                     help="split to run when --from-prereg is given")
    ev = sub.add_parser("evaluate", help="Score BFCL v3 results")
    ev.add_argument("--model", default=None,
                    help="registered BFCL model ID (default: AEGIS variant for the resolved preset/model)")
    ev.add_argument("--preset", default=None,
                    help="swap model family (e.g. qwen)")
    ev.add_argument("--test-category", default=None,
                    help="single category/collection or comma-separated list")
    ev.add_argument("--from-prereg", default=None, help="prereg manifest JSON path")
    ev.add_argument("--split", choices=SPLIT_NAMES, default="test",
                    help="split to score when --from-prereg is given")

    args = parser.parse_args(argv)
    _load_repo_env()
    # Resolve BFCL_PROJECT_ROOT BEFORE any bfcl_eval import so result/, score/,
    # and test_case_ids_to_generate.json cannot land inside site-packages.
    project_root = _prepare_bfcl_root(create=False)
    manifest = None
    if getattr(args, "from_prereg", None):
        try:
            manifest = load_prereg_manifest(args.from_prereg)
        except ValueError as exc:
            return _print_arms_error(f"invalid prereg manifest: {exc}")

    if args.cmd == "prereg":
        return _cmd_prereg(args, project_root)

    if args.cmd in ("generate", "evaluate"):
        project_root = _prepare_bfcl_root(create=True)

    try:
        if args.cmd == "register":
            names = register_models(args.model, args.preset)
            for n in names:
                print(n)
            return 0
        if args.cmd == "generate":
            return _cmd_generate(args, project_root, manifest)
        if args.cmd == "evaluate":
            return _cmd_evaluate(args, project_root, manifest)
    except ValueError as exc:
        return _print_arms_error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
