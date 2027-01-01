"""BFCL v3 (bfcl-eval==2025.6.8) adapter for Groq direct vs AEGIS proxy.

Registers two model IDs:
  - groq-<slug>-direct-FC   (Groq OpenAI-compatible endpoint)
  - groq-<slug>-aegis-FC    (AEGIS /v1/chat/completions -> Groq)

Also provides an offline ``prereg`` command that writes a deterministic,
per-category, group-disjoint 40/20/40 train/cal/test manifest over the BFCL v3
prompt files and records its canonical SHA-256. Run ``prereg`` and commit the
manifest BEFORE any final test-split evaluation (EXECUTION_PLAN.md Step 5).

The endpoint and key come from env vars (repo .env is loaded first, shell wins).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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


def select_prereg_ids(manifest: dict, split: str = "test",
                      categories: list[str] | None = None) -> dict[str, list[str]]:
    """Return ``{category: [case ids]}`` for one split of a prereg manifest."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLIT_NAMES}")
    by_cat = manifest.get("splits_by_category", {}).get(split, {})
    cats = categories if categories is not None else list(by_cat)
    return {cat: list(by_cat.get(cat, [])) for cat in cats if by_cat.get(cat)}


def _make_handler(
    base_url_envs: tuple[str, ...],
    api_key_envs: tuple[str, ...],
    default_base_url: str,
    api_model: str,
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
            self.client = OpenAI(
                base_url=_first_env(base_url_envs, default_base_url),
                api_key=_first_env(api_key_envs, "dummy"),
            )

        def generate_with_backoff(self, **kwargs):
            kwargs["model"] = self.api_model
            return super().generate_with_backoff(**kwargs)

    return OpenAICompatibleBaseURLHandler


def register_models(model: str | None = None, preset: str | None = None) -> list[str]:
    _load_repo_env()
    mapping, ModelConfig, _ = _import_bfcl()
    preset = preset or os.getenv("AEGIS_MODEL_PRESET")
    preset_model = MODEL_PRESETS.get(str(preset).strip().lower()) if preset else None
    model = (model or os.getenv("AEGIS_BFCL_MODEL") or preset_model
             or os.getenv("AEGIS_LARGE_MODEL") or DEFAULT_MODEL)

    # Direct uses the upstream Groq URL from .env; AEGIS uses ONLY the local
    # gateway URL (never AEGIS_BASE_URL, which points upstream).
    direct = _make_handler(
        ("GROQ_BASE_URL", "AEGIS_BASE_URL", "OPENAI_BASE_URL"),
        ("GROQ_API_KEY", "AEGIS_API_KEY", "OPENAI_API_KEY"),
        "https://api.groq.com/openai/v1",
        model,
    )
    aegis = _make_handler(
        ("AEGIS_BFCL_BASE_URL",),
        ("AEGIS_GATEWAY_API_KEY",),
        "http://127.0.0.1:8080/v1",
        model,
    )

    slug = model.replace("/", "-").replace(".", "-")
    direct_name = f"groq-{slug}-direct-FC"
    aegis_name = f"groq-{slug}-aegis-FC"
    for name, handler_class, org, display in [
        (direct_name, direct, "Groq", f"Groq {model} direct (FC)"),
        (aegis_name, aegis, "Groq+AEGIS", f"Groq {model} via AEGIS (FC)"),
    ]:
        mapping[name] = ModelConfig(
            model_name=model,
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


def _project_root() -> Path:
    root = Path(os.getenv("BFCL_PROJECT_ROOT", REPO_ROOT / "artifacts" / "bfcl"))
    (root / "result").mkdir(parents=True, exist_ok=True)
    (root / "score").mkdir(parents=True, exist_ok=True)
    return root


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


def _write_test_ids(project_root: Path, categories: list[str], limit: int) -> None:
    from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING
    from bfcl_eval.constants.eval_config import PROMPT_PATH, TEST_IDS_TO_GENERATE_PATH
    from bfcl_eval.utils import load_file

    mapping: dict[str, list[str]] = {}
    for category in categories:
        cases = load_file(PROMPT_PATH / TEST_FILE_MAPPING[category])
        mapping[category] = [c["id"] for c in cases[:limit]] if limit > 0 else [
            c["id"] for c in cases]
    TEST_IDS_TO_GENERATE_PATH.write_text(json.dumps(mapping, indent=2))


def _write_selected_ids(project_root: Path,
                        selected: dict[str, list[str]]) -> None:
    from bfcl_eval.constants.eval_config import TEST_IDS_TO_GENERATE_PATH
    TEST_IDS_TO_GENERATE_PATH.write_text(json.dumps(selected, indent=2))


def _evaluate_subset(model_name: str, category: str, result_dir: Path, score_dir: Path) -> None:
    """BFCL v3 scorer on the IDs actually generated (supports --limit subsets)."""
    from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING, VERSION_PREFIX
    from bfcl_eval.constants.eval_config import POSSIBLE_ANSWER_PATH, PROMPT_PATH
    from bfcl_eval.eval_checker.eval_runner import (
        ast_file_runner,
        get_handler,
        multi_turn_runner,
        relevance_file_runner,
    )
    from bfcl_eval.eval_checker.eval_runner_helper import load_file
    from bfcl_eval.utils import is_multi_turn, is_relevance_or_irrelevance

    model_dir = model_name.replace("/", "_")
    result_file = result_dir / model_dir / f"{VERSION_PREFIX}_{category}_result.json"
    if not result_file.exists():
        print(f"No result file: {result_file}", file=sys.stderr)
        raise SystemExit(1)
    model_result = load_file(result_file, sort_by_id=True)
    ids = {r["id"] for r in model_result}

    prompt_file = PROMPT_PATH / TEST_FILE_MAPPING[category]
    prompt = [p for p in load_file(prompt_file, sort_by_id=True) if p["id"] in ids]
    assert len(model_result) == len(prompt), "result/prompt mismatch"

    handler = get_handler(model_name)
    out_dir = score_dir / model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_relevance_or_irrelevance(category):
        accuracy, n = relevance_file_runner(handler, model_result, prompt, model_dir, category, score_dir)
    else:
        possible = [
            p for p in load_file(POSSIBLE_ANSWER_PATH / TEST_FILE_MAPPING[category], sort_by_id=True)
            if p["id"] in ids
        ]
        assert len(model_result) == len(possible), "result/possible_answer mismatch"
        language = {"java": "Java", "javascript": "JavaScript"}.get(category, "Python")
        if is_multi_turn(category):
            accuracy, n = multi_turn_runner(
                handler, model_result, prompt, possible, model_dir, category, score_dir
            )
        else:
            accuracy, n = ast_file_runner(
                handler, model_result, prompt, possible, language, category, model_dir, score_dir
            )
    score_file = out_dir / f"{VERSION_PREFIX}_{category}_score.json"
    print(f"BFCL v3 {model_name} {category}: accuracy={accuracy:.4f} ({n} cases) -> {score_file}")


def _effective_categories(args, manifest: dict | None) -> list[str]:
    if getattr(args, "test_category", None):
        return split_categories(args.test_category)
    if manifest is not None:
        return list(manifest.get("categories", []))
    if getattr(args, "categories", None):
        return split_categories(args.categories)
    return split_categories(DEFAULT_CATEGORY)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("register", help="Print registered BFCL model IDs")
    reg.add_argument("--model", default=None)
    reg.add_argument("--preset", default=None, choices=sorted(MODEL_PRESETS),
                     help="swap model family (e.g. qwen)")
    pre = sub.add_parser("prereg", help="Write deterministic group-disjoint split manifest")
    pre.add_argument("--categories", default=DEFAULT_CATEGORIES,
                     help="comma-separated BFCL categories")
    pre.add_argument("--seed", type=int, default=42)
    pre.add_argument("--min-test", type=int, default=250)
    pre.add_argument("--out", default=None,
                     help="manifest path (default: $BFCL_PROJECT_ROOT/prereg.json)")
    gen = sub.add_parser("generate", help="Run BFCL v3 generation")
    gen.add_argument("--model", required=True)
    gen.add_argument("--test-category", default=None,
                     help="single category or comma-separated list")
    gen.add_argument("--limit", type=int, default=0, help="run only first N cases (0 = full category)")
    gen.add_argument("--temperature", type=float, default=0.001)
    gen.add_argument("--allow-overwrite", action="store_true")
    gen.add_argument("--from-prereg", default=None, help="prereg manifest JSON path")
    gen.add_argument("--split", choices=SPLIT_NAMES, default="test",
                     help="split to run when --from-prereg is given")
    ev = sub.add_parser("evaluate", help="Score BFCL v3 results")
    ev.add_argument("--model", required=True)
    ev.add_argument("--test-category", default=None,
                    help="single category or comma-separated list")
    ev.add_argument("--from-prereg", default=None, help="prereg manifest JSON path")

    args = parser.parse_args(argv)
    _load_repo_env()
    project_root = _project_root()
    manifest = None
    if getattr(args, "from_prereg", None):
        manifest_path = Path(args.from_prereg)
        manifest = json.loads(manifest_path.read_text())

    if args.cmd == "prereg":
        categories = split_categories(args.categories)
        items = _load_bfcl_items(categories)
        try:
            payload = build_prereg_manifest(
                items, categories=categories, seed=args.seed,
                min_test=args.min_test)
        except ValueError as exc:
            print(f"[prereg] {exc}", file=sys.stderr)
            return 2
        out_path = Path(args.out) if args.out else project_root / "prereg.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"prereg manifest: {out_path}")
        print(f"counts: {payload['counts']}  total={payload['total_cases']}")
        print(f"prereg_sha256: {payload['prereg_sha256']}")
        return 0

    os.environ.setdefault("BFCL_PROJECT_ROOT", str(project_root))

    names = register_models(
        args.model if args.cmd == "register" else os.getenv("AEGIS_BFCL_MODEL"),
        getattr(args, "preset", None),
    )
    if args.cmd == "register":
        for n in names:
            print(n)
        return 0
    if args.model not in names:
        print(f"Unknown model {args.model!r}. Registered: {', '.join(names)}", file=sys.stderr)
        return 2

    categories = _effective_categories(args, manifest)
    result_dir = project_root / "result"
    score_dir = project_root / "score"

    if args.cmd == "generate":
        from bfcl_eval._llm_response_generation import main as generation_main

        run_ids = False
        if manifest is not None:
            selected = select_prereg_ids(manifest, args.split, categories)
            if not selected:
                print(f"No cases selected from split {args.split!r}", file=sys.stderr)
                return 2
            _write_selected_ids(project_root, selected)
            categories = list(selected)
            run_ids = True
        elif args.limit and args.limit > 0:
            _write_test_ids(project_root, categories, args.limit)
            run_ids = True
        generation_main(argparse.Namespace(
            model=[args.model],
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

    if args.cmd == "evaluate":
        for category in categories:
            _evaluate_subset(args.model, category, result_dir, score_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
