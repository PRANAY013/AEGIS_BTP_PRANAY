"""BFCL v3 (bfcl-eval==2025.6.8) adapter for Groq direct vs AEGIS proxy.

Registers two model IDs:
  - groq-<slug>-direct-FC   (Groq OpenAI-compatible endpoint)
  - groq-<slug>-aegis-FC    (AEGIS /v1/chat/completions -> Groq)

The endpoint and key come from env vars (repo .env is loaded first, shell wins).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_CATEGORY = "simple"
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


def _write_test_ids(project_root: Path, category: str, limit: int) -> None:
    from bfcl_eval.constants.category_mapping import TEST_FILE_MAPPING
    from bfcl_eval.constants.eval_config import PROMPT_PATH, TEST_IDS_TO_GENERATE_PATH
    from bfcl_eval.utils import load_file

    cases = load_file(PROMPT_PATH / TEST_FILE_MAPPING[category])
    ids = [c["id"] for c in cases[:limit]]
    TEST_IDS_TO_GENERATE_PATH.write_text(json.dumps({category: ids}, indent=2))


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    reg = sub.add_parser("register", help="Print registered BFCL model IDs")
    reg.add_argument("--model", default=None)
    reg.add_argument("--preset", default=None, choices=sorted(MODEL_PRESETS),
                     help="swap model family (e.g. qwen)")
    gen = sub.add_parser("generate", help="Run BFCL v3 generation")
    gen.add_argument("--model", required=True)
    gen.add_argument("--test-category", default=DEFAULT_CATEGORY)
    gen.add_argument("--limit", type=int, default=0, help="run only first N cases (0 = full category)")
    gen.add_argument("--temperature", type=float, default=0.001)
    gen.add_argument("--allow-overwrite", action="store_true")
    ev = sub.add_parser("evaluate", help="Score BFCL v3 results")
    ev.add_argument("--model", required=True)
    ev.add_argument("--test-category", default=DEFAULT_CATEGORY)

    args = parser.parse_args(argv)
    _load_repo_env()
    project_root = _project_root()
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

    result_dir = project_root / "result"
    score_dir = project_root / "score"

    if args.cmd == "generate":
        from bfcl_eval._llm_response_generation import main as generation_main

        run_ids = False
        if args.limit and args.limit > 0:
            _write_test_ids(project_root, args.test_category, args.limit)
            run_ids = True
        generation_main(argparse.Namespace(
            model=[args.model],
            test_category=[args.test_category],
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
        _evaluate_subset(args.model, args.test_category, result_dir, score_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
