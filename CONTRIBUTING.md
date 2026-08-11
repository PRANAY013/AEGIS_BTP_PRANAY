# Contributing to AEGIS

## Dev setup
```bash
python3 -m venv .venv && source .venv/bin/activate
make install-dev          # core + tests + gateway
# or: make install-all    # + fast/embed/cache/graph extras (real Node2Vec, ST embeddings, etc.)
make test                 # 137 tests, ~5s, fully offline
```

## Principles (please keep these)
- **Local-first, zero-runtime-LLM.** No component may require a network call or an LLM at its own runtime. The core is **numpy-only**; everything else (`fastapi`, `redis`, `hnswlib`, `sentence-transformers`, `networkx`/`node2vec`) is an **optional extra with a graceful fallback**.
- **Safe by default.** Exact-match before semantic; verifier before serving a semantic hit; policies run in **shadow** unless explicitly enforced; the gateway **fails open**.
- **Honest measurement.** No headline number from self-generated data; report CIs; keep the false-hit rate real (don't tune the adversarial set to the verifier). See `docs/EVALUATION.md`.
- **No over-engineering.** A change ships only if it moves a headline KPI or is needed for correctness/safety.

## Module boundaries
Each module has one job and a typed interface (see `docs/ARCHITECTURE.md`). Keep files focused; the shared contract lives in `aegis/schema.py`, `config.py`, `normalize.py`, `policy.py` — change these deliberately (bump `SCHEMA_VERSION` on a breaking trace change).

## Extending
- **Provider** (e.g. a new model backend): subclass in `aegis/providers.py`, wire it in `get_provider`. Local/OpenAI-compatible servers already work via `LocalLLMProvider`/`OpenAICompatibleProvider`.
- **Embedder / ANN**: add to `aegis/embeddings.py` / `aegis/ann.py`, expose via the `get_*` factory with a fallback.
- **Router / policy action**: `aegis/router.py` / `aegis/policy.py` + handle the action in `Gateway`.

## Tests
- Every module has a `tests/test_*.py`. Add tests with your change.
- The end-to-end pipeline is covered by `tests/test_cli_bench.py`; honesty invariants by `tests/test_honesty.py`.
- Run `make test` before opening a PR. Keep it deterministic (seed everything).

## Style
Match the surrounding code: dataclasses, type hints, focused modules, and docstrings that explain the *why*.
