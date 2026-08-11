# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring

Local-first infrastructure that makes any LLM agent **cheaper and more reliable**, with **~zero LLM cost at its own runtime**. AEGIS observes agent traces, mines them as graphs, serves runtime savings through a caching + routing gateway, and proves the gains with a free deterministic-replay + distilled-judge eval loop.

Every AEGIS runtime path is local CPU (hashing embeddings, ANN, graph algorithms, small numpy classifiers). The only LLM in the picture is the agent being optimized — never AEGIS's own machinery. It runs fully offline out of the box via a deterministic `MockProvider`, so nothing here needs an API key, a network, or a GPU.

See **[DESIGN.md](DESIGN.md)** for the full design and the adversarial-review rationale behind every choice.

## Quickstart (offline, ~1 second)

```bash
pip install -e .            # numpy only; add '.[serve]' for the HTTP gateway
python -m aegis.cli bench --n 300     # or: aegis bench --n 300
open artifacts/report.html            # self-contained dashboard
```

Or with **make**: `make install-dev && make demo` (runs the benchmark and opens the report). Run `make help` for all targets.

## Documentation

| Doc | What it covers |
|---|---|
| [DESIGN.md](DESIGN.md) | Full design + the adversarial-review rationale behind every choice |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module map, data flow, data model, extensibility points |
| [docs/API.md](docs/API.md) | HTTP + Python API + CLI + configuration reference |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Research questions, 3-tier corpus, statistical protocol, threats to validity |
| [docs/RESULTS.md](docs/RESULTS.md) | The actual benchmark numbers (with CIs) and honest interpretation |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What's done, what's possible, what's deliberately deferred |
| [docs/REPORT.md](docs/REPORT.md) | Thesis-style capstone report (the academic deliverable) |
| [docs/REAL_RUN.md](docs/REAL_RUN.md) | Run on **real traces + a real model** (the external-validity path) |
| [docs/thesis.tex](docs/thesis.tex) | LaTeX thesis (compile with `pdflatex`) |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Dev workflow · release notes |

Example run (`--n 300 --seed 42`, MockProvider). The bench runs **two corpora**: Tier-B (headline, realistic) and Tier-A (mechanism check, planted). Full numbers + CIs in [docs/RESULTS.md](docs/RESULTS.md).

| KPI | Tier-B (headline) | Tier-A (mechanism) | Meaning |
|---|---|---|---|
| cost saved % | **93.4** (95% CI 90.5–96.1) | 35.5 | Tier-B is emergent-structure **synthetic** (Zipf over a fixed intent bank), not real traffic — a mechanism demo, not real-world savings |
| cache hit-rate | 0.933 | 0.356 | exact + verifier-gated semantic (0.143 semantic on Tier-B formatting variants) |
| measured duplication | 0.79 (synthetic) | 0.36 (planted) | 0.79 is a property of the 20-intent bank; higher than realistic traffic |
| **false-hit rate** | **0.333** [0.15, 0.58] | — | adversarial minimal-pair set incl. word-order the verifier can't catch — honest worst case |
| downroute quality Δ | 0.277 | — | honest quality cost of routing to the small model |
| judge student-vs-gold κ | 1.0 *(diagnostic)* | — | mock lexical-separability check, **not** an RQ3 quality claim |
| safety pass-rate | 1.0 | P/R/F1 = 1.0, dup-recovery 0.99 | invariant checks / mechanism recovery |
| regressions | **0/300** | 0/300 | deterministic replay: reruns produce identical trajectories |
| latency | p50 5 ms / p95 805 ms; break-even hit-rate 0.006 | | end-to-end (misses pay embedding overhead), never "excluding embedding" |

For across-seed confidence intervals (workload variance, not just within-run noise): `aegis sweep --n 200 --seeds 10`.

> **Honesty is baked into the tooling.** **Headline = Tier-B**, whose duplication *emerges* from Zipf popularity (measured, not dialed). **Tier-A** (planted duplication) is shown only as a **mechanism check** — never a headline. The **false-hit rate is deliberately non-zero**: the adversarial set includes word-order pairs the heuristic verifier cannot catch, so 0.333 is an honest worst-case, not a circular 0.0. This mirrors the evaluation discipline in DESIGN.md §11.

## Architecture (6 modules, clean boundaries)

| Module | File(s) | Role |
|---|---|---|
| M0 Mock Agent + Workload | `aegis/mock_agent.py`, `aegis/workload.py` | deterministic ReAct agent + seeded 3-tier workloads |
| M1 Trace Store | `aegis/store.py`, `aegis/schema.py` | SQLite spans/edges/decisions, schema-versioned |
| M2 AgentGate (runtime) | `aegis/gateway.py`, `aegis/cache.py`, `aegis/router.py`, `aegis/policy.py` | exact + verifier-gated semantic cache, cascade router, shadow policy engine, fail-open |
| M3 TraceGraph Miner | `aegis/miner.py` | interpretable subpath mining → policies (+ Node2Vec/cluster ablation for RQ1) |
| M4 Eval Suite | `aegis/eval_plane_a.py`, `aegis/eval_plane_b.py`, `aegis/judge.py`, `aegis/stats.py` | Plane A (free: cost/latency/safety/regression) + Plane B (bounded: quality, distilled judge vs gold) |
| M5 Dashboard | `dashboard/report.py`, `aegis/metrics.py` | self-contained HTML report with CIs and tier labels |

Data flow: **agent → gateway → provider**, every request traced → **miner** turns traces into policies → gateway applies them (shadow by default) → **eval** proves the delta for free → **dashboard** shows it.

## Commands

```bash
aegis bench   --n 300 --seed 42        # full pipeline -> artifacts/{kpis.json,report.html}
aegis mock    --n 200 --db run.sqlite  # generate + run a workload into a trace db
aegis mine    --db run.sqlite          # mine policies + print the failure report
aegis report  --kpis artifacts/kpis.json --out artifacts/report.html
aegis gateway --port 8080              # serve the OpenAI-compatible gateway (needs .[serve])
aegis test                             # run the test suite
```

Point any OpenAI-style client at the gateway (`base_url=http://127.0.0.1:8080/v1`); responses carry an `aegis` block with cache/route/decision metadata.

## Using a local LLM (Ollama / LM Studio / llama.cpp / vLLM)

AEGIS treats a local model server as a first-class, **zero-cost** provider (this is the "negligible runtime cost" path the project is built around). Any server exposing the OpenAI `/v1/chat/completions` shape works:

```toml
# aegis.toml
[provider]
provider = "local"                              # or "ollama"
local_base_url = "http://localhost:11434/v1"    # Ollama default
small_model = "qwen2.5:1.5b"
large_model = "llama3.1:8b"
```

Or via env: `AEGIS_LOCAL_BASE_URL=http://localhost:11434/v1`. Then `aegis bench` / `aegis gateway` route through the local model — cost is reported as `0.0` and everything else (cache, router, eval) works unchanged. The mechanism is implemented in `aegis/providers.py::LocalLLMProvider` and unit-tested against a fake server in `tests/test_providers_http.py` (no network needed). For hosted models set `provider="openai"` and `AEGIS_API_KEY`. For real semantic-cache value on paraphrases (not just formatting variants), also set `embedder="st"` to use sentence-transformers.

## Tests

```bash
python -m pytest -q      # unit + integration + end-to-end smoke
```

## Research questions (see DESIGN.md §2)
- **RQ1** — can offline *graph structure* of past trajectories predict, with no LLM call, which requests are cache/downroute-safe and which tool-calls are redundant, and does a learned representation beat a trivial baseline? (`aegis/miner.py::compare_methods`)
- **RQ2** — how much cost/latency does safe-by-default caching + routing save, at what measured false-hit / mis-route cost?
- **RQ3** — how much quality signal does a distilled CPU judge preserve vs human-style gold, and is it calibrated enough to gate caching?

## Repository layout

```
aegis/            core package (22 modules, numpy-only core)
  schema, config, normalize, embeddings, ann, providers, store   # M1 + shared contract
  cache, router, policy, gateway                                 # M2 runtime gateway
  workload, mock_agent                                           # M0
  miner                                                          # M3
  eval_plane_a, eval_plane_b, judge, stats, gold, metrics        # M4
  cli                                                            # entrypoints
dashboard/        M5 self-contained HTML report generator
tests/            unit + integration + end-to-end + honesty regression (137 tests)
docs/             ARCHITECTURE / API / EVALUATION / RESULTS / ROADMAP / REPORT
artifacts/        bench outputs (kpis.json, report.html, policies)  [gitignored]
DESIGN.md  README.md  Makefile  Dockerfile  docker-compose.yml  aegis.toml
pyproject.toml  requirements*.txt  LICENSE  CHANGELOG.md  CONTRIBUTING.md  .env.example
```

## Optional extras
`pip install -e '.[serve]'` (HTTP gateway) · `'.[fast]'` (hnswlib ANN) · `'.[embed]'` (sentence-transformers) · `'.[cache]'` (redis) · `'.[graph]'` (networkx/node2vec for the learned M3 ablation). All are optional — the core is numpy-only.
