# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring

**Toward a Local-First Artificial Cognitive Architecture for Agent Trajectory Prediction, Graph Experience Retrieval, and Calibrated Scoring — with zero autoregressive LLM calls in AEGIS's own runtime.**

---

## The Core Idea

Modern AI agents have moved rapidly through `LLM → Prompt → Context → RAG → MCP → Agents → Harness → Automated Harness`, yet almost every agent still starts each run with **procedural amnesia**: it repeats the same tool-call errors, loops on dead-end states, and pays frontier-model cost for routine steps. Most existing fixes try to solve this by calling *more* LLMs in the hot path (online reflection, LLM-as-judge, prompt rewriting), which multiplies latency and cost.

**AEGIS takes the opposite path — Graph & Cognition on local compute.**  
Instead of adding another LLM to supervise the agent, AEGIS sits in front of any OpenAI-compatible agent as a fail-open local proxy (`<= 15 ms` control-plane budget) that turns execution history into a closed learning loop:

1. **Observe (`M1 Trace Store`):** Record every LLM call, tool invocation, and decision into a typed trajectory graph (`Span` + `Edge` + `Decision`).
2. **Predict (`Agent Trajectory Prediction` — v2 spec):** Estimate failure risk, loop onset, and small-model sufficiency from the live trajectory prefix *before* the next model call fires.
3. **Retrieve (`Graph Experience Retrieval` — v2 spec):** Match the active prefix against historical trajectory subgraphs to extract **contrastive fork-point lessons** (what succeeded vs. what failed from the same state), compiled deterministically into bounded, injection-safe guidance.
4. **Gate & Verify (`Scoring & Calibration`):** Serve exact and verifier-gated semantic cache hits, route easy steps to small/local models under calibrated uncertainty bounds, and prove deltas with deterministic counterfactual replay + execution oracles.

---

## Implementation Status: What Runs Today (`v1`) vs. What Is Specified (`v2`)

| Layer | Current Implemented Baseline (`v1`) | Next Evolution ([2026-12-28-aegis-design.md](docs/superpowers/specs/2026-12-28-aegis-design.md)) |
|---|---|---|
| **Runtime Gateway (`M2`)** | OpenAI-compatible FastAPI proxy, exact + minimal-pair semantic cache, heuristic/judge-gated cascade router, shadow-first policy engine, fail-open wrapper | Dual-endpoint `small_base_url` / `large_base_url` (local Metal/CUDA + hybrid API), full `tools`/`tool_calls` & decoding-param pass-through, `exact_key` model isolation, `/health` & `/v1/models` |
| **Trajectory Graph & Prediction (`M1` / `M3`)** | Offline SQLite trace store + interpretable subpath/fingerprint mining + Node2Vec clustering ablation (`Jaccard = 0.6` vs. interpretable) | Online prefix **Trajectory Predictor (`ATP`)** over Weisfeiler-Lehman transition motifs, loop/error dynamics, and span embeddings (`<= 2 ms` CPU) |
| **Experience Memory** | Exact/semantic response reuse only (`cache-eligible`) | **Contrastive Graph Experience Retrieval (`GER`)** with strict temporal/task-ID isolation, `previously_enriched == False` guard, and `<= 96`-token deterministic lessons |
| **Scoring & Evaluation (`M4`)** | Plane A counterfactual cache replay + Plane B adversarial false-hit check + numpy `DistilledJudge` + paired bootstrap & Holm–Bonferroni | Two-stage Heuristic + quantized NLI cache verifier, temperature-scaled split conformal risk gating (`ECE < 0.05`), and pluggable execution `TaskOracle`s (BFCL / EvalPlus) |

---

## System Architecture

```
  Target Agent (OpenAI SDK / LangChain / MCP / MockAgent)
        │
        ▼  POST /v1/chat/completions   (or Python Gateway.chat)
┌─────────────────────────────────────────────────────────────────────────┐
│  M2 · AgentGate (Local CPU · Fail-Open)                                 │
│   1. Exact Cache (normalized request) ──────────────────▶ 0-token hit   │
│   2. Semantic Cache (ANN + Verifier) ───────────────────▶ verified hit  │
│   3. Trajectory Predictor & Conformal Gate (v2) ────────▶ route / coach │
│   4. Cascade Router (small vs. large) ──▶ Provider (Mock / Local / API) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Spans · Edges · Decisions
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  M1 · Trace Store (SQLite)                                              │
└───────────┬───────────────────────────────────────────┬─────────────────┘
            │ offline mining & calibration              │ offline eval
            ▼                                           ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│  M3 · TraceGraph Miner        │         │  M4 · Eval Suite              │
│   • Subpath & motif mining    │         │   • Plane A: free replay/safe │
│   • Policy bundle (shadow)    │         │   • Plane B: quality/false-hit│
└───────────┬───────────────────┘         └───────────────┬───────────────┘
            │                                             ▼
            └─────────────────────────────▶  M5 · HTML Dashboard (CIs & Tiers)
```

---

## Quickstart (Offline, ~1 Second)

The core runs on `numpy` alone with a deterministic offline `MockProvider` (no API key, network, or GPU required):

```bash
pip install -e .                                # numpy-only core; add '.[dev]' for pytest & HTTP gateway
python -m aegis.cli bench --n 300 --seed 42     # or: aegis bench --n 300 --seed 42
open artifacts/report.html                      # self-contained dashboard with CIs
```

Or via `Makefile` / Docker:

```bash
make install-dev && make demo    # run `make help` for all targets
docker compose run --rm aegis    # or `docker compose up gateway`
```

---

## Running with Local or Hosted LLMs (Ollama / vLLM / OpenAI-Compatible)

AEGIS treats local servers as zero-marginal-cost providers (`LocalLLMProvider`, `cost = 0.0`). Any OpenAI-compatible server (`/v1/chat/completions`) works—including **Ollama** / **MLX** on Apple Silicon and **vLLM** on NVIDIA CUDA:

```toml
# aegis.toml
[provider]
provider = "local"                              # "mock" | "local"/"ollama" | "openai"
local_base_url = "http://localhost:11434/v1"    # Ollama default (or vLLM endpoint)
small_model = "qwen2.5:1.5b"
large_model = "qwen2.5:7b"
```

Run over real JSONL traces (OpenAI or ShareGPT format) with automatic local-server probing:

```bash
pip install -e '.[embed]'                       # optional: sentence-transformers for real paraphrases
export AEGIS_PROVIDER=local
export AEGIS_LOCAL_BASE_URL=http://localhost:11434/v1
bash scripts/real_run.sh data/sample_traces.jsonl
```

> **Apple Silicon (Ollama) tip:** Set `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=-1` so small and large models stay resident in unified memory without swap-reload delays. For hosted APIs, set `provider = "openai"` and `AEGIS_API_KEY`. See [docs/REAL_RUN.md](docs/REAL_RUN.md).

---

## Baseline Results (`v1`, Honest Snapshot)

AEGIS never pools synthetic mechanism checks with headline metrics: **Tier-B** measures emergent Zipf repetition, **Tier-A** tests planted-signal recovery, and **Tier-C** stress-tests minimal pairs. Full tables, CIs, and threats to validity live in [docs/RESULTS.md](docs/RESULTS.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

| Metric | Tier-B (`--n 300 --seed 42`, Mock) | Tier-A (Mechanism) | What it actually proves (and where `v1` loses) |
|---|---|---|---|
| **Cost saved %** | **93.41%** `[90.51, 96.07]` | 35.52% | Driven by `0.79` synthetic Zipf duplication over a 20-intent bank. On real-shaped `data/sample_traces.jsonl`, natural duplication is **12.1%** and exact-cache savings are **10.6%**. |
| **Cache hit-rate** | **0.9333** | 0.3562 | `0.79` exact + `0.1433` verifier-gated semantic (formatting variants). |
| **False-hit rate** | **0.3333** `[0.15, 0.58]` | — | Tier-C adversarial worst-case (`n = 40` pairs): word-order swaps defeat the `v1` bag-of-tokens verifier. |
| **Downroute quality Δ** | **0.2767** `[0.23, 0.33]` | 0.2586 | Honest quality loss of the `v1` heuristic router on `mock-small`. |
| **Judge student-vs-gold κ** | **1.0** *(diagnostic)* | — | Mock lexical-separability check (`ECE = 0.1826`), not real-task RQ3 evidence. |
| **Safety / Regressions** | **1.0** / **0/300** | P/R/F1 = 1.0 | Zero invariant violations; deterministic normalized-trajectory replay. |
| **Latency** | p50 5 ms / p95 805 ms | — | End-to-end (misses pay 5 ms overhead); break-even hit-rate = **0.0063**. |
| **RQ1 Node2Vec ablation** | Jaccard **0.6** (18/30 policies) | — | Static Node2Vec (`silhouette = 0.357`, `ARI = 0.546`) does **not** beat interpretable mining in `v1`. |

These measured `v1` limits (word-order false hits, heuristic mis-routes, uncalibrated `ECE = 0.18`, mock-only quality grading, and static post-hoc mining) directly motivate the `v2` architecture in [docs/superpowers/specs/2026-12-28-aegis-design.md](docs/superpowers/specs/2026-12-28-aegis-design.md).

---

## CLI & Configuration

```bash
aegis bench   --n 300 --seed 42        # end-to-end Tier-A + Tier-B pipeline -> artifacts/
aegis sweep   --n 200 --seeds 10       # multi-seed across-seed t-based 95% CIs
aegis mock    --n 200 --db run.sqlite  # run workload into a SQLite trace store
aegis mine    --db run.sqlite          # mine policies + print failure report
aegis report  --kpis artifacts/kpis.json --out artifacts/report.html
aegis gateway --port 8080              # OpenAI-compatible HTTP proxy (needs .[serve])
aegis test                             # run test suite (needs .[dev])
```

Environment overrides (`AEGIS_PROVIDER`, `AEGIS_LOCAL_BASE_URL`, `AEGIS_BASE_URL`, `AEGIS_API_KEY`, `AEGIS_CACHE_STORE`, `AEGIS_REDIS_URL`, `AEGIS_ADMIN_TOKEN`) layer cleanly over [aegis.toml](aegis.toml). See [docs/API.md](docs/API.md) for HTTP endpoints (`/v1/chat/completions`, `/metrics`, `/stats`, `/admin/policies`) and Python APIs.

---

## Repository Layout

```text
aegis/              core Python package (22 modules, numpy-only core)
  schema.py, store.py, config.py, normalize.py, embeddings.py, ann.py, providers.py
  cache.py, router.py, policy.py, gateway.py          # M2 runtime gateway
  workload.py, mock_agent.py                          # M0 deterministic agent + corpora
  miner.py                                            # M3 trace-graph miner + RQ1 ablation
  eval_plane_a.py, eval_plane_b.py, judge.py, stats.py, gold.py, metrics.py  # M4 eval
  datasets.py, real_bench.py, report.py, cli.py       # real-trace runner + CLI
dashboard/          M5 self-contained HTML dashboard renderer
tests/              unit, integration, HTTP, and honesty regression tests (17 test files)
scripts/            demo.sh & real_run.sh
docs/               specs, evolution plan, architecture, API, evaluation, results, thesis
data/               sample_traces.jsonl (30 real-shaped conversations)
```

---

## Documentation Map

| Document | Purpose |
|---|---|
| [docs/superpowers/specs/2026-12-28-aegis-design.md](docs/superpowers/specs/2026-12-28-aegis-design.md) | **v2 Architecture & Research Spec** — ATP, Contrastive GER, Conformal Scoring, Gate-0 fixes, and benchmark protocol |
| [docs/AEGIS_EVOLUTION_PLAN.md](docs/AEGIS_EVOLUTION_PLAN.md) | Code audit, MacBook Air / NVIDIA serving plan, and research roadmap |
| [docs/AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md](docs/AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md) | Threat model, provenance isolation, and deterministic lesson-compiler spec |
| [DESIGN.md](DESIGN.md) · [docs/superpowers/specs/2026-07-31-aegis-design.md](docs/superpowers/specs/2026-07-31-aegis-design.md) | Original `v1` design and adversarial council rationale |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/API.md](docs/API.md) | `v1` module map, canonical schema, HTTP/Python/CLI reference |
| [docs/EVALUATION.md](docs/EVALUATION.md) · [docs/RESULTS.md](docs/RESULTS.md) | Statistical protocol, 3-tier corpus rules, and `v1` benchmark numbers |
| [docs/REAL_RUN.md](docs/REAL_RUN.md) · [docs/ROADMAP.md](docs/ROADMAP.md) | Running on real traces + local models · `v1` status & trade-offs |
| [docs/REPORT.md](docs/REPORT.md) | Capstone technical report |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Dev workflow & changelog |

---

## Optional Extras & License

Install optional capabilities without bloating the core: `.[serve]` (FastAPI + uvicorn + httpx), `.[fast]` (hnswlib), `.[embed]` (sentence-transformers), `.[cache]` (Redis), `.[graph]` (NetworkX + Node2Vec), `.[dev]` (pytest + HTTP test client).

Released under the [MIT License](LICENSE).
