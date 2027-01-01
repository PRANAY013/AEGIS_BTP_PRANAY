# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring

## **Local-First Artificial Cognitive Architecture for Agent Trajectory Prediction, Graph Experience Retrieval, and Calibrated Scoring.**

AEGIS is a local proxy that sits in front of an LLM agent and tries to make it cheaper and more reliable without calling any LLM itself. It does four jobs:
1. Cache repeated requests (exact match + "close enough" semantic match with a safety check).
2. Route easy calls to a small/local model and hard ones to a big model.
3. Remember past agent runs as a graph and reuse the lessons.
4. Predict from the current run so far whether it's about to fail/loop/waste a step.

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

| Layer | Implemented | Remaining / caveats |
|---|---|---|
| **Runtime Gateway (`M2`)** | OpenAI-compatible FastAPI proxy, exact + verifier-gated semantic cache (per-scope bounded indexes, TTL + LRU eviction), heuristic/judge-gated/conformal-ATP/large-only cascade router, shadow-first policy engine, fail-open wrapper, dual-endpoint providers, full `tools`/`tool_calls` + decoding-param pass-through, `/health` + `/v1/models` | Stage-2 NLI verifier deliberately not adopted — the ordered-sequence Stage-1 heuristic verifier already meets the false-hit gate; MacBook/CUDA profiling not recorded |
| **Trajectory Graph & Prediction (`M1` / `M3`)** | SQLite trace store (schema v2 + WAL) + interpretable subpath/fingerprint mining + Node2Vec clustering ablation (`Jaccard = 0.6` vs. interpretable); online prefix **Trajectory Predictor (`ATP`)** with WL motifs, dynamics, recency embeddings, temperature scaling + split-conformal sets, leakage audit, offline `atp-fit` | Real-model ATP evidence not yet collected (offline mock mechanism only) |
| **Experience Memory** | **Contrastive Graph Experience Retrieval (`GER`)** with temporal/task isolation, `previously_enriched == False` guard, admission quotas, ≤96-token deterministic allowlist compiler, shadow default / opt-in enforce; deterministic Wilson-LCB trust tiers (probation quarantine, trusted promotion). Step-6 ablation context arms implemented: `none`, token-matched `placebo`, redacted raw-excerpt `flat_rag` (cosine top-k), `ger`; B5 calibrated ATP failure-risk gate | GER-enforce mode remains opt-in; real-model lesson value not yet measured |
| **Scoring & Evaluation (`M4`)** | Plane A counterfactual replay + Plane B adversarial false-hit check + numpy `DistilledJudge` + grouped splits + paired bootstrap & Holm–Bonferroni + pluggable `TaskOracle`s; offline B0–B5 arm harness (`real_bench.run_arm_bench`, builds artifacts from a baseline store and runs fresh stores) | Live held-out BFCL test-split run and live B0–B5 arm results remain; all headline numbers so far are offline **mock mechanism** results |

**Current step (2027-01-02):** **M2/M3 core is implemented and hardened**, and the Step-6 offline ablation machinery is in place — cache-key/route isolation, bounded retry/backoff, calibrated ordered-sequence verifier/judge, dual serving with `/health` + `/v1/models`, schema v2 (WAL), conformal ATP predictor (fail-closed when uncalibrated), partitioned GER experience store with a ≤96-token lesson compiler (shadow by default), deterministic agent promotion/quarantine (`aegis/policy.py`), B0–B5 arm presets/context modes (placebo, flat RAG, B5 calibrated risk gate), and an offline arm harness. The **live Groq** path, a small **tool-calling agent** (`ToolLoopAgent`), and the **BFCL v3** direct-vs-AEGIS harness work (see [docs/AGENT_AND_BFCL.md](docs/AGENT_AND_BFCL.md) and [docs/STATUS_AUDIT.md](docs/STATUS_AUDIT.md)); the multi-category BFCL split manifest is preregistered (`benchmarks/bfcl/prereg_bfcl_v3.json`: 1800 cases, 725-case test split, SHA-256 committed; scope is 8 Python non-live categories — `irrelevance`, `java`, `javascript`, and `live_*` are excluded; splits are ~40/20/40 by group count, so case fractions can skew). The offline suite is **292 passed / 1 skipped** (293 collected); the package is **19 files** (18 modules + `__init__.py`). **M4 is not done yet**: live held-out BFCL runs and live B0–B5 ablations remain (Steps 5–6 in [docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md)).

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

## CLI & Configuration

```bash
aegis bench   --n 300 --seed 42        # end-to-end Tier-A + Tier-B pipeline -> artifacts/
aegis sweep   --n 200 --seeds 10       # multi-seed across-seed t-based 95% CIs
aegis mock    --n 200 --db run.sqlite  # run workload into a SQLite trace store
aegis mine    --db run.sqlite          # mine policies + print failure report
aegis atp-fit --db run.sqlite --out artifacts/atp.json   # fit/audit ATP predictor
aegis ger-build --db run.sqlite --out artifacts/ger.json # build GER experience index
aegis report  --kpis artifacts/kpis.json --out artifacts/report.html
aegis gateway --port 8080              # OpenAI-compatible HTTP proxy (needs .[serve])
aegis test                             # run test suite (needs .[dev])
```

Live Groq + tool-agent + BFCL v3 smoke checks (credentials in gitignored `.env`):
```bash
make live-check                        # 6/6 provider + gateway checks
make tool-agent                        # real calculator tool call through AEGIS
make live-bench                        # strict labelled real-provider benchmark
make bfcl-register && make bfcl-direct # BFCL v3 direct baseline (isolated venv; default category simple)
```

Environment overrides layer cleanly over [aegis.toml](aegis.toml): provider/dual-provider (`AEGIS_PROVIDER`, `AEGIS_SMALL_PROVIDER`, `AEGIS_LARGE_PROVIDER`, `AEGIS_LOCAL_BASE_URL`, `AEGIS_BASE_URL`, `AEGIS_SMALL_BASE_URL`, `AEGIS_LARGE_BASE_URL`, `AEGIS_API_KEY`), models (`AEGIS_MODEL_PRESET`, `AEGIS_SMALL_MODEL`, `AEGIS_LARGE_MODEL`, `AEGIS_REASONING_EFFORT`, `AEGIS_PROVIDER_MAX_RETRIES`, `AEGIS_PROVIDER_RETRY_BACKOFF_S`, `AEGIS_PROVIDER_RETRY_MAX_S`), cache/embedder (`AEGIS_CACHE_STORE`, `AEGIS_REDIS_URL`, `AEGIS_EMBEDDER`, `AEGIS_NAMESPACE`), M3/context arms (`AEGIS_ATP_MODEL_PATH`, `AEGIS_EXPERIENCE_PATH`, `AEGIS_GER_ENFORCE`, `AEGIS_CONTEXT_MODE`, `AEGIS_CONTEXT_ENFORCE`, `AEGIS_GER_RISK_GATE`, `AEGIS_FLAT_RAG_PATH`, `AEGIS_CONTEXT_TOKEN_BUDGET`, `AEGIS_AGENT_TIERING`, `AEGIS_AGENT_MIN_PROMOTE`, `AEGIS_AGENT_PROMOTE_LCB`, `AEGIS_AGENT_MIN_PROBATION`, `AEGIS_AGENT_PROBATION_RATE`, `AEGIS_COGNITIVE_BUDGET_MS`), and admin (`AEGIS_ADMIN_TOKEN`, `AEGIS_ALLOW_INSECURE_LOCAL_ADMIN`). See [docs/API.md](docs/API.md) for HTTP endpoints (`/v1/chat/completions`, `/health`, `/v1/models`, `/metrics`, `/stats`, `/admin/policies`) and Python APIs.

---

## Repository Layout

```text
aegis/              core Python package (numpy-only core)
  schema.py, store.py, config.py, providers.py         # data model, SQLite store, config, LLM providers
  cache.py, embeddings.py, policy.py, gateway.py       # M2 runtime: keys+caches, embedder+ANN, routing+tiers, gateway
  workload.py, tool_agent.py                           # M0 deterministic workloads/agent + local tool agent
  miner.py                                             # M3 trace-graph miner + RQ1 ablation
  predictor.py, experience.py                          # M3 ATP (fit/dataset) + GER lesson store
  eval.py, judge.py, metrics.py                        # M4 planes A/B + judge + stats/KPIs + HTML report
  real_bench.py, cli.py                                # real-trace runner + end-to-end CLI
benchmarks/bfcl/    BFCL v3 adapter + isolated venv requirements
tests/              unit, integration, HTTP, and honesty regression tests (26 files: 25 test modules + conftest)
scripts/            demo.sh, real_run.sh, live_check.py, tool_agent_live.py
docs/               specs, status audit, evolution plan, architecture, API, evaluation, results
data/               sample_traces.jsonl (30 real-shaped), live_eval.jsonl (10 labelled)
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
| [docs/AGENT_AND_BFCL.md](docs/AGENT_AND_BFCL.md) · [docs/STATUS_AUDIT.md](docs/STATUS_AUDIT.md) | Simple tool agent + BFCL v3 choices · evidence-based status audit |
| [docs/REPORT.md](docs/REPORT.md) | Capstone technical report |
| [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) | Dev workflow & changelog |

---

## Optional Extras & License

Install optional capabilities without bloating the core: `.[serve]` (FastAPI + uvicorn + httpx), `.[fast]` (hnswlib), `.[embed]` (sentence-transformers), `.[cache]` (Redis), `.[graph]` (NetworkX + Node2Vec), `.[dev]` (pytest + HTTP test client).

Released under the [MIT License](LICENSE).
