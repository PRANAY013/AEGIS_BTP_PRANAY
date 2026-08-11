# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring

**A local-first infrastructure platform that makes any LLM agent cheaper and more reliable, with essentially zero LLM cost at its own runtime.**

- **Author:** Pranay Pandey (2K23/CS/308, DTU)
- **Type:** B.Tech Capstone Project (BTP) — target duration 5–6 months
- **Status:** Design / Spec (pre-implementation)
- **Date:** 2026-07-31

---

## 1. Context & Motivation

LLM agents are expensive and unreliable *at runtime*: every step is a paid, high-latency, non-deterministic API call, and failures (loops, hallucinated tools, schema violations, silent quality regressions) are hard to catch. Most existing tooling either (a) reduces cost by calling *more* LLMs (LLM-driven optimizers/judges), which reintroduces runtime cost and non-determinism, or (b) is a single point-tool (a cache, or a router, or a tracer) rather than an end-to-end system.

**AEGIS** is the missing middle: a cohesive, **local-first** platform covering the full lifecycle of agent efficiency and reliability — **observe → analyze → optimize → evaluate → report** — where every AEGIS component runs on local CPU (embeddings, ANN search, graph algorithms, small classifiers, deterministic replay). **The only LLM in the picture is the agent being optimized; AEGIS's own machinery never depends on one at runtime.**

**Intended outcome:** point AEGIS at an agent (real or the bundled mock), and it (1) records everything, (2) mines the traces as graphs to find waste and failure patterns, (3) serves runtime cost/latency reductions via a caching + cascade-routing gateway, (4) proves the gains for free via deterministic replay + a distilled local judge, and (5) reports hard numbers ($ saved, ms saved, reliability up) on a dashboard.

### 1.1 Relationship to prior work (and why this is distinct)
- The author's Adobe/MHSC work is **LLM-driven, online** harness *optimization*. AEGIS is a **deterministic, local-first, graph-analytics + caching/routing** *platform* with a **zero-LLM eval loop**. Same domain, genuinely different artifact and method — clean novelty for a viva.
- Reuses the author's demonstrated strengths: Langfuse-style telemetry, LLM cost benchmarking, graph ML (Node2Vec, K-Means/Fuzzy C-Means, Neo4j), Rust + Redis + FastAPI systems work, and eval-gate design.

---

## 2. Goals & Non-Goals

### Goals
1. **Negligible runtime cost** for AEGIS itself — local CPU only; no AEGIS-internal LLM calls on the hot path.
2. **Measurable impact** — headline metrics: $ saved / 1k requests, latency p50/p95 reduction, cache hit-rate at a quality bar, token-prune %, failure-detection %, distilled-judge agreement (κ), regressions caught.
3. **End-to-end & self-contained** — bundled mock agent + workload generator; runs fully offline via Docker Compose.
4. **Big-Tech-grade engineering** — clean module boundaries, typed interfaces, tests, CI, benchmarks, ablations, docs.
5. **Agent-agnostic** — works with any OpenAI/Anthropic-style endpoint via the gateway; no code changes in the target agent beyond a base-URL swap.

### Non-Goals
- Not training or fine-tuning large models.
- Not an online, LLM-driven harness optimizer (that's the author's separate Adobe work).
- Not a hosted SaaS — local-first by design (a cloud deploy is a stretch goal, not core).
- Not a general observability suite competitor; trace ingest is scoped to what the analysis/eval loop needs.

---

## 3. Design Principles
- **Local-first, zero-runtime-LLM:** every AEGIS runtime path uses local embeddings (`all-MiniLM-L6-v2`), ANN, graph algorithms, or small classifiers. LLMs appear only offline (labeling the distilled judge) or as the *proxied target*.
- **Extreme simplification via boundaries:** the system is large but composed of small, independently testable modules with well-defined interfaces. Each module answers: *what does it do, how do you use it, what does it depend on?*
- **Determinism where it matters:** replay, graph mining, and scoring are deterministic and seedable, so results are reproducible and eval is free.
- **Everything is measured:** no optimization ships without a before→after number on the benchmark corpus.

---

## 4. System Architecture

```
                         ┌──────────────────────────────┐
   (M0) Mock Agent  ─────▶│      (M2) AgentGate           │────▶ [ LLM provider ]
   & Workload Gen         │  Rust hot-path proxy +        │
        │                 │  Python control plane         │
        │                 │  • semantic cache (ANN+Redis) │
        │  every request  │  • cascade router (sm→lg)     │
        │  is also a      │  • policy engine (from M3)    │
        │  trace          └───────────────┬───────────────┘
        ▼                                 │ emits normalized traces
  ┌───────────────────┐                   ▼
  │ (M1) Trace Store  │◀──────────────────┘
  │  ingest + schema  │
  └─────────┬─────────┘
            │ traces
            ▼
  ┌───────────────────┐   policies (routing / prune / risk)   ┌───────────────────┐
  │ (M3) TraceGraph   │──────────────────────────────────────▶│ (M2) policy engine│
  │  Miner (offline)  │                                        └───────────────────┘
  │  Node2Vec + clust │
  └─────────┬─────────┘
            │ candidate improvements
            ▼
  ┌───────────────────────────────┐   measures cost/latency/quality delta
  │ (M4) Eval Suite (offline, $0)  │◀──────────────────────────────────────┐
  │  • deterministic replay        │                                        │
  │  • trajectory-diff regression  │                                        │
  │  • distilled local judge       │                                        │
  └─────────┬──────────────────────┘                                        │
            │ metrics                                                        │
            ▼                                                                │
  ┌───────────────────┐                                                     │
  │ (M5) Dashboard    │─────────────────────────────────────────────────────┘
  │  cost/latency/    │
  │  reliability,     │
  │  before → after   │
  └───────────────────┘
```

**Data flow:** M0 (or a real agent) calls through **M2** → M2 serves cache hits / routes / applies policies and forwards misses to the provider → every request is normalized into a trace in **M1** → **M3** mines traces into graphs and emits policies (routing thresholds, prunable tool-call patterns, risk signals) consumed by M2 → **M4** replays traces deterministically and scores quality with the distilled judge to prove deltas for free → **M5** visualizes the money and reliability saved.

---

## 5. Module Specifications

### M0 · Mock Agent & Workload Generator
- **Purpose:** make the platform self-contained — generate realistic, controllable agent workloads and traces without any external system.
- **What it does:** a deterministic, seedable ReAct-style agent that plans, calls a small tool registry (search stub, calculator, retrieval stub, etc.), and issues LLM calls (routed through M2). Ships with scenario templates and a workload generator that can produce N runs with tunable duplication rate, difficulty mix, and injected failure modes (loops, bad tool args, schema violations) for benchmarking the rest of the platform.
- **Interface:** CLI (`aegis-mock run --scenarios scenarios.yaml --n 1000 --seed 42`) + Python API.
- **Depends on:** M2 base URL (for LLM calls), a config file.
- **Notes:** can optionally point at a real cheap/local model for realism, but defaults to a deterministic stub so benchmarks are free and reproducible.

### M1 · Trace Store & Ingest
- **Purpose:** normalized, queryable record of every agent step.
- **What it does:** accepts traces (OpenTelemetry/Langfuse-style) via HTTP and from the gateway; validates against a canonical schema; stores prompts, tool calls, responses, trajectory edges, tokens, cost, latency, model, and outcome flags.
- **Interface:** `POST /traces` (batch), typed Python client, SQL query layer.
- **Storage:** SQLite for dev, Postgres for scale (same schema); DuckDB optional for fast analytics.
- **Depends on:** the trace schema (§6).

### M2 · AgentGate (runtime gateway — the core infra piece)
- **Purpose:** cut runtime cost and latency transparently; the only always-on component.
- **Data plane (Rust):** an async reverse proxy (Axum/Actix) exposing an OpenAI/Anthropic-compatible endpoint. Hot path: embed request (local MiniLM) → ANN lookup (hnswlib/FAISS) in the semantic cache → on hit above similarity threshold, return cached response (zero LLM call); on miss, apply routing policy and forward. Target overhead: sub-millisecond excluding embedding.
- **Semantic cache:** local embeddings + ANN index + Redis-backed store; tunable similarity threshold, TTL, and eviction (LRU + quality-aware).
- **Cascade router:** a small offline-trained difficulty classifier routes "easy" requests to a small/cheap/local model and escalates "hard" ones to the large model; confidence-calibrated with an escalation-on-uncertainty fallback.
- **Policy engine:** consumes M3 policies (routing thresholds, prunable patterns, risk flags) and applies them; hot-reloadable.
- **Control plane (Python/FastAPI):** config, policy management, index build/refresh, metrics export.
- **Interface:** `POST /v1/chat/completions` (compatible), `/admin/policies`, `/metrics`.
- **Depends on:** M1 (emits traces), Redis, local embedding model, M3 policies.

### M3 · TraceGraph Miner (offline analysis)
- **Purpose:** find *why* runs are wasteful or failing, and turn that into policies M2 can apply.
- **What it does:** builds trajectory graphs (nodes = states/tool-calls, edges = transitions) from M1; computes Node2Vec embeddings; clusters (K-Means / Fuzzy C-Means) to (a) surface recurring failure modes and (b) detect redundant/prunable tool-call subpaths. Emits: routing policy hints, prune rules, and risk scores.
- **Interface:** `aegis-mine run` → writes a policy bundle + a failure-mode report.
- **Depends on:** M1 traces; NetworkX + node2vec + scikit-learn.
- **Fancy/novel core:** graph-mined trajectory policies driving a runtime cache/router is the publishable contribution.

### M4 · Eval Suite (offline, $0 runtime LLM)
- **Purpose:** prove that M2/M3 changes actually help — for free and deterministically.
- **Deterministic replay:** re-runs recorded traces with the LLM mocked from the trace, so eval costs $0 and is instant; detects regressions via **trajectory-diff** against golden runs + invariant assertions (no illegal tool, schema valid, terminates).
- **Distilled local judge:** offline, a large LLM labels a dataset once; AEGIS distills a small CPU scorer (sentence-embedding + logistic-regression/MLP) that scores output quality at runtime for ~free. Includes **active learning** (label the most informative samples) and reports the **cost-vs-agreement Pareto** and Cohen's κ vs the real judge.
- **Interface:** `aegis-eval replay ...`, `aegis-eval judge ...`; emits metrics to M1/M5.
- **Depends on:** M1 traces; PyTorch/scikit-learn; a one-time LLM labeling budget (dev cost only).

### M5 · Dashboard
- **Purpose:** make the impact legible.
- **What it does:** Next.js/React app showing live and before→after: $ saved / 1k req, latency p50/p95, cache hit-rate, routing accuracy, token-prune %, failure-detection %, judge agreement, regressions caught. Drill-down into individual traces and clusters.
- **Interface:** reads M1 + metrics endpoints.
- **Depends on:** M1, M2 `/metrics`, M4 outputs.

---

## 6. Cross-Cutting Concerns

### 6.1 Canonical Trace Schema (used by M0/M1/M2/M3/M4)
```
Trace { trace_id, session_id, agent_id, started_at, ended_at, outcome, total_cost, total_latency_ms }
Span  { span_id, trace_id, parent_id, kind(llm|tool|plan), model, prompt_hash,
        input, output, tokens_in, tokens_out, cost, latency_ms, ts, flags[] }
Edge  { trace_id, from_span, to_span, transition_type }   # trajectory graph
```
`flags` capture reliability signals: `loop`, `hallucinated_tool`, `schema_violation`, `no_terminate`, `low_quality`.

### 6.2 Configuration
Single `aegis.toml` per deployment: provider keys, model tiers (small/large/local), similarity threshold, cache TTL/eviction, routing policy path, storage backend. Hot-reloadable where safe.

### 6.3 Error Handling & Safety
- Gateway **fails open**: on any AEGIS-internal error (cache miss, index unavailable, policy parse error) it transparently forwards to the provider — AEGIS can never make an agent *fail*, only cheaper/faster.
- Cache correctness: similarity threshold tuned on the benchmark to bound quality loss; quality-aware eviction; optional per-route "no-cache" markers.
- Determinism: all offline stages seedable; replay is byte-stable against recorded outputs.
- Secrets: provider keys via env/secret store, never logged; traces store prompt **hashes** plus optionally redacted payloads.

### 6.4 Security & Privacy
- Local-first; no data leaves the host except the proxied provider call.
- PII redaction hook on ingest; configurable payload retention.

---

## 7. Measurable Impact & Benchmark Methodology
- **Benchmark corpus:** M0-generated workloads (tunable duplication/difficulty/failure mix) + open agent/chat-trace datasets + synthetic edge cases. Fixed seeds for reproducibility.
- **Headline KPIs:** $ saved / 1k requests; latency p50/p95 reduction; cache hit-rate @ quality bar; token-prune %; failure-detection %; distilled-judge κ vs LLM judge; runtime judging cost (→ ~0); regressions caught.
- **Ablations:** cache-only vs router-only vs both; with/without M3 policies; judge size vs agreement; similarity threshold sweep (quality vs hit-rate curve).
- **Reporting:** a results section / mini-paper with tables + curves, mirroring the author's Adobe-style cost-benchmark rigor.

---

## 8. Testing Strategy
- **Unit:** schema validation, cache key/embedding logic, router classifier, graph builders, trajectory-diff, judge scorer.
- **Integration:** M0 → M2 → M1 → M3 → M2 (policy round-trip); replay determinism; fail-open behavior under injected faults.
- **Property/invariant:** replayed trajectories satisfy safety invariants; cache never returns below-threshold matches.
- **Benchmark-as-test:** CI runs a small fixed corpus and asserts KPI regressions don't creep in.
- **CI:** GitHub Actions — lint, unit, integration, mini-benchmark on every PR.

---

## 9. Tech Stack
- **Rust** (Axum/Actix, hnswlib) — M2 data plane.
- **Python 3.11+** (FastAPI, sentence-transformers, FAISS/hnswlib, NetworkX, node2vec, scikit-learn, PyTorch) — M0, M1 control, M3, M4.
- **TypeScript / Next.js / React** — M5 dashboard.
- **Redis** — cache store. **SQLite/Postgres** (+ optional DuckDB) — trace store. **Neo4j** (optional) — graph viz.
- **Docker Compose** — one-command local stack. **GitHub Actions** — CI.

---

## 10. 5–6 Month Roadmap (each phase = shippable + demoable)

| Month | Milestone | Demoable outcome |
|---|---|---|
| **1** | M1 trace store + schema; M0 mock agent + workload generator; benchmark corpus | Generate 1k reproducible traces, query them |
| **2** | M2 semantic cache (Rust proxy + local embeddings + ANN + Redis + eviction) | First hard $/latency numbers on cache hits |
| **3** | M2 cascade router + calibration; small↔large policy; fail-open hardening | Cost curve: cache + routing vs baseline |
| **4** | M3 TraceGraph miner (Node2Vec + clustering) → failure mining + prune/routing policies → M2 | Policy round-trip; token-prune % + failure report |
| **5** | M4 deterministic replay + trajectory-diff regression + distilled judge (active learning) | $0 eval loop; judge κ + Pareto |
| **6** | M5 dashboard; full end-to-end benchmark + ablations; docs + write-up/mini-paper | Before→after dashboard; final results |

---

## 11. Novelty & BTP Defensibility
- **Contribution:** graph-mined trajectory policies driving a **local-first** runtime cache/router, validated by a **zero-LLM** deterministic-replay + distilled-judge eval loop — a combination not offered by existing point tools (GPTCache, LiteLLM, Portkey) or LLM-driven optimizers.
- **Distinct from Adobe/MHSC:** deterministic + local + graph-analytics vs LLM-driven + online — same expertise, different method and artifact.

---

## 12. Risks & Mitigations
- **Cache quality loss** → threshold tuned on benchmark; quality-aware eviction; ablation curve reported.
- **Router mis-escalation** → confidence calibration + escalate-on-uncertainty; fail-open.
- **Rust scope risk** → Rust limited to the M2 data plane; a Python proxy fallback exists if time-boxed.
- **Distilled-judge drift** → active learning + periodic re-labeling; report agreement bounds.
- **Scope (5 modules + mock agent)** → phased roadmap; each month independently demoable, so partial completion still yields a defensible project.

---

## 13. Open Questions
1. Which small/local model tier for the cascade router's "small" leg (e.g., a 1–3B local model vs a cheap hosted mini)?
2. Postgres from day one, or SQLite→Postgres migration later?
3. Neo4j for graph viz, or keep graphs in-process (NetworkX) and render in M5 only?
