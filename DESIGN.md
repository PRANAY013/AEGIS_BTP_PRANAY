# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring

**A local-first platform that makes any LLM agent measurably cheaper and more reliable, with essentially zero LLM cost at its own runtime — and proves it with honest, reproducible science.**

- **Author:** Pranay Pandey (2K23/CS/308, DTU)
- **Type:** B.Tech Capstone (BTP) — 5–6 months, solo
- **Status:** Design (reconciled after adversarial council review) — v1 + v2 core implemented; M4 live evaluation pending
- **Date:** 2026-07-31
- **Design principle above all others:** *Simpler stack, deeper rigor. Code is a means, not the end. No component ships unless it moves a headline metric or is required for correctness/safety.*

> This document supersedes `docs/superpowers/specs/2026-07-31-aegis-design.md`. It folds in the consensus of a 4-critic adversarial design review (simplification, viva-defensibility, systems-correctness, and evaluation-methodology). The changes are deliberate: cut the ballast (Rust hot-path, Neo4j, Postgres, DuckDB, résumé-driven ML), and invest that runway into the rigor that turns "impressive-looking" into "true."

> **Implementation status (2027-01-02).** All six modules are built, wired, and tested (`aegis/`, **19 files = 18 modules + `__init__.py`**; `tests/`, **26 files = 25 test modules + `conftest.py`**; **293 tests — 292 passed / 1 skipped**; see `docs/EXECUTION_PLAN.md`). This status paragraph supersedes the v1 "complete" wording: the **Tier-B emergent-structure synthetic corpus** (`workload.generate_tier_b`), **dual-tier bench** (`aegis bench`), **gold-label plumbing** (`judge.load_gold` / `judge.gold_label`), **local-LLM provider** (`providers.LocalLLMProvider`), **dual serving + `[pricing]` + measured cognitive latency** (`providers.DualProvider`, `gateway.py`), **online prefix ATP** (`predictor.py`, fail-closed when uncalibrated), **partitioned contrastive GER** (`experience.py`, shadow by default), **deterministic agent promotion/quarantine** (`policy.py`), and the **Step-6 B0–B5 offline arm harness** (`ARM_PRESETS`, `context_mode`, `real_bench.run_arm_bench`) are implemented and tested. **Superseded v1 details:** the v1 false-hit worst case was `0.3333` on word-order pairs; the shipped ordered-sequence `HeuristicVerifier` reaches `0.0` on the same 40-pair mock set (Stage-2 NLI was deliberately not adopted). Latency is now measured per stage/per span (`Decision.cognitive_latency_ms`); the old fixed `5 ms` overhead constant is gone (generation latency remains mock-modelled offline). The **live hosted Groq provider path, `ToolLoopAgent`, and BFCL v3 smoke** ran; BFCL manifest is preregistered (`benchmarks/bfcl/prereg_bfcl_v3.json`, 725-case test split, verified SHA-256), but **live held-out BFCL runs and live B0–B5 arm results remain pending** (M4). Real hosted/local model benchmarking and sentence-transformer embeddings are implemented/tested against fakes; live BFCL runs are the gating external step.

---

## 1. Context & Motivation

LLM agents are expensive and unreliable **at runtime**: every step is a paid, high-latency, non-deterministic API call, and failures (loops, hallucinated tools, schema violations, silent quality regressions) are hard to catch. Existing tooling either reduces cost by calling *more* LLMs (re-introducing runtime cost and non-determinism) or is a single point-tool (a cache, or a router, or a tracer).

**AEGIS** is a cohesive, **local-first** platform for the full lifecycle of agent efficiency and reliability — **observe → analyze → optimize → evaluate → report** — where every AEGIS component runs on local CPU (embeddings, ANN, graph algorithms, small classifiers, deterministic replay). **The only LLM in the picture is the agent being optimized; AEGIS's own machinery never depends on one at runtime.** The one exception is a *one-time, offline* labeling budget to build a distilled scorer (dev cost only, never runtime).

**Intended outcome:** point AEGIS at an agent (real or the bundled mock), and it (1) records everything with full decision metadata, (2) mines traces as graphs to surface waste and failure patterns and emit *policies*, (3) serves runtime cost/latency reductions via a **safe-by-default** caching + routing gateway, (4) proves the gains with a split eval — free deterministic cost/latency/safety measurement plus a bounded, honest quality pass — and (5) reports hard numbers **with confidence intervals** on a dashboard.

---

## 2. Research Questions & Contribution

AEGIS is framed as testable research, not a feature bundle.

- **RQ1 (core / novel):** Can the **offline graph structure of past agent trajectories** predict — *without any LLM call* — which future requests are safe to cache or down-route, and which tool-calls are redundant? Does a learned graph representation (Node2Vec + clustering) beat a trivial interpretable baseline (n-gram / exact-subpath dedup) at generating these policies?
- **RQ2 (efficiency):** On **real** agent-trace workloads (not self-injected), how much end-to-end **cost** and **latency** does a safe-by-default semantic cache + cascade router save, and at what measured **false-hit** and **mis-route** cost?
- **RQ3 (eval):** How much task-quality signal can a **distilled CPU scorer** preserve *relative to human ground truth* (not merely relative to its noisy LLM teacher), and can it be **calibrated** well enough to gate caching decisions?

**The contribution is RQ1's mechanism** — a formally-specified operator mapping mined trajectory structure to runtime cache/route/prune policies, validated against a trivial baseline and by a **zero-LLM** cost/latency/safety eval loop. Cache/router/replay/judge are, individually, known techniques (see §3); AEGIS's claim rests on RQ1, measured honestly.

---

## 3. Related Work & Positioning

| Capability | GPTCache | FrugalGPT / RouteLLM | LiteLLM / Portkey | Langfuse / Helicone | VCR-style replay | JudgeLM / Prometheus | **AEGIS** |
|---|---|---|---|---|---|---|---|
| Semantic cache | ✅ | — | partial | — | — | — | ✅ (safe-by-default + verifier + false-hit KPI) |
| Cascade / model routing | — | ✅ | partial | — | — | — | ✅ (heuristic + judge-gated v1) |
| Trace/telemetry store | — | — | — | ✅ | — | — | ✅ (+ decision metadata) |
| Deterministic record/replay | — | — | — | — | ✅ | — | ✅ (reframed: cost/latency/safety only) |
| Distilled local judge | — | — | — | — | — | ✅ | ✅ (+ human-gold + calibration) |
| **Graph-mined trajectory → runtime policy** | — | — | — | — | — | — | **✅ (the novel core, RQ1)** |
| Zero-runtime-LLM, local-first, integrated loop | — | — | — | — | — | — | **✅** |

**Honest stance:** every column except the last two exists somewhere. AEGIS's defensible novelty is the **graph-to-policy operator** and its validation inside a **zero-LLM, local-first, closed measurement loop**. "Local-first / zero-runtime-LLM" is an *engineering requirement*, not a scientific claim.

---

## 4. Goals & Non-Goals

### Goals
1. **Negligible runtime cost** for AEGIS itself — local CPU only; no AEGIS-internal LLM call on the hot path.
2. **Honest, reproducible measurable impact** — headline numbers on **real** traces, with CIs, on a held-out split.
3. **Safe by default** — AEGIS can never make an agent produce a *wrong or failed* answer it wouldn't otherwise; it can only make it cheaper/faster, and every risky optimization is opt-in, verified, and observable.
4. **End-to-end & self-contained** — bundled mock agent, one-command Docker Compose, fully offline.
5. **Agent-agnostic** — any OpenAI/Anthropic-style endpoint via a base-URL swap.

### Non-Goals
- Not training/fine-tuning large models.
- Not an online, LLM-driven harness optimizer (that is the author's separate Adobe work — see §16).
- Not a hosted SaaS; not a general observability competitor.
- Not "scale to production traffic" — local-first, single-host, benchmark-driven.

---

## 5. Design Principles
1. **Value-per-complexity test.** No component ships unless it moves a §12 headline metric or is required for correctness/safety. (This rule alone cut Rust, Neo4j, Postgres, DuckDB, active learning from v1.)
2. **Local-first, zero-runtime-LLM.** Runtime uses local embeddings (`all-MiniLM-L6-v2`), ANN, graph algorithms, small classifiers. LLMs appear only offline (one-time labeling) or as the *proxied target*.
3. **Safe by default.** Exact-match before semantic; verifier before a semantic hit is served; shadow/canary before any policy touches the hot path; fail-open on any internal error.
4. **Honest measurement.** Cost and latency are reported separately; every headline number has a CI and a held-out split; self-generated data is never a headline result.
5. **Simplicity via boundaries.** Large system, small independently-testable modules with typed interfaces. Each answers: *what does it do, how do you use it, what does it depend on?*

---

## 6. Architecture

```
   (M0) Mock Agent  ───▶  (M2) AgentGate  ───▶  [ LLM provider ]
   & Workload Gen         Python FastAPI proxy
        │                 • exact-match cache (safe)
        │  every request  • semantic cache (opt-in + verifier)
        │  + AEGIS        • router (heuristic + judge-gate)
        │  decision meta  • policy engine (SHADOW by default)
        ▼                 • fail-open, decision log
   (M1) Trace Store  ◀────┘   emits traces + decision metadata
   SQLite, schema_version
        │ traces
        ▼
   (M3) TraceGraph Miner (OFFLINE)
   • primary: interpretable subpath/n-gram mining → policies
   • ablation: Node2Vec + clustering (cluster-validity protocol)
   • emits: routing/cache hints + prune RECOMMENDATIONS
        │ policies (applied in shadow, promoted only after A/B)
        ▼
   (M2) policy engine  ──measured by──▶  (M4) Eval Suite (OFFLINE)
                                          Plane A (FREE, deterministic):
                                            cost, latency, safety, regression
                                          Plane B (BOUNDED, paid one-time):
                                            quality via real generations
                                            + distilled judge vs HUMAN gold
        │ metrics (with CIs, tiered, negative results shown)
        ▼
   (M5) Dashboard  — before→after, cost vs latency separated, tiers labeled
```

**Stack is deliberately boring:** Python everywhere, SQLite, NetworkX in-process, Redis for the cache store, a light dashboard. Rust / Postgres / Neo4j / Node2Vec-as-primary are **explicit stretch goals** (§18), each gated behind a measured justification.

---

## 7. Module Specifications

### M0 · Mock Agent & Workload Generator *(mechanism-tier only)*
- **Purpose:** a deterministic, seedable ReAct-style agent that exercises the platform end-to-end and produces **planted-signal** corpora for unit/mechanism checks.
- **Behavior:** plans, calls a small tool registry (search/calc/retrieval stubs), issues LLM calls through M2; a generator produces N seeded runs with tunable duplication/difficulty and **injected** failure modes (loops, bad tool args, schema violations).
- **Hard rule:** M0 data is **never** a headline result. It is used only to prove the machinery *recovers a planted signal* ("given X% planted duplication we recover Y%"), and its ground-truth labels are **held out** from M3/M4 at mine/eval time (no grading your own homework).
- **Interface:** `aegis-mock run --scenarios s.yaml --n 1000 --seed 42`.

### M1 · Trace Store & Ingest
- **Purpose:** normalized, queryable record of every step **and every AEGIS decision**.
- **Storage:** **SQLite only** (schema portable if ever needed). `schema_version` on every record.
- **Schema (§9.1)** records the *full normalized request* (system prompt + all messages + tool defs + decoding params), an `exact_key` (hash) **and** an `embedding`, plus AEGIS decision metadata (hit/miss, similarity, chosen route, applied policy, fail-open flag).
- **Enrichment staging is explicit:** raw spans at ingest; reliability `flags` (`loop`, `hallucinated_tool`, `schema_violation`, `no_terminate`, `low_quality`) added by detectors/judge in a later, versioned pass — never by the same component that later trains on them.
- **Interface:** `POST /traces`, typed Python client, SQL layer.

### M2 · AgentGate *(runtime gateway — Python)*
- **Purpose:** cut runtime cost/latency transparently and **safely**. The only always-on component.
- **Implementation:** async **FastAPI** reverse proxy exposing an OpenAI/Anthropic-compatible endpoint (incl. streaming with tee-to-trace). Rust is a stretch goal justified only by a throughput benchmark (§18).
- **Caching (safe-by-default):**
  - **Exact-match cache** on the full normalized request hash — always safe, captures true duplicates.
  - **Semantic cache** — *opt-in per route*, restricted to idempotent/stateless/context-free classes. Every semantic hit passes a **second-stage verifier** (cross-encoder / NLI entailment, plus a minimal-pair guard on entity/number/negation diffs) before it is served. **False-hit rate is a first-class KPI.**
  - Redis-backed store; TTL + LRU eviction. Threshold tuned on a **dev split only**.
- **Router (v1 = heuristic + judge-gate):** cheap heuristics + optional judge-gated escalation route "easy" requests to a small model, escalate on low confidence. A *learned* difficulty classifier is a stretch goal (§18) with reported mis-route rate + downstream quality delta. **Note:** a small model on local CPU can be *slower* — small-leg latency is measured and reported, not assumed.
- **Policy engine:** consumes M3 policies but applies them in **shadow mode by default** (logged, not enforced); promotion to enforcement requires an A/B win (§11). Hot-reloadable; **kill-switch** per policy.
- **Fail-open:** any internal error (index down, verifier error, policy parse fail) → transparently forward to provider. A **fail-open-rate** health metric alerts when benefits silently vanish.
- **Interface:** `POST /v1/chat/completions`, `/admin/policies`, `/metrics`.

### M3 · TraceGraph Miner *(offline analysis — the novel core)*
- **Purpose:** find *why* runs are wasteful/failing and emit policies (RQ1).
- **Primary method (interpretable):** build trajectory graphs (nodes = typed states/tool-calls, edges = transitions); mine recurring subpaths / n-grams / exact-dedup to produce **human-readable** routing/cache hints and prune **recommendations**.
- **Ablation (learned):** Node2Vec embeddings + clustering, under a **cluster-validity protocol** (§11): K chosen by silhouette/gap, stability via ARI across ≥10 seeds, external validation against *held-out* M0 labels, human naming, and a **downstream-utility significance test**. If the learned method does not beat the interpretable baseline on policy quality, the paper says so — that is still a valid, honest result.
- **Cluster→policy operator (formally specified):** each output is `{scope, condition, action, expected_effect, confidence}` where `action ∈ {cache-eligible, downroute, prune-recommend, risk-flag}`. Prune outputs are **recommendations only** — never silent hot-path mutations.
- **Interface:** `aegis-mine run` → policy bundle + failure-mode report.

### M4 · Eval Suite *(two explicitly-labeled planes)*
- **Plane A — FREE & deterministic** (what replay can honestly do):
  - **Harness/infra regression:** fixed recorded outputs → assert agent code still yields the same *normalized* trajectory (with a defined diff tolerance — provider outputs are **not** byte-reproducible).
  - **Safety invariants:** no illegal tool, schema valid, terminates, no loop.
  - **Counterfactual cost & latency:** replay the *decision layer* over recorded requests — 0 tokens per hit, mini price per down-route — computed from traces with **no new generations**. This is the legitimate "free money" story.
- **Plane B — BOUNDED & paid, one-time** (quality; not deterministic-from-old-outputs):
  - Any output-changing optimization needs **new generations**: run the model once on semantic-hit / down-routed / pruned prompts and judge vs the large model.
  - **Distilled judge** trained on a one-time offline LLM labeling; validated against a **human gold set** (few hundred items, ≥2 annotators, report human–human κ as the ceiling). Report **student-vs-gold and teacher-vs-gold** (student-vs-teacher κ is a diagnostic only), plus **calibration** (ECE, Brier) since the judge gates caching.
- **Interface:** `aegis-eval replay …`, `aegis-eval quality …`.

### M5 · Dashboard
- **Purpose:** make impact legible **and honest**.
- **Behavior:** light Next.js/React app (or a static-rendered report) reading M1 + `/metrics` + M4 outputs. Shows before→after with **cost and latency separated**, **CIs on every number**, **corpus tier labeled** (mechanism vs real vs adversarial), the **break-even hit-rate**, false-hit and mis-route rates, and **negative results** (where AEGIS loses). Renders trajectory graphs directly from trace edges (NetworkX → Cytoscape/d3) — no graph DB.

---

## 9. Cross-Cutting Concerns

### 9.1 Canonical Trace & Decision Schema
```
Trace   { trace_id, session_id, agent_id, schema_version, started_at, ended_at,
          outcome, total_cost, total_latency_ms }
Span    { span_id, trace_id, parent_id, kind(llm|tool|plan),
          request_fingerprint,        # hash of system+messages+tools+decoding params
          exact_key, embedding,       # exact + semantic keys
          request_params,             # model, temperature, top_p, max_tokens, seed, stop, response_format
          input, output, tokens_in, tokens_out, cost, latency_ms, ts, flags[] }
Edge     { trace_id, from_span, to_span, transition_type }        # trajectory graph
Decision { span_id, cache_result(exact_hit|semantic_hit|miss), similarity,
          verifier_pass, route_chosen, policy_applied, shadow(bool), fail_open(bool) }
```
The cache/replay key is the **full normalized request** — never just the last user message.

### 9.2 Configuration
Single `aegis.toml`: provider keys (env/secret store, never logged), model tiers, per-route cache mode (off/exact/semantic), similarity threshold, TTL/eviction, policy path + shadow/enforce flag, kill-switches.

### 9.3 Error Handling, Safety & Determinism
- **Fail-open** on any internal error; **fail-open-rate** alerts on silent benefit loss.
- **Semantic-hit correctness** bounded by the verifier + minimal-pair guard; measured by false-hit rate on an adversarial set (§11).
- **Policies** run in **shadow** until an A/B win; per-policy **kill-switch**; prune is recommend-only in v1.
- **Determinism:** offline stages seedable; trajectory-diff uses a defined normalization + tolerance, not byte-equality.

### 9.4 Security & Privacy
Local-first; only the proxied provider call leaves the host. PII redaction hook on ingest; configurable payload retention; store fingerprints/hashes by default.

---

## 11. Evaluation Methodology *(the rigor that justifies the effort)*

### 11.1 Three-tier corpus (never pooled)
- **Tier A — Mechanism (M0-injected):** proves the machinery recovers a *planted* signal. Reported only as "planted-signal recovery," **never** as headline impact. Injection labels held out from the pipeline.
- **Tier B — External real traces (ALL headline numbers):** named public agent/chat-trace datasets (+ optionally sanitized, clean-room-separated real traces). Duplication/failure structure is **discovered, not authored**; the naturally-occurring duplication rate is measured and reported alongside savings.
- **Tier C — Adversarial:** near-duplicate-but-different-answer pairs (false-hit stress), prune traps, hard-routing cases. Report where AEGIS *loses*.

### 11.2 Baselines (honest, SOTA)
AEGIS-cache **vs GPTCache**; AEGIS-router **vs RouteLLM/FrugalGPT**; AEGIS **vs AEGIS−M3** (the ablation that tests RQ1); interpretable-mining **vs Node2Vec+clustering**. Never "AEGIS vs raw provider" alone.

### 11.3 Train/test hygiene
Thresholds, router logic, judge distillation, and cluster-K are chosen on a **dev split**; all reported numbers come from a **held-out test split** the tuning never touched.

### 11.4 Statistical protocol (applied to every headline KPI)
Multiple seeds (≥10, varying workload/training/clustering seeds); mean ± **95% bootstrap CI**; **paired** before→after tests (paired bootstrap / Wilcoxon on per-request deltas); report **effect size** with CI, not just p; **multiple-comparison correction** (Holm–Bonferroni / BH) across the ~8 KPIs × ablations; **pre-registration** of splits/metrics/thresholds/primary-vs-secondary/minimum-meaningful-effect before the final run (commit the hash).

### 11.5 Judge evaluation
Three-way, always together: student-vs-gold (the number that matters), teacher-vs-gold (exposes oracle bias), student-vs-teacher (diagnostic). Bias probes (length/position/self-preference). Calibration (ECE/Brier).

### 11.6 Cluster validity (for RQ1's learned arm)
Silhouette/gap for K; ARI stability across seeds; ARI/NMI vs held-out M0 labels; human naming; and the decisive test — do cluster-derived policies produce a **measured, significant** improvement over policies without them?

### 11.7 Prune safety
Deterministic replay **cannot** validate prunes (pruning changes the trajectory → no recorded output for the new context — stated as a limitation). Validate via **live A/B with a task-success oracle**; report task-success delta with CI and breakage rate.

### 11.8 Honest latency
No "excluding embedding." Report end-to-end added latency on **hit and miss** paths, p50/p95 with CIs (the offline mock reports a **modelled** fixed per-hit overhead; the live gateway measures the real value), as a **function of prompt length** and **hit-rate**, and publish the **break-even hit-rate** below which AEGIS is a net latency regression. Report the small-model leg's own latency. State hardware.

### 11.9 Threats to validity & reproducibility
Documented: synthetic-workload bias, judge circularity, train-on-test threshold tuning, mock-only external validity, dataset contamination. Reproducibility appendix: named datasets + licenses, seed list, hardware spec, pre-registration hash, Docker Compose to reproduce.

---

## 12. KPIs (classified honestly)
- **Headline (Tier B, with CIs):** cost saved / 1k requests; net latency p50/p95 vs hit-rate + break-even; cache hit-rate at natural duplication; **false-hit rate**; **mis-route rate + downstream quality delta**; token-prune % **with task-success delta (A/B)**; distilled-judge **student-vs-gold** agreement + calibration.
- **Diagnostic:** student-vs-teacher κ; cluster stability (ARI); silhouette.
- **Mechanism-check only (Tier A, labeled):** planted-duplication recovery; injected-failure detection precision/recall/F1.

---

## 13. Testing Strategy
- **Unit:** schema/versioning, exact+semantic cache keys, verifier, minimal-pair guard, router heuristics, graph builders, subpath miner, trajectory-diff, judge scorer.
- **Integration:** M0→M2→M1→M3→M2 policy round-trip (**shadow**); replay determinism under tolerance; fail-open under injected faults; kill-switch.
- **Property/invariant:** replayed trajectories satisfy safety invariants; semantic cache never serves a verifier-failing hit.
- **Benchmark-as-test:** CI runs a small fixed Tier-A corpus and asserts KPI regressions don't creep in.
- **CI:** GitHub Actions — lint, unit, integration, mini-benchmark per PR.

---

## 14. Tech Stack
- **Python 3.11+** everywhere: FastAPI (M2 proxy + M1 control), sentence-transformers (`all-MiniLM-L6-v2`), hnswlib, a cross-encoder/NLI verifier, NetworkX, scikit-learn, PyTorch (distilled judge), pandas/numpy, `scipy`/`statsmodels` (bootstrap CIs, tests).
- **Redis** — cache store. **SQLite** — trace store. **Cytoscape/d3** — graph rendering in M5.
- **Next.js/React** (or static report) — M5. **Docker Compose** — one-command stack. **GitHub Actions** — CI.
- **Explicit stretch (each gated by a measured justification):** Rust hot-path, learned router, Node2Vec-as-primary, active learning, Postgres, Neo4j.

---

## 15. 5–6 Month Roadmap (each phase = shippable + demoable; rigor is on the critical path)

| Month | Milestone | Demoable outcome |
|---|---|---|
| **1** | M1 SQLite store + versioned decision schema; M0 mock agent + seeded generator; **Tier-A/B/C corpus scaffolding + pre-registration draft** | Reproducible traces + decision log; corpus tiers defined |
| **2** | M2 Python proxy + **exact-match** cache + **semantic cache w/ verifier** + false-hit measurement; honest latency profiling | First real cost/latency numbers on Tier B + false-hit rate |
| **3** | M2 heuristic + judge-gated router; **baselines: GPTCache, RouteLLM**; cost-vs-latency separation + break-even | Ablation: cache/router/both vs SOTA, with CIs |
| **4** | M3 interpretable subpath mining → policies → M2 **shadow**; Node2Vec ablation + cluster-validity; RQ1 test (learned vs baseline) | Policy round-trip; RQ1 result (honest, either way) |
| **5** | M4 Plane A (free) + Plane B (bounded); **human gold set**; distilled judge vs gold + calibration; **A/B prune-safety** | $0 eval loop + defensible quality numbers |
| **6** | M5 dashboard (CIs, tiers, negative results); full multi-seed benchmark + significance + multiple-comparison; **write-up / mini-paper** | Before→after dashboard; final, statistically sound results |

Each month is independently demoable, so partial completion still yields a defensible project.

---

## 16. Differentiation from Adobe Work & Originality

- **Research question, not just method:** the Adobe/MHSC work is **LLM-driven, online** harness *optimization*. AEGIS answers **RQ1** — whether **offline graph structure alone**, with **no LLM**, can predict cache/route/prune decisions — a distinct, falsifiable question MHSC does not ask.
- **Method & artifact:** deterministic + local + graph-analytics + zero-LLM eval loop, vs LLM-driven + online.
- **Clean-room / originality statement:** the trace schema, benchmark harness, and eval methodology are re-derived from **public** sources (OpenTelemetry, open Langfuse, published papers), not lifted from Adobe internal work. No Adobe IP, code, prompts, or internal datasets are used. Any real traces used are independently sourced/sanitized.

---

## 17. Risks & Mitigations
- **Semantic-cache false hits** → exact-first, verifier-gated semantic, adversarial Tier-C set, false-hit KPI.
- **Latency regression on misses** → honest reporting + break-even hit-rate; semantic cache opt-in.
- **RQ1 negative result** (graph mining ≠ better than baseline) → still a valid, publishable finding; interpretable baseline ships either way.
- **Judge bias/circularity** → human gold set + three-way eval + calibration.
- **Benchmark rigging** → Tier separation; headline only on real traces; pre-registration.
- **Scope** → boring stack + phased, independently-demoable roadmap; all fancy items are gated stretch goals.

---

## 18. Explicitly-Scoped Stretch Goals (only if justified by a measured result)
1. **Rust hot-path** — only if Python-proxy throughput/p99 under concurrency is shown to be the bottleneck (resolve embedding-in-Rust vs IPC first).
2. **Learned + calibrated router** — only after the heuristic router's mis-route ceiling is measured; report labeling budget + label noise.
3. **Node2Vec as primary M3 method** — only if it beats interpretable mining on RQ1.
4. **Active learning for the judge** — evaluated by gold-set performance-per-label, not teacher agreement.
5. **Postgres / Neo4j** — only if a real scale/visualization need is demonstrated (not expected in a solo BTP).

---

## 19. Resolved Open Questions
1. **Small-model leg:** measure both a small hosted "mini" and a small local model; report the latency/cost trade-off (local CPU may be *slower*) — data decides, not assumption.
2. **Storage:** SQLite only. Postgres is a stretch goal.
3. **Graph store:** none — NetworkX in-process, rendered in M5. Neo4j is a stretch goal.
