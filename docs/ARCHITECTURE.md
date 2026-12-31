# AEGIS — Architecture

AEGIS (Agent Efficiency, Graph-Intelligence & Scoring) is a **local-first, zero-runtime-LLM** platform that makes any LLM agent cheaper and more reliable. Every AEGIS code path is local CPU (hashing embeddings, numpy ANN, graph algorithms, a numpy logistic-regression judge); the only LLM in the system is the agent being optimized — never AEGIS's own machinery. It runs fully offline out of the box via a deterministic `MockProvider` (no API key, no network, no GPU). The system follows a single loop — **observe** (trace every agent request into a SQLite store) → **analyze** (mine trajectory graphs into policies offline, no LLM call) → **optimize** (serve exact/semantic cache hits and down-route easy requests through an always-on gateway, policies in shadow by default, fail-open) → **evaluate** (a free deterministic-replay plane plus a bounded paid-once quality plane with a distilled judge) → **report** (a self-contained HTML dashboard, every rate carrying a bootstrap CI and an honest tier label).

## Module map & data flow

```mermaid
flowchart TB
    subgraph M0["M0 · Mock Agent + Workload"]
        WL["workload.py<br/>generate_workload / generate_tier_b"]
        AG["mock_agent.py<br/>MockAgent.run"]
    end
    subgraph M2["M2 · AgentGate (runtime, hot path)"]
        GW["gateway.py · Gateway.chat"]
        CA["cache.py<br/>ExactCache · SemanticCache · HeuristicVerifier"]
        RT["router.py · HeuristicRouter"]
        PO["policy.py · PolicyEngine (shadow)"]
    end
    PROV["providers.py<br/>Mock / Local / OpenAICompatible"]
    subgraph M1["M1 · Trace Store"]
        ST["store.py · TraceStore (SQLite)"]
        SC["schema.py · Span/Edge/Trace/Decision"]
    end
    subgraph M3["M3 · TraceGraph Miner (offline)"]
        MI["miner.py<br/>mine_policies · compare_methods"]
    end
    subgraph M4["M4 · Eval Suite"]
        PA["eval_plane_a.py<br/>replay · safety · regression (free)"]
        PB["eval_plane_b.py + judge.py<br/>quality · false-hit · DistilledJudge (paid-once)"]
        KP["metrics.py · compute_kpis"]
    end
    M5["M5 · Dashboard<br/>dashboard/report.py"]

    WL --> AG
    AG -->|chat| GW
    GW --> CA
    GW --> RT
    GW --> PO
    GW -->|miss / fail-open| PROV
    GW -->|Span + Decision| ST
    ST --- SC
    ST -->|traces| MI
    MI -->|policies.json| PO
    ST -->|recorded traces| PA
    PB --> KP
    PA --> KP
    KP -->|kpis.json| M5
```

Solid arrows are the request hot path (agent → gateway → provider); traces flow store → miner → policies → gateway; eval reads the store and feeds KPIs → dashboard.

## Module reference

| Module | Files | Responsibility | Key public symbols |
|---|---|---|---|
| **M0** Mock Agent & Workload | `aegis/mock_agent.py`, `aegis/workload.py`, `aegis/providers.py` | Deterministic ReAct-style agent + seeded planted-signal workloads; offline provider so the whole system runs free & reproducibly | `MockAgent.run`, `run_workload`, `generate_workload`, `generate_tier_b`, `adversarial_pairs`, `MockProvider`, `get_provider`, `LocalLLMProvider`, `OpenAICompatibleProvider` |
| **M1** Trace Store | `aegis/store.py`, `aegis/schema.py` | Single-file SQLite store of spans/edges/decisions; canonical, schema-versioned data model shared by every module | `TraceStore` (`add_span`, `add_edge`, `add_decision`, `spans_for`, `edges_for`, `iter_llm_spans`, `all_trace_ids`, `counts`), `Span`, `Edge`, `Trace`, `Decision` |
| **M2** AgentGate (gateway) | `aegis/gateway.py`, `aegis/cache.py`, `aegis/router.py`, `aegis/policy.py`, `aegis/normalize.py`, `aegis/embeddings.py` (ANN index included) | Always-on runtime: exact-first then verifier-gated semantic cache, cascade router (incl. `LargeOnlyRouter` baseline), shadow policy engine + deterministic agent trust tiers; fail-open; honest latency/savings | `Gateway.chat` → `ChatResult`, `build_app`, `ExactCache`, `SemanticCache`, `HeuristicVerifier`, `HeuristicRouter`/`JudgeGatedRouter`/`LargeOnlyRouter`/`get_router`, `PolicyEngine`, `summarize_policies`, `AgentTier`, `agent_tier_for_store`, `get_embedder`, `get_index` |
| **M3** TraceGraph Miner | `aegis/miner.py` | Offline: turn observed trajectory structure into runtime policies with **no LLM call**; interpretable arm + learned (Node2Vec/cluster) ablation for RQ1 | `mine_policies`, `run`, `compare_methods`, `build_graph`, `failure_report`, `node2vec_ablation` |
| **M3** ATP + GER + trust tiers | `aegis/predictor.py` (ATP + offline fit/dataset), `aegis/experience.py` (GER + `build_experience_from_store`), `aegis/policy.py` (trust tiers) | Online prefix-graph ATP (WL/dyn/embedding features, temperature + split-conformal, fail-closed, leakage-audited); partitioned cross-trace GER with fail-closed ≤96-token lesson compiler (shadow-only unless `ger_enforce`); deterministic Wilson-LCB agent promotion/quarantine (probation = large-only, semantic cache disabled, small-origin exact hits quarantined, no GER; trusted = full privileges) | `TrajectoryPredictor`, `leakage_audit`, `ExperienceStore`, `LessonCompiler`, `agent_tier_for_store`, `fit_and_evaluate_atp`, `build_experience_from_store` |
| **Shared primitives** | `aegis/stats.py`, `aegis/embeddings.py`, `aegis/providers.py`, `aegis/normalize.py` | Single home for cross-cutting utilities (no per-module re-implementation): Wilson/bootstrap/linear-model stats + group-disjoint splits + Jaccard + sigmoid/conformal/ECE/NLL/t-CRIT in `stats`; `l2_normalize` + ANN indexes in `embeddings`; `content_to_text`/`prompt_text` in `providers`; canonical cache keys/fingerprints in `normalize` | `wilson_interval`, `grouped_split_two/three/map`, `jaccard_similarity`, `sigmoid`, `conformal_quantile`, `conformal_prediction_set`, `expected_calibration_error`, `binary_nll`, `t_crit_95`, `l2_normalize`, `content_to_text`, `prompt_text`, `exact_key`, `request_fingerprint`, `semantic_text` |
| **M4** Eval Suite | `aegis/eval_plane_a.py`, `aegis/eval_plane_b.py`, `aegis/judge.py` (judge + gold helpers + `judge_eval`), `aegis/stats.py`, `aegis/metrics.py` | Plane A (free replay: cost/latency/safety/regression) + Plane B (paid-once: quality, false-hit, distilled judge vs gold); tiered KPI assembly with bootstrap CIs | `replay_decision_layer`, `safety_invariants`, `harness_regression`, `quality_eval`, `false_hit_eval`, `DistilledJudge`, `judge_eval`, `load_gold`, `gold_label`, `three_way_eval`, `compute_kpis`, `bootstrap_ci`/`paired_bootstrap`/`cohen_kappa`/`holm_bonferroni` |
| **M5** Dashboard | `dashboard/report.py` | Self-contained, dependency-free HTML report; CIs on every rate, corpus tier labelled, limitations shown not hidden | `render_report(bundle, out_path)` |

Orchestration lives in `aegis/cli.py` (`build_parser`, `cmd_bench`, …), which wires M0→M5 end-to-end. Four small modules are kept only as backwards-compatible re-export shims after consolidation: `aegis/gold.py` (gold helpers live in `judge.py`), `aegis/reputation.py` (trust tiers live in `policy.py`), `aegis/ann.py` (ANN indexes live in `embeddings.py`), and `aegis/m3_fit.py` (ATP fit lives in `predictor.py`, GER build in `experience.py`).

## Canonical data model (`aegis/schema.py`)

`SCHEMA_VERSION = 1`, recorded per `Trace` so older traces are detectable on replay.

| Type | Fields |
|---|---|
| **Span** (one agent step: LLM/tool/plan) | `span_id`, `trace_id`, `kind` (`llm`/`tool`/`plan`), `parent_id`, `model`, `tool_name`, `request_fingerprint`, `exact_key`, `embedding: list[float]`, `request_params: dict`, `input`, `output`, `tokens_in`, `tokens_out`, `cost`, `latency_ms`, `ts`, `flags: list[str]`. Method `node_label()` → typed identity (`tool:search`, `llm:mock-large`, `plan:step`) used as the miner's graph-node key. |
| **Edge** (trajectory transition) | `trace_id`, `from_span`, `to_span`, `transition_type` (default `"next"`). |
| **Trace** (a full run) | `trace_id`, `session_id`, `agent_id`, `schema_version`, `started_at`, `ended_at`, `outcome` (`ok`/`fail`), `total_cost`, `total_latency_ms`, `task`, `meta: dict` — `meta` holds **held-out** ground-truth labels (never read by M3/M4; used only to score the pipeline). |
| **Decision** (AEGIS's per-LLM-request metadata) | `span_id`, `trace_id`, `cache_result` (`exact_hit`/`semantic_hit`/`miss`), `similarity`, `verifier_pass: Optional[bool]`, `route_chosen` (`small`/`large`), `policy_applied`, `shadow` (default `True`), `fail_open` (default `False`). |

Reliability flags (`FLAG_LOOP`, `FLAG_HALLUCINATED_TOOL`, `FLAG_SCHEMA_VIOLATION`, `FLAG_NO_TERMINATE`, `FLAG_LOW_QUALITY`) and policy actions (`cache-eligible`, `downroute`, `prune-recommend`, `risk-flag`) are string constants defined here.

### Cache keys (`aegis/normalize.py`)

The cache key is the **full normalized request** (system prompt + all messages + tool defs + decoding params `temperature`/`top_p`/`max_tokens`/`stop`/`response_format`/`seed`), never just the last user message.

| Key | Includes | Purpose |
|---|---|---|
| `exact_key(request)` | full request **incl.** model + seed | Safe exact-match cache — a byte-identical request always serves the same answer. |
| `request_fingerprint(request)` | full request **excluding** model + seed | Cross-model / semantic grouping of logically-equivalent requests (miner cache-eligibility keys on this). |
| `semantic_text(request)` | `"{role}: {content}"` joined over messages | The text handed to the embedder for ANN lookup. |

All three hash a `sort_keys` canonical JSON view with SHA-256 (fingerprint/exact) — deterministic and formatting-stable.

## Key design decisions

| Decision | Why | Ref |
|---|---|---|
| **Safe-by-default caching + verifier** | Exact hits are always correct. A semantic hit must clear the similarity threshold **and** pass `HeuristicVerifier`'s minimal-pair guard (numbers, negation, content-token set must match) before serving — bounds false hits (finding C1). | DESIGN §5, §7 M2 |
| **Fail-open** | `Gateway.chat` wraps everything in try/except; any internal error falls through to a direct provider call. AEGIS can only make a request cheaper, never make it fail. | DESIGN §9.3 |
| **Shadow policies** | Mined policies are always *recorded* (`Decision.policy_applied`) but only change behavior when `policy_enforce=True`; each `Policy` also has an `enabled` kill-switch. | DESIGN §7 M3, §9.3 |
| **Deterministic replay** | `MockProvider` is pure-deterministic; the store orders spans by insertion (`rowid`), and harness regression uses a *normalized* trajectory Levenshtein diff (not byte equality) so provider non-reproducibility is tolerated while structural drift is caught. | DESIGN §9.3, §11.8 |
| **Hashing embedder default** | Char-3-gram hashing into a fixed-dim L2-normalized vector: no model download, no network, reproducible, zero runtime cost. `st` (sentence-transformers) is opt-in for real paraphrase value. | DESIGN §7 M2, §14 |
| **SQLite + NetworkX** | Zero-config single-file store; NetworkX/node2vec used only in the *optional* learned mining arm, which falls back to a numpy structural embedding when absent. | DESIGN §7 M1/M3 |
| **numpy-only core** | ANN (brute-force cosine), k-means/silhouette/ARI, the distilled judge, and all statistics are numpy — no scipy/sklearn — keeping the core dependency-light and offline. | DESIGN §11.4, §14 |
| **Honest latency & savings** | A hit bills 0 tokens/cost and reports *measured* embedding+lookup overhead as latency; `cost_saved` sums the original cost of each hit's stored entry (money actually avoided). Misses pay overhead *on top of* generation, so a `break_even_hit_rate` is reported. | DESIGN §11.8 |
| **Held-out labels & tiered KPIs** | Ground truth lives in `Trace.meta`, read only by the scorer. Headline KPIs come from Tier-B (emergent Zipf duplication); Tier-A (planted) is a mechanism check, never a headline. | DESIGN §11.1, §12 |

## Extensibility points

| Add a… | How | Wired via |
|---|---|---|
| **Provider** | Implement the `LLMProvider` protocol (`complete(ChatRequest) -> ChatResponse`) or subclass `OpenAICompatibleProvider` in `aegis/providers.py`; add a branch to `get_provider(config)` keyed on `config.provider`. | `get_provider` |
| **Embedder** | Implement the `Embedder` protocol (`dim`, `embed`, `embed_batch`) in `aegis/embeddings.py`; extend `get_embedder(config)` on `config.embedder`. | `get_embedder` |
| **ANN backend** | Implement the `ANNIndex` protocol (`add`, `query`, `__len__`) in `aegis/embeddings.py`; extend `get_index(config, dim)` on `config.ann`. (`aegis/ann.py` is a re-export shim.) | `get_index` |
| **Router** | Implement `route(request) -> (route, confidence)` in `aegis/router.py` (or wrap a base like `JudgeGatedRouter`); extend `get_router(config)` on `config.router`. | `get_router` |
| **Policy action** | Add an `ACTION_*` constant in `aegis/schema.py`, emit matching `Policy` objects from `aegis/miner.py::mine_policies`, and handle the aggregated flag in `PolicyEngine.decide` + the gateway's enforce branch (`_chat_impl`). | `mine_policies` → `PolicyEngine` → `Gateway` |
