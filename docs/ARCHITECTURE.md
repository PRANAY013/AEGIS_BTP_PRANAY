# AEGIS — Architecture

AEGIS (Agent Efficiency, Graph-Intelligence & Scoring) is a **local-first, zero-runtime-LLM** platform that makes any LLM agent cheaper and more reliable. Every AEGIS code path is local CPU (hashing embeddings, numpy ANN, graph algorithms, a numpy logistic-regression judge); the only LLM in the system is the agent being optimized — never AEGIS's own machinery. It runs fully offline out of the box via a deterministic `MockProvider` (no API key, no network, no GPU). The system follows a single loop — **observe** (trace every agent request into a SQLite store) → **analyze** (mine trajectory graphs into policies offline, no LLM call) → **optimize** (serve exact/semantic cache hits and down-route easy requests through an always-on gateway, policies in shadow by default, fail-open) → **evaluate** (a free deterministic-replay plane plus a bounded paid-once quality plane with a distilled judge) → **report** (a self-contained HTML dashboard, every rate carrying a bootstrap CI and an honest tier label).

## Module map & data flow

```mermaid
flowchart TB
    subgraph M0["M0 · Workload + Mock Agent"]
        WL["workload.py<br/>workloads · MockAgent · corpus loader"]
        TA["tool_agent.py<br/>ToolLoopAgent + local tools"]
    end
    subgraph M2["M2 · AgentGate (runtime, hot path)"]
        GW["gateway.py · Gateway.chat"]
        CA["cache.py<br/>ExactCache · SemanticCache · keys · verifier"]
        RT["policy.py · routers + PolicyEngine + tiers"]
        EM["embeddings.py<br/>embedders + ANN index"]
    end
    PROV["providers.py<br/>Mock / Local / OpenAICompatible"]
    subgraph M1["M1 · Trace Store"]
        ST["store.py · TraceStore (SQLite)"]
        SC["schema.py · Span/Edge/Trace/Decision"]
    end
    subgraph M3["M3 · Miner + ATP + GER (offline)"]
        MI["miner.py<br/>mine_policies · compare_methods"]
        PR["predictor.py<br/>ATP + offline fit/dataset"]
        EX["experience.py<br/>GER lesson store"]
    end
    subgraph M4["M4 · Eval Suite"]
        EV["eval.py<br/>planes A + B"]
        JU["judge.py<br/>DistilledJudge · gold · judge_eval"]
        KP["metrics.py<br/>stats · compute_kpis · render_report"]
    end

    WL -->|chat| GW
    TA -->|chat| GW
    GW --> CA
    GW --> RT
    GW --> EM
    GW --> EX
    GW -->|miss / fail-open| PROV
    GW -->|Span + Decision| ST
    ST --- SC
    ST -->|traces| MI
    MI -->|policies.json| RT
    ST -->|traces| PR
    ST -->|traces| EX
    ST -->|recorded traces| EV
    EV --> KP
    JU --> EV
    KP -->|kpis.json + report.html| OUT["artifacts"]
```

Solid arrows are the request hot path (agent → gateway → provider); traces flow store → miner/predictor/experience → policies/ATP/GER → gateway; eval reads the store and feeds KPIs → HTML report. `cli.py` orchestrates the synthetic bench and `real_bench.py` runs the same pipeline on an external JSONL corpus.

## Module reference (18 modules + `__init__.py`)

| Module | File | Responsibility | Key public symbols |
|---|---|---|---|
| **M0** Workload + Mock Agent | `aegis/workload.py` | Deterministic ReAct-style agent + seeded planted-signal workloads and external JSONL corpus loader | `MockAgent.run`, `run_workload`, `generate_workload`, `generate_tier_b`, `adversarial_pairs`, `Scenario`, `llm_prompts`, `prompt_groups`, `llm_items`, `load_trace_corpus`, `corpus_stats`, `TIER_REAL` |
| **M0** Tool Agent | `aegis/tool_agent.py` | Minimal tool-calling loop over `Gateway.chat` + deterministic dependency-free tool registry | `ToolLoopAgent`, `ToolAgentResult`, `ToolSpec`, `calculator`, `default_tools`, `execute_tool`, `tool_schemas` |
| **M0** Providers | `aegis/providers.py` | Offline deterministic provider + optional local/OpenAI-compatible providers; canonical request text helpers | `MockProvider`, `LocalLLMProvider`, `OpenAICompatibleProvider`, `get_provider`, `ChatRequest`, `ChatResponse`, `content_to_text`, `prompt_text` |
| **M1** Trace Store | `aegis/store.py`, `aegis/schema.py` | Single-file SQLite store of spans/edges/decisions; canonical schema-versioned data model shared by every module | `TraceStore`, `Span`, `Edge`, `Trace`, `Decision`, flags/actions/route constants |
| **M1** Config | `aegis/config.py` | Validated configuration (`aegis.toml` + env overrides), named model presets, and B0–B5 ablation arm presets | `AegisConfig`, `AegisConfig.load`, `MODEL_PRESETS`, `apply_model_preset`, `resolve_model_preset`, `ARM_PRESETS`, `apply_arm_preset` |
| **M2** AgentGate (gateway) | `aegis/gateway.py` | Always-on runtime: fail-open orchestration, exact/semantic cache policy, routing, ATP/GER hooks, ablation context modes (`none`/`placebo`/`flat_rag`/`ger`) with B5 calibrated risk gate, trust tiers, OpenAI-compatible HTTP app, honest latency/savings | `Gateway.chat` → `ChatResult`, `build_app` |
| **M2** Cache + keys | `aegis/cache.py` | Request normalization/canonical keys (`exact_key`, `request_fingerprint`, `semantic_text`), exact cache, verifier-gated semantic cache, minimal-pair `HeuristicVerifier` | `ExactCache`, `SemanticCache`, `HeuristicVerifier`, `exact_key`, `request_fingerprint`, `semantic_text`, `toolset_fingerprint` |
| **M2** Policy + routing + tiers | `aegis/policy.py` | Mined-policy contract/engine, request routers (heuristic, judge-gated, conformal ATP, large-only baseline), deterministic Wilson-LCB agent trust tiers, summary helper | `Policy`, `PolicyEngine`, `load_policies`, `summarize_policies`, `HeuristicRouter`, `JudgeGatedRouter`, `ConformalATPRouter`, `LargeOnlyRouter`, `get_router`, `AgentTier`, `evaluate_agent_tier`, `agent_tier_for_store` |
| **M2** Embeddings + ANN | `aegis/embeddings.py` | Pluggable local embedders (hashing default, optional sentence-transformers) + exact brute-force / optional HNSW ANN indexes | `get_embedder`, `HashingEmbedder`, `l2_normalize`, `ANNIndex`, `BruteForceIndex`, `HNSWIndex`, `get_index` |
| **M3** TraceGraph Miner | `aegis/miner.py` | Offline: turn observed trajectory structure into runtime policies with **no LLM call**; interpretable arm + learned (Node2Vec/cluster) ablation for RQ1 | `mine_policies`, `run`, `compare_methods`, `build_graph`, `failure_report`, `node2vec_ablation` |
| **M3** ATP | `aegis/predictor.py` | Online prefix-graph ATP (WL/dyn/embedding features, temperature + split-conformal, fail-closed, leakage-audited) + offline dataset/fit pipeline | `TrajectoryPredictor`, `TrajectoryPrediction`, `PrefixFeaturizer`, `leakage_audit`, `build_atp_dataset`, `fit_and_evaluate_atp` |
| **M3** GER + ablation context | `aegis/experience.py` | Partitioned cross-trace GER with fail-closed ≤96-token lesson compiler, deterministic placebo template, redacted raw-excerpt `FlatRAGStore`, and trace ingestion / store builders | `ExperienceStore`, `LessonCompiler`, `placebo_lesson_text`, `FlatRAGStore`, `compile_flat_excerpt`, `build_experience_from_store`, `build_flat_rag_from_store` |
| **M4** Eval planes | `aegis/eval.py` | Plane A (free deterministic replay: cost/latency/safety/regression) + Plane B (bounded paid-once: quality, false-hit, pluggable `TaskOracle`) | `replay_decision_layer`, `safety_invariants`, `harness_regression`, `quality_eval`, `false_hit_eval`, `TaskOracle`, `MockOracle`, `ExactMatchOracle` |
| **M4** Judge | `aegis/judge.py` | Distilled local logistic judge + temperature scaling + calibration, conformal helpers, three-way agreement, gold label helpers, offline `judge_eval` distillation pipeline | `DistilledJudge`, `three_way_eval`, `conformal_eval`, `load_gold`, `gold_label`, `judge_eval` |
| **M4/M5** Metrics + stats + report | `aegis/metrics.py` | Single statistics home (Wilson/bootstrap/paired/bootstrap clusters, Cohen's kappa, Holm-Bonferroni, grouped splits, Jaccard, sigmoid/conformal/ECE/NLL/t-CRIT), tiered KPI assembly, self-contained HTML dashboard | `compute_kpis`, `render_report`, `wilson_interval`, `bootstrap_ci`, `paired_bootstrap`, `cluster_bootstrap_ci`, `cohen_kappa`, `holm_bonferroni`, `grouped_split_two/three/map`, `jaccard_similarity`, `sigmoid`, `conformal_quantile`, `conformal_prediction_set`, `expected_calibration_error`, `binary_nll`, `t_crit_95` |
| **CLI + real-trace runner** | `aegis/cli.py`, `aegis/real_bench.py` | `cli` wires M0→M5 end-to-end (`bench`, `sweep`, `mock`, `mine`, `atp-fit`, `ger-build`, `report`, `gateway`, `test`); `real_bench` runs the same pipeline on an external JSONL corpus with a pluggable provider/oracle and the Step-6 `run_arm_bench` B0–B5 arm grid (`--arms`) | `build_parser`, `cmd_bench`, `run_corpus_bench`, `run_arm_bench`, `main` |

## Canonical data model (`aegis/schema.py`)

`SCHEMA_VERSION = 2` (additive WAL migration), recorded per `Trace` so older traces are detectable on replay.

| Type | Fields |
|---|---|
| **Span** (one agent step: LLM/tool/plan) | `span_id`, `trace_id`, `kind` (`llm`/`tool`/`plan`), `parent_id`, `model`, `tool_name`, `request_fingerprint`, `exact_key`, `embedding: list[float]`, `request_params: dict`, `input`, `output`, `tokens_in`, `tokens_out`, `cost`, `latency_ms`, `ts`, `flags: list[str]`. Method `node_label()` → typed identity (`tool:search`, `llm:mock-large`, `plan:step`) used as the miner's graph-node key. |
| **Edge** (trajectory transition) | `trace_id`, `from_span`, `to_span`, `transition_type` (default `"next"`). |
| **Trace** (a full run) | `trace_id`, `session_id`, `agent_id`, `schema_version`, `started_at`, `ended_at`, `outcome` (`ok`/`fail`), `total_cost`, `total_latency_ms`, `task`, `meta: dict` — `meta` holds **held-out** ground-truth labels (never read by M3/M4; used only to score the pipeline). |
| **Decision** (AEGIS's per-LLM-request metadata) | `span_id`, `trace_id`, `cache_result` (`exact_hit`/`semantic_hit`/`miss`), `similarity`, `verifier_pass: Optional[bool]`, `route_chosen` (`small`/`large`), `policy_applied`, `shadow` (default `True`), `fail_open` (default `False`), plus ATP/GER/tier/latency fields. |

Reliability flags (`FLAG_LOOP`, `FLAG_HALLUCINATED_TOOL`, `FLAG_SCHEMA_VIOLATION`, `FLAG_NO_TERMINATE`, `FLAG_LOW_QUALITY`) and policy actions (`cache-eligible`, `downroute`, `prune-recommend`, `risk-flag`) are string constants defined here.

### Cache keys (`aegis/cache.py`)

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
| **SQLite + optional NetworkX** | Zero-config single-file store; NetworkX/node2vec used only in the *optional* learned mining arm, which falls back to a numpy structural embedding when absent. | DESIGN §7 M1/M3 |
| **numpy-only core** | ANN (brute-force cosine), k-means/silhouette/ARI, the distilled judge, and all statistics are numpy — no scipy/sklearn — keeping the core dependency-light and offline. | DESIGN §11.4, §14 |
| **Honest latency & savings** | A hit bills 0 tokens/cost and reports *measured* embedding+lookup overhead as latency; `cost_saved` sums the original cost of each hit's stored entry (money actually avoided). Misses pay overhead *on top of* generation, so a `break_even_hit_rate` is reported. | DESIGN §11.8 |
| **Held-out labels & tiered KPIs** | Ground truth lives in `Trace.meta`, read only by the scorer. Headline KPIs come from Tier-B (emergent Zipf duplication); Tier-A (planted) is a mechanism check, never a headline. | DESIGN §11.1, §12 |

### Ablation context modes (Step 6)

`Gateway` selects context injection via `config.context_mode` (`none`/`placebo`/`flat_rag`/`ger`) and `config.context_enforce` (legacy `ger_enforce` is ORed in). Defaults preserve pre-Step-6 behavior (`context_mode="ger"`, `context_enforce=False`, `ger_risk_gate=False`). `ARM_PRESETS` in `aegis/config.py` maps B0–B5: B0 off/large-only/no policy; B1 semantic/heuristic/no context/policy enforced; B2 semantic/ATP/placebo; B3 semantic/ATP/flat RAG; B4 semantic/ATP/GER; B5 B4 plus `ger_risk_gate=True`, which enriches only when the calibrated ATP failure conformal set contains `1` and abstains fail-closed when the predictor is absent or uncalibrated. Placebo blocks are fixed deterministic 96-token templates (no retrieval); flat-RAG blocks are redacted raw trajectory excerpts ranked by cosine top-k with temporal/namespace/toolset/schema/source-task isolation. On a miss, context is queried once and reused; in enforced mode it is queried pre-lookup so the cache key is the enriched key (shadow mode keeps pre-enrichment keys).

## Extensibility points

| Add a… | How | Wired via |
|---|---|---|
| **Provider** | Implement the `LLMProvider` protocol (`complete(ChatRequest) -> ChatResponse`) or subclass `OpenAICompatibleProvider` in `aegis/providers.py`; add a branch to `get_provider(config)` keyed on `config.provider`. | `get_provider` |
| **Embedder** | Implement the `Embedder` protocol (`dim`, `embed`, `embed_batch`) in `aegis/embeddings.py`; extend `get_embedder(config)` on `config.embedder`. | `get_embedder` |
| **ANN backend** | Implement the `ANNIndex` protocol (`add`, `query`, `__len__`) in `aegis/embeddings.py`; extend `get_index(config, dim)` on `config.ann`. | `get_index` |
| **Router** | Implement `route(request) -> (route, confidence)` in `aegis/policy.py` (or wrap a base like `JudgeGatedRouter`); extend `get_router(config)` on `config.router`. | `get_router` |
| **Policy action** | Add an `ACTION_*` constant in `aegis/schema.py`, emit matching `Policy` objects from `aegis/miner.py::mine_policies`, and handle the aggregated flag in `PolicyEngine.decide` + the gateway's enforce branch (`_chat_impl`). | `mine_policies` → `PolicyEngine` → `Gateway` |
