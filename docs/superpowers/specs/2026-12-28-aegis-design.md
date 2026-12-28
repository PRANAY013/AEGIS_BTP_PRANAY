# AEGIS v2 — Artificial Cognitive Architecture: Local-First Agent Trajectory Prediction, Graph Experience Retrieval, and Scoring Methodologies

**Comprehensive Design Specification (Reconciled by Multi-Agent Design Council)**

- **Author:** Pranay Pandey (2K23/CS/308, DTU)
- **Type:** B.Tech Capstone Project (BTP) & Research Paper Specification
- **Status:** Design / Spec v2 — post-v1 implementation audit & 4-member council review (pre-v2 implementation)
- **Date:** 2026-12-28
- **Supersedes / Evolves:** [2026-07-31-aegis-design.md](2026-07-31-aegis-design.md), [DESIGN.md](../../../DESIGN.md), [AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md](../../AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md), and [AEGIS_EVOLUTION_PLAN.md](../../AEGIS_EVOLUTION_PLAN.md)
- **Governing Principle:** *Simpler stack, deeper rigor. Every architectural term maps to a concrete mathematical operator, a falsifiable hypothesis, and a measured systems budget (`<= 15 ms` local control-plane overhead, zero hot-path autoregressive LLM calls).*

---

## 1. Context, Motivation & Grounded Industry Positioning

### 1.1 Progression Along the AI Systems Stack
The agentic AI engineering stack has evolved across nine layers:

$$\text{LLM} \rightarrow \text{Prompt} \rightarrow \text{Context} \rightarrow \text{RAG} \rightarrow \text{MCP} \rightarrow \text{Agents} \rightarrow \text{Harness} \rightarrow \text{Automated Harness} \rightarrow \textbf{Graph \& Cognition}$$

- **Stateless Tool-Use ($\text{LLM} \rightarrow \dots \rightarrow \text{Agents}$):** Modern agents can plan and invoke MCP/API tools, yet every execution episode begins with **procedural amnesia**—repeating identical schema violations, dead-end tool loops, and unnecessary frontier model calls.
- **Scaffolding & Online LLM Reflection ($\text{Harness} \rightarrow \text{Automated Harness}$):** Current automated harnesses adapt prompts or retry policies via *online LLM self-critique* (e.g., Reflexion, LLM-as-judge), multiplying runtime latency, token cost, and non-determinism.
- **The Missing Layer ($\text{Graph \& Cognition}$):** AEGIS v2 introduces a **local-first, non-parametric cognitive control plane** sitting beside any agent execution plane. Rather than invoking more LLMs to supervise an LLM, AEGIS treats completed agent trajectories as a **typed execution graph** (`M1`), runs **System-1 prefix prediction** (`ATP`), queries **contrastive procedural memory** (`GER`), and enforces **metacognitive uncertainty gating** (`Conformal Scoring & Verification`)—all on local CPU/tiny encoders before the next model call fires.

### 1.2 Operational Definition of "Artificial Cognitive Architecture" (Anti-Buzzword Contract)
To prevent reviewer skepticism about overclaiming, every cognitive term in AEGIS v2 is strictly grounded in an implemented module and mathematical operator:

| Cognitive Function | AEGIS v2 Component | Concrete Mechanism (Zero Hot-Path Autoregressive LLMs) |
|---|---|---|
| **Perception & Episodic Graph** | `M1 · TraceStore` + `SessionStateResolver` | Typed partial trajectory prefix graph $G_{1:t} = (V_{1:t}, E_{1:t}, \ell, \phi)$ reconstructed from `TraceStore` or incoming `messages[]`. |
| **System-1 Predictive Intuition** | `Pillar 1 · ATP` (`aegis/predictor.py`) | Prefix forward model $\Psi_{\text{ATP}}(G_{1:t}, x_{t+1}) \mapsto (\hat{p}_{\text{fail}}, \hat{p}_{\text{red}}, \hat{p}_{\text{small}}, \hat{p}_{\text{coach}})$ in $\le 1\text{–}2\text{ ms}$ CPU. |
| **Procedural / Episodic Memory** | `Pillar 2 · GER` (`aegis/experience.py`) | Prefix-aligned subgraph/WL-subtree retrieval + contrastive branch divergence $(M \to a^+ \text{ vs. } a^-)$ compiled into a $\le 96$-token deterministic lesson. |
| **Metacognitive Control & Verification** | `Pillar 3 · Scoring` (`cache.py`, `router.py`, `judge.py`) | Two-stage cache verifier (Heuristic + quantized NLI) + temperature-scaled split conformal risk control (abstains/escalates on ambiguity). |

### 1.3 Strict Separation from Online LLM-Driven Harness Optimization (`DESIGN.md §16`)
- **Author's separate Adobe/MHSC work:** Online, LLM-driven automated harness/prompt optimization.
- **AEGIS v2 Red Lines:**
  1. **Zero LLM-driven prompt or harness synthesis**—neither online nor offline (`TPE §11 Phase 5` LLM prose distillation is **cut**).
  2. AEGIS never rewrites agent system prompts, tool definitions, or harness control flow; it only controls **caching, model routing, loop/risk gating, and bounded typed evidence hints**.
  3. All schemas, benchmarks, and evaluation protocols are clean-room derived from public specs and open benchmarks.

---

## 2. Reconciled Current State & Verified v1 Defects (Gate 0 Audit)

AEGIS v1 (`aegis/`, 22 modules, `numpy>=1.24` core) established strong baselines: fail-open `Gateway`, shadow-by-default `PolicyEngine`, Tier A/B/C isolation, and paired bootstrap + Holm–Bonferroni statistics (`aegis/stats.py`). However, direct code inspection by the council uncovered **10 verified defects and scientific gaps** that must be resolved before v2 experiments:

### 2.1 Verified Code & Evaluation Defects
1. **Cross-Model `exact_key` Cache Poisoning (`aegis/gateway.py:135–210`):** When `requested_model` is `None`, `_chat_impl` hashes `large_model` into `ekey`. If the router picks `ROUTE_SMALL`, `small_model`'s response is cached under `large_model`'s `ekey`, and all cache hits hardcode `route = ROUTE_LARGE`.
2. **Silent Loss of `tools` & Decoding Parameters (`aegis/providers.py:139–156`, `aegis/gateway.py:114, 276–343`):** `normalize.py` hashes `tools`, `temperature`, `top_p`, `max_tokens`, `stop`, `response_format`, and `seed`, yet `OpenAICompatibleProvider.complete()` drops `tools`, `stop`, `response_format`, and `seed` from the HTTP payload and crashes/returns empty when `message["content"]` is `None` on `tool_calls` turns. `build_app()` rejects `content: null` and content-part arrays with HTTP 400 and drops decoding params.
3. **Upstream Provider Outages Masked as HTTP 200 (`aegis/gateway.py:228–235`):** When the upstream LLM provider fails inside `_fail_open`, `Gateway` returns `ChatResponse(text="", finish_reason="error")`, causing `build_app` to emit HTTP 200 with an empty string instead of HTTP 502/503.
4. **Vacuous `0.0` Quality Loss on Real Models (`aegis/eval_plane_b.py:43–70`, `aegis/judge.py:31–38`, `aegis/real_bench.py:121`):** `quality_eval()` grades outputs via `quality_label_from_answer()`, which checks `"::DEGRADED" in answer`. Real LLMs never emit `"::DEGRADED"`, causing any real-model run to falsely report `downroute_quality_delta = 0.0`. Moreover, `quality_eval` scores unconditional small-vs-large gap rather than realized routed quality.
5. **Prompt-Group Leakage in `_judge_eval` & Judge Miscalibration (`aegis/cli.py:76–92`, `docs/RESULTS.md`):** Splitting `tier_b` responses individually across 20 fixed intents leaks identical prompts between `dev` and `test` (inflating `kappa_student_gold = 1.0`), while uncalibrated logistic GD yields `ECE = 0.1826`.
6. **Multi-Turn Context Stripping (`aegis/datasets.py:56–103`, `aegis/mock_agent.py:121–128`):** `real_bench` extracts user turns independently and sends isolated single-turn requests, stripping system, assistant, and tool history needed for ATP and GER.
7. **Incomplete Plane-A Replay (`aegis/eval_plane_a.py:29, 48–157`):** `replay_decision_layer` ignores model routing, uses hardcoded `HIT_OVERHEAD_MS = 5.0`, and does not replay ATP/GER latency overhead.
8. **Statistical & Cache Isolation Gaps (`aegis/cache.py`, `aegis/miner.py`, `aegis/stats.py`, `aegis/metrics.py`):**
   - `SemanticCache` ignores `namespace`/`agent_id`/`tools`/`response_format`; `HeuristicVerifier` fails on word-order swaps (`0.3333` adversarial false-hit rate).
   - `miner.py` aggregates across failed traces and prior cache hits without filtering `outcome == OK` or `previously_enriched == False`.
   - `stats.py` uses i.i.d. bootstrap instead of trace/episode-clustered bootstrap; `metrics.py` reconstructs Wilson CI counts from floats and applies Holm–Bonferroni to only 2 metrics.
9. **Silent Fallback Masking (`cache.py:118–127`, `router.py:85–87`, `gateway.py:397–423`, `scripts/real_run.sh:46–52`):** Redis failure falls back silently to RAM; `router="learned"` falls back silently to `HeuristicRouter`; `POST /admin/policies` allows unauthenticated writes when `AEGIS_ADMIN_TOKEN` is unset; `real_run.sh` falls back silently to mock without a `--strict` flag.
10. **Repo & Environment Drift:** `docs/thesis.tex:8` has a stray `f` (`\usepackage{enumitem}f`); `artifacts/kpis.json` on disk is an `n=20, seed=1` run (`34.74%` saved) while `docs/RESULTS.md` cites `n=300, seed=42` (`93.41%` saved, `hardware=unset`); `pytest` is missing in `/Users/pranay/.ml-env/bin/python3`; `aegis.toml` omits `local`/`ollama` settings.

### 2.2 Why v1 M3 Failed RQ1 & Why TPE Alone Is Not Enough
- **v1 M3 (`miner.py`):** Static post-hoc `node2vec_ablation` over completed traces yielded `Jaccard = 0.6` (`silhouette = 0.3572`, `ARI = 0.5464`)—strictly worse than fingerprint counting—because whole-trace clustering erases **prefix causality** and **branch-point divergence**. Additionally, `ACTION_DOWNROUTE` was never emitted by `miner.py`, and `Gateway` passed only `{"request_fingerprint": fp}` to `PolicyEngine`.
- **TPE (`AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md`):** Solves *static experience admission and safety rules*, but (a) its §7.4 ranker (`0.45 task_sim + 0.25 state_sim + ...`) is **flat metadata-reranked vector RAG** without graph alignment or contrastive failure divergence, and (b) it lacks **online Trajectory Prediction (ATP)** to decide *when* coaching or escalation is needed, risking token bloat and latency regressions on easy turns.

---

## 3. Research Questions & Falsifiable Hypotheses

| ID | Research Question | Falsifiable Claim & Null Criterion |
|---|---|---|
| **RQ1 (ATP — Trajectory Prediction)** | Can a local-first prefix graph predictor $\Psi_{\text{ATP}}(G_{1:t}, x_{t+1})$ predict failure risk, step redundancy, and small-model sufficiency in $\le 2\text{ ms}$ CPU? | **Claim:** Prefix graph dynamics + embeddings beat `HeuristicRouter`, request-only embeddings, and v1 static Node2Vec on held-out AUROC/AUPRC and routed quality. **Falsified if:** graph/prefix features yield $\le 0.01$ AUROC gain over request-only embeddings or breach latency budget. |
| **RQ2 (GER — Graph Experience Retrieval)** | Does prefix-aligned subgraph retrieval with contrastive branch divergence $(M \to a^+ \text{ vs. } a^-)$ improve task success and cut tool failures vs. flat trace RAG and placebo controls? | **Claim:** Contrastive GER (`B4`) outperforms token-matched flat trace RAG (`B3`) and token-matched placebo (`B2`) on paired task success ($p < 0.05$, Holm–Bonferroni). **Falsified if:** `B4 <= B3` or `B4 <= B2`. |
| **RQ3 (Scoring & Verification)** | Do two-stage NLI cache verification and temperature-scaled split conformal risk control fix v1's false-hit (`0.3333`) and calibration (`ECE = 0.1826`) failures at net latency win? | **Claim:** Stage-2 NLI cuts Tier-C false-hit rate to $< 0.05$; conformal scaling achieves $\text{ECE} < 0.05$ and bounds mis-route quality loss $\le \alpha$. **Falsified if:** NLI/scoring overhead pushes break-even hit-rate above measured workload repetition. |
| **RQ4 (Closed Cognitive Loop)** | Does coupling `ATP <-> GER <-> Conformal Scoring` (`B5`) dominate uncoupled `GER` (`B4`) and `Cache+Router` (`B1`) on the Cost–Latency–Success Pareto frontier? | **Claim:** Selective ATP-gated GER (`B5`) yields higher net task-success-per-dollar and lower adverse-intervention rate than unconditional GER (`B4`). **Falsified if:** selective gating performs worse than always-on GER or B1. |

---

## 4. Closed-Loop System Architecture

```
                         ┌──────────────────────────────────────────────────┐
  Target Agent           │         M2 · AgentGate (Cognitive Proxy)         │
  (Base-URL swap         │                                                  │
   OR SDK/MCP)  ────────▶│  1. Exact Cache (model/tools/params isolated)    │
       │                 │  2. Semantic Cache + 2-Stage Verifier (Fast+NLI) │
       │                 │  3. SessionStateResolver -> Prefix Graph G_{1:t} │
       │                 │  4. ATP Forward Model (p_fail, p_red, p_small)   │
       │                 │  5. Conformal Gate -> Route / GER / Abstain      │
       │                 │  6. GER Subgraph Coach (<=96 tok, deterministic) │
       │                 └──────────────────────┬───────────────────────────┘
       │                                        │ proxied call (small or large)
       │                                        ▼
       │                 ┌──────────────────────────────────────────────────┐
       │                 │  DualProvider (Local Metal/CUDA OR Hybrid API)   │
       │                 └──────────────────────┬───────────────────────────┘
       │                                        │ spans + decisions + outcomes
       ▼                                        ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ M1 · TraceStore (SQLite WAL, schema v2) & Partitioned ExperienceStore   │
  └──────────────┬────────────────────────────────────────┬─────────────────┘
                 │ offline train / cal                    │ offline eval
                 ▼                                        ▼
  ┌──────────────────────────────┐         ┌────────────────────────────────┐
  │ M3 · Offline Learner & Miner │         │ M4 · Eval Suite                │
  │ • Fit & calibrate ATP + Judge│         │ • Plane A: counterfactual/safe │
  │ • Extract contrastive motifs │         │ • Plane B: TaskOracle + Tier-C │
  │ • Shadow-first PolicyEngine  │         │ • Trace-clustered CI + Holm-B  │
  └──────────────┬───────────────┘         └────────────────┬───────────────┘
                 │                                          ▼
                 └────────────────────────▶  M5 · Dashboard (Pareto + Tiers)
```

### 4.1 Request-Level vs. Step-Level Prefix Modes (Preserving Base-URL Swap)
To resolve the tension between zero-code base-URL-swap agents and multi-step trajectory prediction:
- **Mode A — Zero-Code Proxy Mode (Base-URL Swap):** `SessionStateResolver` reconstructs the live trajectory prefix $G_{1:t}$ directly from the incoming OpenAI `messages[]` array (system, user, `assistant.tool_calls`, and `role="tool"` result turns), keyed by `session_id` / `trace_id` when supplied.
- **Mode B — Instrumented Agent Mode (SDK / MCP):** The agent (or benchmark harness) writes explicit `KIND_PLAN` / `KIND_TOOL` spans via `TraceStore` / `POST /traces` and passes `trace_id` + `parent_id`, giving ATP/GER full tool-argument, exit-code, and flag telemetry.
- **Rule:** Both modes compile into the identical canonical `PrefixGraph` $G_{1:t}$; AEGIS never guesses unseen intermediate tool states from loose prompt similarity.

### 4.2 Dual-Backend Serving (MacBook Air Metal, NVIDIA CUDA, Hybrid API)
Extend `AegisConfig` and `providers.py` with `small_provider`, `large_provider`, `small_base_url`, `large_base_url`, and nested TOML `[pricing]`, wrapped cleanly in `DualProvider`:

| Hardware Topology | Serving Stack & Config | Models & Critical Operational Guardrails |
|---|---|---|
| **MacBook Air (Apple Silicon M1–M4, 16–24 GB, Metal GPU)** | **Ollama** (`:11434/v1`) or **MLX-LM / llama.cpp** (`-ngl 99`) | Small: `qwen2.5:1.5b` (Q4_K_M, ~1.1 GB); Large: `qwen2.5:7b` (~4.9 GB). **Mandatory:** `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=-1` so both stay resident (preventing 3–6s swap regressions). On 8 GB Airs, run local `1.5b` + cloud API `large`. |
| **NVIDIA GPU (CUDA, 12–24+ GB VRAM)** | **vLLM** dual ports (`:8001` small, `:8002` large) or Ollama CUDA | Small: `Qwen/Qwen2.5-1.5B-Instruct` (`--gpu-memory-utilization 0.25`); Large: `Qwen/Qwen2.5-7B-Instruct` (`0.65`). `cost=0.0`, wall-clock TTFT/total latency measured per route. |
| **Hybrid Local–Cloud Cascade** | `small_provider="local"`, `large_provider="openai"` | Local `small_model` at `$0` handles easy turns; cloud `large_model` handles conformal escalations with explicit `[pricing]` rates. |

**Endpoint Fidelity (`build_app` & `OpenAICompatibleProvider`):**
- Forward `tools`, `tool_choice`, `temperature`, `top_p`, `max_tokens`, `stop`, `response_format`, `seed`; parse `tool_calls` and allow `content: null` on assistant tool-call messages.
- Expose `GET /health` (non-blocking 1s backend probe + warm-model check) and `GET /v1/models` (`aegis-auto`, `small_model`, `large_model`).
- Gate SSE `stream=True` behind `config.enable_streaming` (only implemented in core if the chosen real-agent benchmark client requires SSE; otherwise kept explicit and documented).

---

## 5. Pillar Specifications (Mathematical & Engineering Contracts)

### 5.1 Pillar 1 — Local-First Agent Trajectory Prediction (`aegis/predictor.py`)
Given prefix $G_{1:t} = (V_{1:t}, E_{1:t}, \ell, \phi)$ and candidate request $x_{t+1}$, extract a fixed-width local CPU feature vector $\Phi(G_{1:t}, x_{t+1}) \in \mathbb{R}^d$ strictly using causal attributes available *before* step $t+1$:
1. **Weisfeiler-Lehman & Suffix Motif Features $\Phi_{\text{WL}}^{(1,2)}(G_{1:t})$:** Hash-bucketed 1-hop and 2-hop typed `node_label()` transition counts (with `state_hash` capturing tool status/schema flags). Avoids Node2Vec instability while capturing local execution topology.
2. **Loop & Error Dynamics $\Phi_{\text{dyn}}(G_{1:t})$:** Consecutive identical tool ratio, cycle count, cumulative `FLAG_*` counts, turn depth, remaining step budget, `len(tools)` and schema depth.
3. **Recency-Weighted Embeddings $\Phi_{\text{emb}}(G_{1:t}, x_{t+1})$:** Current `req_emb` concatenated with exponentially decayed prefix span embeddings $\sum_{i=1}^t \gamma^{t-i} e(v_i) / Z$.
4. **Episodic Uncertainty Prior $\Phi_{\text{epi}}(G_{1:t})$:** Empirical failure rate and continuation entropy $H(B \mid M^*)$ from matching prefix motifs in `ExperienceStore`.

**Predictor Operator ($\le 1\text{–}2\text{ ms}$ CPU):**
$$\Psi_{\text{ATP}}(G_{1:t}, x_{t+1}) = \sigma\big(W\Phi(G_{1:t}, x_{t+1}) + b\big) \mapsto \big(\hat{p}_{\text{fail}},\; \hat{p}_{\text{red}},\; \hat{p}_{\text{small}},\; \hat{p}_{\text{coach}}\big)$$
- **Core model:** L2-regularized multi-head logistic regression / lightweight 2-layer numpy MLP (zero extra dependencies, deterministic). *Prefix-GRU is explicitly deferred to stretch/ablation.*
- **Action mapping:**
  - $\hat{p}_{\text{small}}$ drives `ConformalATPRouter` (`config.router = "atp_conformal"`).
  - $\hat{p}_{\text{red}} \ge \tau_{\text{red}}$ emits `prune-recommend` / loop-warning signal.
  - $\hat{p}_{\text{fail}}$ and $\hat{p}_{\text{coach}}$ gate whether GER queries and injects a procedural lesson.

### 5.2 Pillar 2 — Graph Experience Retrieval (`aegis/experience.py`)
Subsumes `AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md` while eliminating flat-RAG ranking and NP-hard Graph Edit Distance:

1. **Strict Admission Gates (`ExperienceStore.ingest_trace`):**
   Admit a completed trace *only* if: (a) terminal trace with verified `TaskOracle` outcome, (b) `previously_enriched == False` (prevents self-reinforcing poisoning loops), (c) zero security/injection flags, (d) per-session/per-user ingestion cap (prevents Sybil flooding), (e) PII/secret redaction completed, and (f) tool names match `^[A-Za-z0-9_.:-]{1,64}$`.
2. **Partitioning & Temporal/Split Isolation:**
   Partition by `(namespace, toolset_fingerprint, schema_version)`. Every query at time $t$ for `task_id` enforces `completed_at < t` and `source_task_id != task_id`. Record index `snapshot_sha256` in `kpis.json`.
3. **Two-Stage Structural + Semantic Retrieval:**
   - *Stage 1:* Partition filter + ANN top-$K_{\text{raw}}$ by task/state embedding.
   - *Stage 2:* Score **prefix structural alignment** via recency-weighted WL-subtree / suffix $k$-gram Jaccard overlap between $G_{1:t}$ and historical prefixes $G'_{1:t'}$:
     $$K(G_{1:t}, G'_{1:t'}) = \lambda \cos(e(x_{t+1}), e(x'_{t'+1})) + (1-\lambda) K_{\text{suffix-WL}}(G_{1:t}, G'_{1:t'})$$
     where $\lambda$ is tuned on `dev` only.
4. **Contrastive Branch Divergence ($\Delta\text{Branch}$):**
   For matched prefix motif $M^*$, aggregate Empirical Bayes smoothed success rates over continuation actions $a$:
   $$\hat{P}_{\text{EB}}(Y=1 \mid M^*, a) = \frac{s^+(M^*, a) + \alpha_0}{n(M^*, a) + \alpha_0 + \beta_0}$$
   Extract the top validated next transition $a^+$ and top observed failure trap $a^-$, requiring a positive Wilson/Beta lower confidence bound $\text{LCB}_{1-\delta}(\text{Div}(a^+ \mid M^*)) > \delta_{\min}$.
5. **Deterministic Bounded `LessonCompiler` ($\le 96$ tokens):**
   Renders **only** allowlisted typed symbols (`tool:*`, schema keys, error flag names, support counts)—zero raw user/tool strings—placed in a delimited `[AEGIS_EXPERIENCE]` block (or emitted out-of-band if the route uses strict structured output).
6. **Cache Key Hygiene:** Compute `exact_key` and `request_fingerprint` on **pre-enrichment** messages (or keyed by `(pre_enrich_key, lesson_ids)`) so dynamic coaching never fragments cache hit rates.

### 5.3 Pillar 3 — Scoring, Verification & Conformal Control (`cache.py`, `judge.py`, `eval_plane_b.py`)
1. **Two-Stage Semantic Cache Verifier:**
   - *Stage 1 (`< 0.2 ms`):* `HeuristicVerifier` upgraded to check canonical `tools` fingerprint, normalized numeric values, negations, and operators.
   - *Stage 2 (`<= 5 ms`, opt-in `[nli]` extra):* Quantized ONNX local CPU bidirectional NLI cross-encoder (`min(P(entails(q -> c)), P(entails(c -> q)))`) triggered **only** when Stage 1 passes, eliminating word-order false hits (`"profit before tax"` vs. `"tax before profit"`).
2. **Temperature Scaling & Trace-Clustered Split Conformal Control:**
   - Split calibration data **by task/prompt group** into `train` / `cal` ($n_{\text{cal}} \ge 200$) / `test`.
   - Fit scalar temperature $T$ on `cal` minimizing NLL to bring `DistilledJudge` and `ATP` `ECE` from `0.1826` down to `< 0.05`.
   - **Conformal Risk Control (CRC) for Routing:** Down-route to `small` iff $\hat{p}_{\text{small}}(G_{1:t}, x_{t+1}) \ge \hat{\lambda}_\alpha$ calibrated on `cal` to bound expected routed quality loss $\le \alpha$ ($\alpha \in \{0.02, 0.05, 0.10\}$). Ambiguous prediction sets `{small, large}` abstain to `ROUTE_LARGE`.
   - **Conformal Abstention for Judge & GER:** Skip caching / skip coaching whenever the prediction set is `{0, 1}` or empty.
3. **Pluggable `TaskOracle` (`eval_plane_b.py`):**
   Replace `::DEGRADED` checks with `TaskOracle.score(item, response) -> (passed: bool, details: dict)`: `MockOracle` (unit tests only), `JsonSchemaToolOracle` (BFCL AST/schema check), `CodeExecutionOracle` (EvalPlus sandboxed unit tests), and `ExactMatchOracle`. Raising an explicit error if a non-mock provider runs `quality_eval` without a real oracle prevents silent `0.0` quality-delta bugs.

---

## 6. Hard Invariants, Fail-Safe Semantics & Overhead Budget

### 6.1 Strict `< 15 ms` Cognitive Latency Budget
Measured wall-clock overhead per miss (`cognitive_latency_ms = t_norm + t_embed + t_ann + t_verify + t_atp + t_ger`) is logged in `Decision` and fed directly into `eval_plane_a` (replacing hardcoded `HIT_OVERHEAD_MS = 5.0`). Target split: `norm <= 0.5 ms`, `embed (warm MiniLM/hashing) <= 6.0 ms`, `ANN <= 0.5 ms`, `2-stage verify <= 5.0 ms`, `ATP <= 1.0 ms`, `GER <= 2.0 ms`. If elapsed time exceeds `config.cognitive_budget_ms` (`15.0`), skip remaining optional stages (`budget_exceeded = True`) and escalate to `ROUTE_LARGE`.

### 6.2 Security, Safety & Error Semantics Matrix

| Boundary | Behavior | Hard Guarantee |
|---|---|---|
| **Exact & Semantic Cache Isolation** | Partitioned | Keys MUST include `(namespace, agent_id, toolset_fingerprint, executed_model_or_auto, response_format, decoding_params)`. Small-model outputs NEVER poison large-model exact keys. |
| **Gateway Outer Wrapper** | **Fail-Open** | Any internal AEGIS exception logs warning, increments `fail_open_count` (alert if `> 1%`), and forwards the unmodified request to `large_model`. |
| **Upstream Provider Failure** | **Fail-Loud** | Upstream HTTP 5xx / timeout / connection failure returns HTTP `502`/`503` error JSON—never masked as HTTP `200` empty text. |
| **Verifier / Conformal Router / GER** | **Fail-Closed** | Verifier error -> `CACHE_MISS`; uncalibrated/ambiguous router -> `ROUTE_LARGE`; leakage/schema/budget fail in GER -> `applied=False` (unmodified prompt). |
| **Admin Auth & PII Hygiene** | **Fail-Closed** | `POST /admin/policies` returns `401` unless `AEGIS_ADMIN_TOKEN` matches (or explicit `allow_insecure_local_admin=True` in local dev); PII redactor runs before SQLite payload persistence. |
| **Real-Run Integrity** | **Fail-Loud** | `real_bench` / `real_run.sh --strict` exits non-zero if local/API model is unreachable rather than silently falling back to `MockProvider`. |

---

## 7. Schema v2 & Module Map (`aegis/`)

Additive SQLite migration (`SCHEMA_VERSION = 2` with `WAL` mode, preserving backward compatibility with v1 databases):
- **`Span`:** `+ step_idx, tool_calls, tool_call_id, state_hash, origin_route`.
- **`Edge`:** `transition_type ∈ {"next", "retry", "escalate", "diverges_to"}`, `+ weight`.
- **`Decision`:** `+ origin_route, atp_risk_score, atp_small_prob, atp_conformal_set, ger_lesson_ids, cognitive_latency_ms, budget_exceeded`.
- **`Policy`:** `+ ACTION_ENRICH = "enrich"`, `ACTION_DOWNROUTE` emitted by calibrated ATP/miner, shadow-by-default unless explicit promotion gate passes.
- **New/Updated Modules:**
  - `aegis/predictor.py` *(new)*: `TrajectoryPredictor`, `TrajectoryPrediction`, WL/dynamic/embedding prefix featurizer.
  - `aegis/experience.py` *(new)*: `ExperienceStore`, `ContrastiveLesson`, `LessonCompiler`.
  - `aegis/providers.py` + `aegis/gateway.py` + `aegis/config.py`: `DualProvider`, `tools`/`tool_calls`/params passthrough, `CacheEntry`, `/health`, `/v1/models`, `cognitive_budget_ms`.
  - `aegis/cache.py` + `aegis/router.py` + `aegis/judge.py`: `TwoStageVerifier`, `ConformalATPRouter`, temperature scaling & conformal abstention.
  - `aegis/eval_plane_a.py` + `aegis/eval_plane_b.py` + `aegis/stats.py` + `aegis/metrics.py`: `TaskOracle`, counterfactual cache+route replay with measured overhead, trace-clustered paired bootstrap, full Holm–Bonferroni family, raw integer Wilson CI counts, provenance `snapshot_sha256` & `prereg_sha256`.

---

## 8. Publication-Grade Evaluation & Scope Discipline (Solo BTP Realistic)

To balance **journal/conference rigor** with **solo BTP feasibility**, lock the primary paper scope to **2 execution-verified real benchmarks + 1 adversarial cache suite** (and cut heavy out-of-scope items like SWE-bench Docker orchestration, GED, and prefix-GRU unless later justified):

### 8.1 Benchmarks & Strict Leakage-Free Splits
1. **Primary Tool-Calling Benchmark — BFCL v3 (Multi-Turn / Live subsets):** Graded deterministically by BFCL AST + executable state oracle; group-split by scenario ID (`40% train / 20% cal / 40% test`, $n_{\text{test}} \ge 250$).
2. **Iterative Code-Repair Benchmark — HumanEval+ / MBPP+ (EvalPlus) or HotpotQA-ReAct:** Multi-step `plan -> act/edit -> test -> fix` loop graded deterministically by unit-test execution (EvalPlus) or frozen Wikipedia EM/F1; problem-ID disjoint splits ($n_{\text{cal}} \ge 200$ across pooled dev/cal or benchmark fold).
3. **Extended Tier-C Adversarial Stress Set (`>= 300` pairs):** Minimal pairs (word-order swaps from PAWS-Wiki/QQP, negation, numbers, entities, tool-schema mutations), `100 cal / 200+ test` disjoint templates.
*(Tier A remains unit/CI mechanism regression only; synthetic Tier B is legacy baseline comparison only.)*

### 8.2 Experimental Arms (`>= 10` Seeds, Trace-Clustered Bootstrap + Holm–Bonferroni)
Run on **at least one real local/hybrid serving setup** (e.g., Apple Silicon Ollama `Qwen2.5-1.5B` + `Qwen2.5-7B`, plus optional Hybrid `1.5B` + `gpt-4o` comparison):
- **B0 · Vanilla Agent:** `large_model` only, no cache/router/GER.
- **B1 · AEGIS-v1 Baseline:** Exact + `HeuristicVerifier` + `HeuristicRouter` (demonstrates v1 false-hit and mis-route gaps).
- **B2 · Placebo Control:** Calibrated cache/router + token-matched non-retrieved template ($\le 96$ tokens; rules out prompt-length effects).
- **B3 · Flat Trace RAG (zero-LLM ExpeL baseline):** Calibrated cache/router + cosine top-$k$ raw trajectory snippet ($\le 96$ tokens).
- **B4 · GER Only:** Calibrated cache/router + Contrastive Graph Experience Retrieval (always-on on eligible misses, no ATP risk trigger).
- **B5 · Full Cognitive AEGIS:** Two-stage NLI cache + Conformal ATP Router + ATP-Gated GER (`<= 15 ms` control plane).

**Pre-Registered Promotion & Publication Gates:**
- Report **Task Success Rate (Pass@1)**, **End-to-End p50/p95 Latency** (with measured cognitive overhead and dynamic break-even hit-rate), **Total Cost / Tokens**, **Routed Quality Delta $\Delta_{\text{routed}}$** (non-inferiority vs $\alpha$), **Adversarial False-Hit Rate** (`< 0.05`), and **Judge/ATP Calibration (`ECE < 0.05`)**.
- Separate superiority tests (Cost, Latency, Task Success) from non-inferiority bounds; commit `prereg_sha256` before final `test` evaluation.

---

## 9. Phased Execution Roadmap

| Milestone | Scope | Exit Gate (Measurable) |
|---|---|---|
| **M1 · Gate-0 Correctness & Hygiene** | Fix `exact_key` poisoning, `tools`/`tool_calls`/decoding params, upstream 5xx error propagation, multi-turn `datasets.py`, `TaskOracle` interface, `stats.py` cluster bootstrap, `docs/thesis.tex:8`, `.ml-env` `pytest`. | 100% unit + integration tests passing; zero silent `::DEGRADED` on non-mock providers. |
| **M2 · Dual Serving & Calibrated Scoring** | `DualProvider` (`small_base_url`/`large_base_url`, `[pricing]`), `/health`, `/v1/models`, temperature-scaled `DistilledJudge` + split conformal abstention, Stage-2 NLI verifier (`[nli]` extra), MacBook Air / CUDA latency profiling. | Judge `ECE < 0.05` on group-disjoint `test`; Tier-C adversarial false-hit rate `< 0.05` within break-even latency. |
| **M3 · ATP + GER Closed Loop** | `schema.py` v2 migration + SQLite WAL, `aegis/predictor.py` (ATP), `aegis/experience.py` (GER contrastive divergence + `<= 96`-tok `LessonCompiler`), `ACTION_ENRICH` shadow mode. | End-to-end cognitive overhead `p95 <= 15 ms` on CPU; zero temporal/task-ID/enrichment leakage in automated audit tests. |
| **M4 · Real-Benchmark Ablations & Paper** | BFCL v3 + HumanEval+/MBPP+ (or HotpotQA-ReAct) across B0–B5 (`>= 10` seeds), Pareto plots, updated `docs/RESULTS.md` + `artifacts/kpis.json` + `docs/thesis.tex`. | Complete statistical tables (paired cluster-bootstrap CIs + Holm–Bonferroni) and reproducible benchmark scripts ready for journal/conference submission. |

---

## 10. Explicitly Deferred / Cut Items (Scope Protection)
- **Cut:** Rust hot-path proxy, Postgres, Neo4j, DuckDB, Node2Vec-as-primary, general Graph Edit Distance (NP-hard), active learning for judge, offline/online LLM lesson prose synthesis (`TPE §11 Phase 5`).
- **Deferred (Stretch Only if Needed):** SSE `stream=True` pass-through (implement only if target benchmark harness requires streaming), prefix-GRU/Transformer ATP (implement only if linear/MLP $\Phi_{\text{WL}} + \Phi_{\text{dyn}} + \Phi_{\text{emb}}$ underperforms), SWE-bench-lite full Docker harness.
