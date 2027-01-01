# AEGIS Adversarial Audit & Evolution Plan

> **Historical planning document.** Module paths referenced below predate the 2026-12-31 consolidation (now 19 files in `aegis/`); see [ARCHITECTURE.md](ARCHITECTURE.md) for the current layout.


**Target Research Title:** *Artificial Cognitive Architecture: Local-First Agent Trajectory Prediction, Graph Experience Retrieval, and Scoring Methodologies*  
**Mode:** Plan & Adversarial Analysis Only (**zero code modified**).  
**Superseded / Reconciled Spec:** See [2026-12-28-aegis-design.md](superpowers/specs/2026-12-28-aegis-design.md) for the full 4-member Multi-Agent Council specification.  
**Basis:** Direct line-by-line inspection of `aegis/`, `tests/`, `docs/`, `aegis.toml`, `artifacts/kpis.json`, and `docs/AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md`.

---

## Executive Verdict (Before Building Anything New)

AEGIS already has an unusually disciplined engineering foundation: clean module boundaries (M0–M5), a shadow-by-default policy engine, fail-open gateway semantics, bootstrap CIs with Holm-Bonferroni correction, and honest separation of synthetic mechanism checks (Tier-A) from emergent baselines (Tier-B).

However, **adversarial inspection of the actual source code** reveals **five concrete defects/blind spots** that will invalidate real-model experiments and journal/conference claims if not fixed *before* adding cognitive features:

1. **Cross-model cache poisoning in `Gateway._chat_impl` (`aegis/gateway.py:135-210`).** Requests routed to `small_model` are stored in `exact_cache` under `large_model`'s `exact_key`, and all cache hits hardcode `route_chosen = ROUTE_LARGE`.
2. **Silent loss of `tools` & decoding params in `OpenAICompatibleProvider` (`aegis/providers.py:139-149`).** `normalize.py` hashes `tools`, `stop`, `response_format`, and `seed` into the cache key, while `OpenAICompatibleProvider.complete()` drops them from the HTTP payload and assumes `message["content"]` is non-null (breaking tool-call turns).
3. **Vacuous `0.0` quality loss on real LLMs (`aegis/eval_plane_b.py:53-61`, `aegis/judge.py:31-38`, `aegis/real_bench.py:121`).** `quality_eval` grades answers via `quality_label_from_answer` (`0 if "::DEGRADED" in answer else 1`). Because real models (Ollama/vLLM/OpenAI) never emit `"::DEGRADED"`, any real-model run falsely reports `downroute_quality_delta = 0.0`.
4. **Multi-turn context stripping in `real_bench` (`aegis/datasets.py:85-100`, `aegis/mock_agent.py:125`).** `datasets.py` extracts user turns independently and `MockAgent` sends each prompt in isolation without prior assistant/tool history.
5. **The existing `AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md` is flat-retrieval TPE, not yet Graph Experience Retrieval + Trajectory Prediction.** Its ranking formula (§7.4) is cosine vector similarity + metadata weights—a reviewer will critique it as "metadata-reranked RAG" unless we upgrade it to true **subgraph/divergence matching** paired with **online prefix trajectory prediction** and **calibrated scoring**.

---

## Part 1 — Verified Current State & Documentation-to-Code Audit

### 1.1 Repository, Git, and Environment Reality
- **Git status (`main` @ `0330ca1`):**
  - `M docs/thesis.tex` — line 8 has an accidental stray character (`\usepackage{enumitem}f`) that will fail `pdflatex` compilation.
  - `docs/AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md` — 666-line proposed TPE design (written without live repo access, per its §6.0 note).
  - `?? report_presentation_aftifacts/` — BTP reports/synopsis PDFs/PPTX.
- **Python environment check:** `/Users/pranay/.ml-env/bin/python3` resolves `aegis` and `numpy 2.5.5`, but **`pytest` is not installed** in `.ml-env` (`No module named pytest`). Installing `.[dev]` or verifying the active test virtualenv is required before executing `aegis test` / `pytest`.

### 1.2 Module-by-Module Code vs. Docs Matrix

| Module | Source Files | Verified Behavior | Docs Alignment & Discrepancies |
|---|---|---|---|
| **M0 · Workload & Providers** | `mock_agent.py`, `workload.py`, `providers.py` | Deterministic `MockAgent` (max 12 steps), Tier-A/B/C generators, `MockProvider`, `LocalLLMProvider` (`_free=True`), `OpenAICompatibleProvider`. | **Gap:** `OpenAICompatibleProvider.complete()` omits `tools`, `stop`, `response_format`, `seed` and doesn't parse `tool_calls`. |
| **M1 · Trace Store** | `store.py`, `schema.py` | SQLite (`SCHEMA_VERSION = 1`), deterministic `ORDER BY rowid` span retrieval, `Span`/`Edge`/`Trace`/`Decision`, held-out `Trace.meta`. | **Accurate.** Solid foundation for graph extensions. |
| **M2 · AgentGate** | `gateway.py`, `cache.py`, `router.py`, `policy.py`, `normalize.py`, `embeddings.py`, `ann.py` | Exact + verifier-gated semantic cache (`HeuristicVerifier`), `HeuristicRouter` + `JudgeGatedRouter`, shadow `PolicyEngine`, fail-open wrapper, FastAPI `/v1/chat/completions`, `/metrics`, `/stats`, `/admin/policies`. | **Bugs/Drift:** (1) `small_model` outputs cached under `large_model` `exact_key`; (2) `build_app` drops decoding params (`temperature`, `max_tokens`, `seed`, etc.) and rejects `stream: true`; (3) `router="learned"` silently falls back to `HeuristicRouter`; (4) `aegis.toml` omits `local`/`ollama` and `local_base_url`. |
| **M3 · TraceGraph Miner** | `miner.py` | Interpretable `cache-eligible`, `prune-recommend`, `risk-flag` + `node2vec_ablation` (with numpy fallback). | **Accurate.** Matches RQ1 negative result (`Jaccard = 0.6`). Note: `ACTION_DOWNROUTE` is defined in `schema.py`/`policy.py` but `miner.py` never emits `downroute` policies yet. |
| **M4 · Eval Suite** | `eval_plane_a.py`, `eval_plane_b.py`, `judge.py`, `stats.py`, `gold.py`, `metrics.py` | Plane A (replay with `HIT_OVERHEAD_MS = 5.0`, safety invariants, normalized Levenshtein regression) + Plane B (`quality_eval`, `false_hit_eval`, numpy `DistilledJudge` + ECE/Brier + 3-way κ). | **Bugs/Drift:** (1) `replay_decision_layer` only replays cache, not routing; (2) `quality_eval` relies on `"::DEGRADED"`, breaking real-model quality evaluation. |
| **M5 · Dashboard & Real Bench** | `dashboard/report.py`, `report.py`, `datasets.py`, `real_bench.py`, `scripts/real_run.sh` | Self-contained HTML report, OpenAI/ShareGPT JSONL ingest, Ollama reachability probe + offline fallback. | **Artifact Drift:** `artifacts/kpis.json` on disk is an `n=20, seed=1` run (`cost_saved_pct=34.74%`, `hardware="Darwin 25.5.0 / arm / Python 3.11.15"`), whereas `docs/RESULTS.md` documents `n=300, seed=42` (`cost_saved_pct=93.41%`) and states `Hardware: unset`. |

### 1.3 Honest Baseline Numbers (From `docs/RESULTS.md` & `docs/REAL_RUN.md`)
- **Synthetic Tier-B (`n=300, seed=42`, MockProvider + Hashing):** `93.41%` cost saved `[90.51, 96.07]`, `0.9333` cache hit-rate (driven by `0.79` synthetic Zipf exact dup + `0.1433` semantic formatting variants).
- **Real-Shaped Sample (`data/sample_traces.jsonl`, MockProvider + Hashing):** `12.1%` natural duplication → `10.6%` cost saved.
- **Known Weaknesses (The Real Starting Line for Research):**
  - Adversarial false-hit rate: **`0.3333`** (`[0.1518, 0.5829]`, `n=40` pairs; `HeuristicVerifier` misses word-order swaps).
  - Downroute quality Δ: **`0.2767`** (`[0.2267, 0.3267]`; `HeuristicRouter` mis-routes 27.7% of prompts).
  - Distilled judge ECE: **`0.1826`** (miscalibrated gate; validated only on lexical `::DEGRADED`, not real tasks).
  - M3 RQ1 Node2Vec ablation: **`Jaccard = 0.6`**, `silhouette = 0.3572`, `ARI = 0.5464` (strictly worse than interpretable mining).

---

## Part 2 — Plan: Productionizing the Router & Local/API Model Serving

**Objective:** Fix the gateway/provider/eval contracts so AEGIS cleanly routes real agent workloads across **hosted APIs** and **local-hosted models** on **Apple Silicon (MacBook Air Metal GPU)** and **NVIDIA CUDA GPUs**, with an honestly calibrated router.

### 2.1 Fix Core Gateway & Provider Contracts (Pre-requisite)
1. **Fix `exact_key` & Route Attribution (`aegis/gateway.py`):**
   - When `requested_model` is omitted (auto-routing mode), compute `exact_key` using a sentinel or `route_chosen`, **or** store `resp` under the *actual executed model's* `exact_key` (`call_req`), never storing `small_model`'s response under `large_model`'s key.
   - Persist `origin_route` on cached entries so cache hits accurately report whether the served answer originated from `small` or `large`.
2. **Full Agent-Ready OpenAI Endpoint (`aegis/gateway.py`, `aegis/providers.py`):**
   - Forward `temperature`, `top_p`, `max_tokens`, `stop`, `response_format`, `seed`, `tools`, and `tool_choice` through `build_app()` → `Gateway.chat()` → `OpenAICompatibleProvider.complete()`.
   - Extend `ChatResponse` with `tool_calls: list[dict] | None` and `raw_message: dict | None` so tool-calling agents (ReAct, MCP clients, OpenAI SDK) work cleanly when `content` is `None`.
   - Add `GET /health` (pings configured local/hosted backend(s) and reports warm model status) and `GET /v1/models` (exposes configured `small_model`, `large_model`, and `"aegis-auto"`).
   - Add SSE `stream=True` pass-through/tee in `build_app()` (accumulating chunks to record spans/cache on stream completion, bypassing semantic cache only if streaming fails mid-flight).
3. **Dual-Endpoint Model Routing (`aegis/config.py`, `aegis/providers.py`):**
   - Replace single `local_base_url` assumption with optional **`small_base_url`** and **`large_base_url`** (defaulting to `local_base_url` / `provider_base_url`), plus `small_provider` / `large_provider`.
   - This unlocks **three clean deployment topologies** with zero code changes:
     - **Single Local Server:** Ollama serving both `small` and `large` on `:11434/v1`.
     - **Dual Local vLLM/llama.cpp Servers:** `small` on `:8001/v1`, `large` on `:8002/v1`.
     - **Hybrid Local-Cloud Cascade:** `small` on local MacBook Air / RTX GPU (`cost = 0.0`), `large` on OpenAI/Anthropic/Groq API.

### 2.2 Hardware Serving Profiles (MacBook Air GPU vs. NVIDIA GPU)

| Profile | Engine & Transport | Recommended Models | Critical Tuning & Gotchas |
|---|---|---|---|
| **MacBook Air (Apple Silicon M1–M4, 16–24 GB Unified Memory, Metal GPU)** | **Ollama** (`http://localhost:11434/v1`) or **MLX-LM / llama.cpp** (`-ngl 99`) | Small: `qwen2.5:1.5b` (Q4_K_M, ~1.1 GB) or `llama3.2:1b`<br>Large: `qwen2.5:7b` or `llama3.1:8b` (Q4_K_M, ~4.9 GB) | **Must set** `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=-1`. Otherwise Ollama unloads `7b` to load `1.5b`, adding ~3–6s disk-reload penalty that destroys down-routing latency wins. On 8 GB Airs, use `1.5b` local + hosted API `large` (hybrid cascade). |
| **NVIDIA GPU (CUDA, 12–24+ GB VRAM, e.g., RTX 3060/4090/L4)** | **vLLM** (`vllm serve`) for continuous batching, or **Ollama** CUDA | Small: `Qwen/Qwen2.5-1.5B-Instruct` (`:8001`)<br>Large: `Qwen/Qwen2.5-7B-Instruct` or `14B-AWQ` (`:8002`) | With vLLM on a single 24 GB GPU, set `--gpu-memory-utilization 0.25` (small) and `0.65` (large) via `small_base_url` / `large_base_url`. Measure TTFT + tok/s honestly (`cost=0.0`, or optional amortized GPU $/hr proxy). |
| **Hosted API (OpenAI / Anthropic-compatible / OpenRouter)** | `OpenAICompatibleProvider` (`AEGIS_API_KEY`) | Small: `gpt-4o-mini`<br>Large: `gpt-4o` | Add explicit model-to-price table in `aegis.toml` `[pricing]` instead of falling back to `DEFAULT_PRICE = (0.005, 0.015)`. |

### 2.3 Router Evolution Plan (`aegis/router.py`)
Replace `HeuristicRouter`'s naive word-count + 25-cue-word heuristic with a **three-stage zero-LLM router**:
1. **Stage R1 — Feature-Engineered Linear/MLP Router (Local CPU < 2 ms):**
   - Inputs: local embedding (`all-MiniLM-L6-v2` or `bge-small`), prompt token count, number/schema complexity of `tools`, conversation turn depth, and (when available) M3 graph risk prior for the current trace prefix.
   - Train offline on `(prompt, small_passed, large_passed)` pairs from real benchmarks (never `::DEGRADED`).
2. **Stage R2 — Calibrated Conformal Escalation (`JudgeGatedRouter` v2):**
   - Apply **Platt / temperature scaling** on a held-out dev calibration split to output calibrated $P(\text{small suffices} \mid x)$.
   - Apply **split conformal risk control**: down-route to `small` *only if* $\hat{P}(\text{small suffices} \mid x) \ge \tau_\alpha$, guaranteeing empirical mis-route rate $\le \alpha$ on exchangeable workloads.
3. **Stage R3 — Real Quality Evaluation Fix (`aegis/eval_plane_b.py`):**
   - Replace hardcoded `::DEGRADED` grading with a **pluggable `TaskOracle`** interface: (a) deterministic execution/regex/AST/test-suite grader for coding & tool benchmarks, (b) reference/gold comparison, and (c) mock `::DEGRADED` kept *strictly* inside `MockOracle` for unit tests.

---

## Part 3 — Research & Architecture Evolution Plan

### 3.1 Industry Evolution Framing
The AI engineering stack has matured sequentially:
> `LLM → Prompt → Context → RAG → MCP → Agents → Harness → Automated Harness → Graph & Cognition`

- **Stateless Tool-Use (`LLM → … → Agents`):** Agents can plan and invoke MCP/API tools, but start every episode with **procedural amnesia**—repeating identical schema errors, dead-end tool loops, and unnecessary expensive calls.
- **Scaffolding Bottleneck (`Harness → Automated Harness`):** Current harnesses rely on static heuristics or **online LLM-in-the-loop reflection/critique** (Reflexion, self-refine), which multiplies runtime latency and token cost.
- **The Next Layer (`Graph & Cognition`):** AEGIS introduces a **local-first, non-parametric cognitive control plane** (<15 ms CPU/tiny-encoder overhead, zero hot-path autoregressive LLMs) that sits beside any agent execution plane and closes four cognitive functions:

```
  [Perception: M1 Trace Graph] ──▶ [System-1 Intuition: ATP Prefix Predictor]
              ▲                                     │
              │                                     ▼
  [Metacognition: Calibrated Scoring] ◀── [Procedural Memory: GER Subgraph Coach]
```

### 3.2 Three Core Research Pillars (Tightly Aligned to the Paper Title)

#### Pillar 1: Local-First Agent Trajectory Prediction (ATP)
- **Scientific Question:** *Given a partial trajectory prefix $T_{1:t} = (x_0, s_1, \dots, s_t)$ recorded in `TraceStore`, can a lightweight local predictor estimate outcome failure, loop onset, and small-model sufficiency before step $t+1$ executes, with <10 ms latency?*
- **Why this fixes M3's RQ1 negative result:** Current `miner.py` mines static full-trace counts after completion and showed Node2Vec clustering didn't beat fingerprint counting (`Jaccard = 0.6`). Turning M3 into **online prefix prediction** directly uses graph topology *at decision time*:
  - Encode prefix $T_{1:t}$ using: (a) typed transition-motif features (Weisfeiler-Lehman / $k$-gram `node_label()` paths, repeat-tool ratios, schema-error history), and (b) pooled span embeddings.
  - Train lightweight predictors (regularized logistic/MLP, Markov/CRF baseline, and small prefix-GRU ablation) to output three heads:
    1. $P(\text{fail} \mid T_{1:t})$ — triggers early warning / intervention.
    2. $P(\text{redundant\_next} \mid T_{1:t})$ — enables **safe** `prune-recommend` or loop breaking.
    3. $P(\text{small\_suffices} \mid T_{1:t})$ — drives the Stage-R2 conformal router.

#### Pillar 2: Graph Experience Retrieval (GER) & Contrastive Procedural Coaching
- **Upgrading `AEGIS_TRAJECTORY_ENRICHMENT_MASTER_DESIGN.md` from Flat RAG to True Graph Retrieval:**
  - *Critique resolved:* Flat cosine ranking (`0.45 task_sim + 0.25 state_sim + ...`) ignores trajectory topology.
  - **GER Mechanism:**
    1. **Contract-First Graph Indexing:** Partition `ExperienceStore` by `(namespace, toolset_fingerprint, schema_version)`. Store typed trajectory DAGs with verified outcomes (`TaskOracle` pass/fail).
    2. **Two-Stage Structural + Semantic Retrieval:** Retrieve candidate traces by dense task/state embedding, then score **prefix structural alignment** (weighted graph edit distance / WL-subtree overlap between current prefix $T_{1:t}$ and historical subgraphs).
    3. **Contrastive Divergence Extraction (The Key Novelty):** For a matched prefix motif $M$, query the graph for **divergence branches**—comparing successful continuations $(M \to a^+)$ against failed continuations $(M \to a^-)$ observed from the same state class.
    4. **Deterministic Bounded Lesson Compiler:** Render a strict $\le 96$-token `[AEGIS_EXPERIENCE]` control block (zero raw user/tool text, zero hot-path LLM) stating both the validated path *and* the observed failure trap, placed after system instructions (or emitted out-of-band if the adapter forbids mutation).
    5. **Strict Temporal & Split Isolation:** For any test query at step $t$, mask all traces completed at $\ge t$ or belonging to the same task/benchmark item to guarantee zero leakage.

#### Pillar 3: Scoring, Calibration & Causal Attribution Methodologies
- **Unifying the scattered scoring pieces into a rigorous methodology:**
  1. **Two-Stage Semantic Cache Verification (Lowering the `0.3333` False-Hit Rate):** Keep `HeuristicVerifier` as a 0.1 ms fast pre-filter, and add an opt-in quantized local CPU **Cross-Encoder / NLI verifier** (`nli-deberta-v3-xsmall` or `MiniLM` cross-encoder) to catch word-order/paraphrase traps. Report the **latency-vs-false-hit Pareto curve** (`HIT_OVERHEAD_MS` measured dynamically, not hardcoded `5.0`).
  2. **Calibrated Metacognitive Gating (Fixing `ECE = 0.1826`):** Apply **temperature scaling + split conformal prediction** to both `DistilledJudge` and the ATP predictor. When the conformal prediction set is ambiguous (`{pass, fail}`), the cognitive layer **abstains** from caching/enrichment and escalates to `large_model`.
  3. **Three-Way + Execution-Oracle Validation:** Replace synthetic `::DEGRADED` checks with execution-verified task oracles, continuing AEGIS's three-way reporting (`student-vs-gold`, `teacher-vs-gold`, `student-vs-teacher`, ECE, Brier).

### 3.3 Experimental Design & Ablation Matrix (Conference / Journal Ready)

To avoid synthetic-only rejection, evaluate on **real tool-using and multi-step agent benchmarks** with deterministic execution oracles (e.g., **BFCL** for function/tool calling, **SWE-bench-lite** or **HumanEval+/MBPP+** for iterative code repair, and **τ-bench** or **HotpotQA-ReAct** for multi-turn tool use), run across $\ge 10$ seeds with paired bootstrap CIs and Holm-Bonferroni correction:

| Arm | Cache + Router | Experience / Prediction | What It Isolates |
|---|---|---|---|
| **B0 · Vanilla Agent** | Off (`large_model` only) | None | Raw frontier/local baseline |
| **B1 · AEGIS Base** | Exact + Verifier Semantic + Heuristic Router | None | Current AEGIS baseline |
| **B2 · Placebo Control** | B1 + Calibrated Router | Token-matched non-retrieved template | Rules out prompt-length / attention placebo |
| **B3 · Naive Trace RAG** | B1 + Calibrated Router | Flat cosine top-$k$ raw trajectory excerpt (token-matched) | Standard experiential RAG baseline (ExpeL-style without LLM) |
| **B4 · GER Only** | B1 + Calibrated Router | **Contrastive Graph Experience Retrieval** (no ATP risk gate) | Value of graph-divergence retrieval & deterministic compression |
| **B5 · Full Cognitive Arch** | Exact + NLI-Verified Semantic + Conformal ATP Router | **GER + Calibrated ATP Gate** (enriches/intervenes only when predicted helpful & calibrated) | Full proposed system (Cost, Latency, Task Success, Safety) |

### 3.4 Recommended Phased Execution Order
1. **Milestone 1 (Plumbing & Correctness):** Fix the 5 verified defects (`exact_key` cross-model bug, `OpenAICompatibleProvider` `tools`/params/`tool_calls`, `quality_eval` oracle interface, `real_bench` multi-turn context, `docs/thesis.tex` typo + `pytest` env).
2. **Milestone 2 (Local/Hybrid Serving & Calibrated Router):** Dual `small_base_url`/`large_base_url` serving on MacBook Air (Ollama/MLX) + NVIDIA (vLLM), Stage-R1/R2 conformal router, and measured end-to-end latency profiling.
3. **Milestone 3 (Real-Benchmark Harness + Scoring Study):** Wire execution-oracle adapters (BFCL / code-repair / multi-turn ReAct) and benchmark `HeuristicVerifier` vs. local NLI cross-encoder + calibrated `DistilledJudge` (`ECE < 0.05`, adversarial false-hit `< 0.05`).
4. **Milestone 4 (ATP + GER + Ablation Runs):** Implement `TraceStore` prefix graph extractor, contrastive GER compiler (`action="enrich"`), ATP prefix predictor, and run B0–B5 ablations across $\ge 10$ seeds to generate the paper's Pareto frontiers and statistical tables.