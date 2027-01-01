> **SUPERSEDED (2026-12-30):** This is the dated v1 report. Its verifier and
> latency figures (false-hit 0.33, fixed 5 ms overhead, break-even 0.006) were
> superseded by the Step 2/M2 measurements: false-hit 0.0 on the same 40-pair
> mock set, measured control-plane overhead p95 ≈ 0.09 ms, and judge ECE ≈ 0.0012
> after temperature scaling. See [RESULTS.md](RESULTS.md) errata,
> [STATUS_AUDIT.md](STATUS_AUDIT.md), and [EXECUTION_PLAN.md](EXECUTION_PLAN.md)
> for current numbers. Retained as the v1 delivery record; do not cite its
> figures as current. Inline `[v1 legacy]` labels mark the superseded claims below;
> the current offline suite is 293 tests (292 passed, 1 skipped).

# AEGIS — Agent Efficiency, Graph-Intelligence & Scoring
### A local-first, zero-runtime-LLM platform for making agents cheaper and more reliable, proven with a deterministic eval loop

**Author:** Pranay Pandey (2K23/CS/308), Department of Computer Science, Delhi Technological University
**Deliverable:** B.Tech Capstone (BTP) — solo
**Date:** 2026-07-31
**Reproducible artifact:** `python -m aegis.cli bench --n 300 --seed 42` → `artifacts/kpis.json`, `artifacts/report.html`

---

## Abstract

LLM agents are expensive and unreliable *at runtime*: every step is a paid, high-latency, non-deterministic API call, and failures (loops, hallucinated tools, schema violations, silent quality drops) are hard to catch. AEGIS is a local-first platform that makes any OpenAI/Anthropic-style agent cheaper and more reliable while its own machinery makes **zero LLM calls at runtime** — all hot-path work (embeddings, ANN, graph mining, the quality judge) is local CPU. The central research claim (RQ1) is a formally-specified operator mapping the offline graph structure of past trajectories to runtime cache/route/prune policies, validated against a trivial interpretable baseline inside a zero-LLM measurement loop. On an emergent-structure **synthetic** Tier-B corpus (n=300, seed 42) with Zipf duplication measured at 0.79 — a property of the fixed intent bank, higher than realistic traffic — a safe-by-default exact + verifier-gated semantic cache saves **93.4% of cost** (95% CI 90.5–96.1) at a **93.3% hit-rate** `[v1 legacy: 5 ms fixed latency/break-even 0.006 superseded by measured per-span overhead]`. Honesty is instrumented: on an adversarial minimal-pair set the semantic verifier's worst-case **false-hit rate was 0.33 in v1** `[v1 legacy; superseded by 0.0 with the ordered-sequence verifier]`, and down-routing to the small model costs 0.28 in quality. The distilled CPU judge reaches κ=1.0 versus exact gold, but this is a **diagnostic** mechanism check (lexical separability of a planted token on the mock oracle), not an RQ3 quality claim. For RQ1, a Node2Vec+clustering arm does **not** beat the interpretable miner (it recovers a subset, cache-policy Jaccard = 0.6). Results are deterministic and reproducible from a single seeded command; all figures use the offline deterministic MockProvider, so cost/latency are modelled, not measured against a real model.

---

## 1. Introduction

LLM agents pay, per step, in three currencies: **money** (tokens), **latency** (network + generation), and **reliability** (non-determinism, silent failure). Existing tooling reduces one at the cost of another — semantic caches risk serving wrong answers, cascade routers risk quality regressions, and "cheaper" frameworks often reduce cost by calling *more* LLMs, re-introducing runtime cost and non-determinism. Most tools are also single point-solutions (a cache, or a router, or a tracer) rather than a closed observe→optimize→prove loop.

**Thesis.** The recurring, wasteful structure in an agent's *past* trajectories can be mined **offline, with no LLM**, into safe runtime policies that cut cost and latency — and the savings can be proven **for free**, deterministically, without any new generation. AEGIS is the system that tests this thesis and reports the result honestly, including where it loses.

**Contributions.**
- **A graph→policy operator (RQ1, the novel core).** A formally-specified mapping from mined trajectory structure to typed policies `{cache-eligible, downroute, prune-recommend, risk-flag}`, each `{scope, condition, action, expected_effect, confidence}`, with an interpretable primary method and a learned (Node2Vec) ablation compared head-to-head.
- **A zero-runtime-LLM, local-first gateway.** Exact-match cache, verifier-gated semantic cache, heuristic + judge-gated cascade router, shadow-mode policy engine, fail-open — all local CPU.
- **A split, honest eval loop.** Plane A (free, deterministic: cost/latency/safety/regression by replaying the decision layer over recorded traces) + Plane B (bounded quality via a distilled CPU judge evaluated against gold with calibration).
- **A three-tier corpus discipline** that never pools mechanism (planted), headline (emergent-structure synthetic), and adversarial data, with every headline number carrying a 95% CI.
- **A reproducible artifact:** ~8.6k LOC across 19 files (18 modules + `__init__.py`), 293 tests (292 passed, 1 skipped; v1 report body counts below are historical), one seeded command, numpy-only core.

**Positioning vs the author's Adobe work.** AEGIS is deliberately distinct from the author's Adobe/MHSC internship (an **LLM-driven, online** harness optimizer). AEGIS is **deterministic + local + graph-analytics with a zero-LLM eval loop**, and asks a different, falsifiable question (RQ1). Schema, harness, and methodology are re-derived from public sources; no Adobe IP is used.

---

## 2. Related Work

Every capability in AEGIS except the graph→policy core exists somewhere. The honest claim is that the **graph-mined-trajectory → runtime-policy operator**, validated inside a **zero-LLM, local-first, closed measurement loop**, is the contribution.

| Capability | GPTCache | FrugalGPT / RouteLLM | LiteLLM / Portkey | Langfuse / Helicone | VCR replay | JudgeLM / Prometheus | Node2Vec | **AEGIS** |
|---|---|---|---|---|---|---|---|---|
| Semantic cache | ✅ | — | partial | — | — | — | — | ✅ (safe-by-default + verifier + false-hit KPI) |
| Cascade / model routing | — | ✅ | partial | — | — | — | — | ✅ (heuristic + judge-gate) |
| Trace / telemetry store | — | — | — | ✅ | — | — | — | ✅ (+ decision metadata) |
| Deterministic record/replay | — | — | — | — | ✅ | — | — | ✅ (cost/latency/safety only) |
| Distilled local judge | — | — | — | — | — | ✅ | — | ✅ (+ human-gold + calibration) |
| Graph representation learning | — | — | — | — | — | — | ✅ | ✅ (as the RQ1 *ablation*, not primary) |
| **Graph-mined trajectory → runtime policy** | — | — | — | — | — | — | — | **✅ (novel core, RQ1)** |
| Zero-runtime-LLM, local-first, integrated loop | — | — | — | — | — | — | — | **✅** |

**What is not novel:** the cache, router, replay, and judge are individually known techniques; AEGIS uses safer, more honest variants of them. **What is novel:** the operator that turns mined trajectory structure into runtime policy, and the discipline of proving it with a zero-LLM loop and a non-circular false-hit KPI. "Local-first / zero-runtime-LLM" is an engineering requirement, not a scientific claim.

---

## 3. Research Questions

- **RQ1 (core / novel).** Can the offline graph structure of past agent trajectories predict — *without any LLM call* — which future requests are safe to cache or down-route, and which tool-calls are redundant? Does a learned graph representation (Node2Vec + clustering) beat a trivial interpretable baseline (exact-subpath / fingerprint dedup) at generating these policies?
- **RQ2 (efficiency).** On realistic agent-trace workloads, how much end-to-end **cost** and **latency** does a safe-by-default semantic cache + cascade router save, and at what measured **false-hit** and **mis-route** cost?
- **RQ3 (eval).** How much task-quality signal can a distilled CPU scorer preserve *relative to gold* (not merely relative to its noisy teacher), and can it be **calibrated** well enough to gate caching decisions?

---

## 4. System Design

### 4.1 Modules and data flow

Nineteen focused files (18 modules + `__init__.py`) mapped to six milestones (M0–M5), each with clean, independently-testable boundaries.

```mermaid
flowchart TD
    M0["M0 · Mock Agent + Workload Gen<br/>deterministic ReAct, seeded 3-tier corpora<br/>(mechanism tier only; labels held out)"]
    M2["M2 · AgentGate (runtime, always-on)<br/>exact cache · verifier-gated semantic cache<br/>heuristic + judge-gated router<br/>shadow policy engine · fail-open"]
    PROV["LLM provider<br/>mock (offline) | local (0-cost) | hosted"]
    M1["M1 · Trace Store (SQLite)<br/>spans · edges · decisions · schema_version"]
    M3["M3 · TraceGraph Miner (OFFLINE, novel core)<br/>interpretable subpath/fingerprint mining → policies<br/>Node2Vec + clustering ablation (RQ1)"]
    M4["M4 · Eval Suite (OFFLINE)<br/>Plane A: cost/latency/safety/regression (FREE)<br/>Plane B: quality via distilled judge vs gold"]
    M5["M5 · Dashboard<br/>self-contained HTML: CIs, tiers, break-even, negatives"]

    M0 -->|requests + decision meta| M2
    M2 -->|proxied call| PROV
    M2 -->|traces + decisions| M1
    M1 -->|traces| M3
    M3 -->|policy bundle<br/>SHADOW by default| M2
    M1 -->|recorded traces| M4
    M2 -->|decisions| M4
    M4 -->|KPIs with CIs| M5
```

Flow: **agent → gateway → provider**, every request traced → **miner** turns traces into policies → gateway applies them (shadow first) → **eval** proves the delta for free → **dashboard** shows it.

### 4.2 Design principles

1. **Safe by default.** Exact-match is tried before semantic; every semantic hit must pass a second-stage verifier before it is served; prune outputs are *recommendations only*, never silent hot-path mutations.
2. **Fail-open.** Any internal error (index down, verifier error, policy parse fail) transparently forwards to the provider. A fail-open-rate metric guards against benefits silently vanishing (`fail_open_count = 0` in the reported run).
3. **Shadow policies.** Mined policies are logged, not enforced, until an A/B win justifies promotion (`policy_enforce = False` by default).
4. **Local-first, zero-runtime-LLM.** The only LLM in the picture is the agent being optimized. All AEGIS hot-path work is numpy/CPU; the core has no required non-numpy dependency.
5. **Honest measurement.** Cost and latency reported separately; every headline number carries a 95% CI; self-generated (Tier-A) data is never a headline.

### 4.3 Trace & decision data model (M1)

```
Trace    { trace_id, session_id, agent_id, schema_version, started_at, ended_at,
           outcome, total_cost, total_latency_ms }
Span     { span_id, trace_id, parent_id, kind(llm|tool|plan),
           request_fingerprint,   # hash of system+messages+tools+decoding params
           exact_key, embedding,  # exact + semantic keys
           request_params, input, output, tokens_in, tokens_out,
           cost, latency_ms, ts, flags[] }
Edge     { trace_id, from_span, to_span, transition_type }   # trajectory graph
Decision { span_id, cache_result(exact_hit|semantic_hit|miss), similarity,
           verifier_pass, route_chosen, policy_applied, shadow, fail_open }
```
The cache/replay key is the **full normalized request** (system + all messages + tool defs + decoding params) — never just the last user message. Reliability `flags` (`loop`, `hallucinated_tool`, `schema_violation`, `no_terminate`, `low_quality`) are added in a later versioned pass, never by the component that later trains on them.

---

## 5. Implementation

**Tech stack.** Python 3.11+; the core is **numpy-only** and runs fully offline. Optional extras are behind install flags and unit-tested against fakes: `.[serve]` (FastAPI HTTP gateway), `.[cache]` (Redis exact-cache store), `.[fast]` (hnswlib ANN), `.[embed]` (sentence-transformers), `.[graph]` (networkx/node2vec for the learned M3 ablation). Everything degrades gracefully — Redis falls back to memory, ANN falls back to brute force, Node2Vec falls back to a numpy n-gram embedding.

**Scale.** ~8,633 LOC across 19 files (18 modules + `__init__.py`) in `aegis/` (LOC snapshot from v1; current tree is the same 19 files); 293 tests (292 passed, 1 skipped).

**Key mechanisms.**

- **Exact cache** (`cache.ExactCache`) — TTL + LRU map on the full-request hash. Always correct: it can only return the answer to a byte-identical request.
- **Semantic cache + verifier** (`cache.SemanticCache`, `cache.HeuristicVerifier`) — an ANN top-1 above `similarity_threshold=0.83` is served *only if* the minimal-pair verifier also passes. The v1 verifier rejected hits when prompts differed in **numbers** (multiset), **negation** count, or **content tokens**, leaving **word-order** pairs as the documented residual (`[v1 legacy: false-hit 0.33]`). The shipped Step-2 ordered-sequence verifier also checks token/number order and tool-schema fingerprints; adversarial false-hit is **0.0** on the same 40-pair mock set (Stage-2 NLI deliberately not adopted).
- **Cascade router** (`policy.HeuristicRouter`, `policy.JudgeGatedRouter`, plus `ConformalATPRouter` / `LargeOnlyRouter` in v2) — a zero-LLM hardness score from prompt length + reasoning cue words routes "easy" requests to the small model; the judge-gated variant escalates low-confidence small routes to the large model ("pay rather than risk a regression").
- **Deterministic replay** (`eval.replay_decision_layer`) — replays the decision layer over recorded traces: 0 cost per hit, recorded cost per miss; `[v1 legacy: +5 ms fixed embedding/ANN overhead]` superseded by measured per-span `cognitive_latency_ms` (median/timed-embed fallback only for legacy spans lacking decisions). Harness-regression uses a *normalized* Levenshtein trajectory diff (not byte-equality, since provider outputs are not byte-reproducible).
- **Distilled judge** (`judge.DistilledJudge`) — numpy logistic regression over local embeddings, deterministic (zero-init GD), reporting student-vs-gold / teacher-vs-gold / student-vs-teacher κ plus ECE/Brier calibration.
- **Local-LLM provider** (`providers.LocalLLMProvider`) — treats any OpenAI-shaped local server (Ollama / LM Studio / llama.cpp / vLLM) as a first-class, **zero-cost** provider; the offline default is a deterministic `MockProvider` with a stable hidden difficulty function.

---

## 6. Evaluation Methodology

**Three-tier corpus (never pooled).**
- **Tier A — Mechanism (M0-injected).** Planted duplication + injected failures; proves the machinery *recovers a known signal*. Ground-truth labels held out from the miner/eval. Reported only as "planted-signal recovery," **never** as headline.
- **Tier B — Headline (emergent-structure synthetic).** Intent popularity follows a **Zipf** law, so duplication *emerges* rather than being dialed. The natural duplication rate is measured (0.79) and reported alongside savings. All headline numbers come from Tier B.
- **Tier C — Adversarial.** Near-duplicate-but-different-answer minimal pairs (number/negation/entity/antonym/tense/word-order) for the false-hit stress test; the answer key is computed from ground-truth `canonical_answer`.

**Baselines.** Interpretable mining **vs Node2Vec + clustering** (RQ1); AEGIS **vs AEGIS−M3** ablation framing. Design intent additionally names GPTCache and RouteLLM/FrugalGPT as external baselines; the reported run exercises the internal interpretable-vs-learned comparison.

**Statistical protocol.** Mean ± 95% bootstrap CI on every headline KPI; paired before→after deltas for cost; hit-rate CIs via proportion bootstrap. Thresholds, router logic, judge, and cluster-K are set on a dev split; reported numbers come from the held-out split.

**Judge evaluation.** Three-way, always together: **student-vs-gold** (the number that matters), teacher-vs-gold (exposes oracle bias), student-vs-teacher (diagnostic), plus calibration (ECE/Brier), since the judge may gate caching.

**Honest latency.** No "excluding embedding." `[v1 legacy: a hit pays a fixed 5 ms overhead]` — current code measures per-request control-plane overhead (`cognitive_latency_ms`, p95 ≈ 0.09 ms on the 300-request mock run; budget 15 ms) and a **miss pays that overhead on top of full generation**. AEGIS is a net latency win only above the published **break-even hit-rate**.

---

## 7. Results

All numbers below are from `artifacts/kpis.json` (n=300, seed 42, mock provider). Tier B is headline; Tier A is a mechanism check.

### 7.1 Headline efficiency (RQ2, Tier B)

| KPI | Value | 95% CI | Note |
|---|---|---|---|
| Cost saved | **93.4%** | 90.5 – 96.1 | $0.109 → $0.007 per 1k requests |
| Cache hit-rate | 93.3% | 90.3 – 96.0 | exact 0.79 + verifier-gated semantic 0.143 |
| Latency p50 | 800 → **5 ms** `[v1 legacy]` | — | baseline vs AEGIS; superseded by measured per-span overhead (~0.09 ms p95 control plane) |
| Latency p95 | 800 → 805 ms `[v1 legacy]` | — | a miss pays generation + measured control-plane overhead (v1 fixed 5 ms) |
| Break-even hit-rate | 0.006 `[v1 legacy]` | — | superseded by measured overhead; current golden bench derives break-even from measured latency |
| Down-route quality Δ | **0.277** | 0.227 – 0.327 | honest quality cost of routing hard prompts to the small model |
| Fail-open count | 0 | — | benefits did not silently vanish |

The headline savings are dominated by **exact** duplication (0.79), which emerged from Zipf popularity and was measured, not dialed. Semantic hits add 0.143 on formatting variants. This is an efficiency result about *this workload's* duplication structure, not a universal cost-reduction claim.

### 7.2 False-hit worst case (RQ2, Tier C)

`[v1 legacy — do not cite as current]` On 40 adversarial minimal pairs the v1 verifier admitted a top-1 hit 37.5% of the time, of which **33.3% were false hits** (the word-order trap *"profit before tax"* vs *"tax before profit"*). The Step-2 ordered-sequence verifier now catches these; current adversarial false-hit is **0.0** on the same mock set (see `docs/RESULTS.md` and `docs/STATUS_AUDIT.md`).

### 7.3 RQ1 — interpretable vs learned mining

| Arm | Cache policies | Prune | Risk | Cluster quality |
|---|---|---|---|---|
| Interpretable (primary) | 30 | 0 | 0 | — |
| Node2Vec + k-means (ablation) | 18 | 0 | 0 | k=3 (silhouette-selected), silhouette 0.357, ARI stability 0.546 (≥10 seeds) |
| **Overlap (Jaccard)** | **0.6 (cache)** | n/a (prune) | — | — |

The learned arm recovers only a **subset** of the interpretable baseline's cacheable set (18 of 30; cache Jaccard = 0.6) while adding cost and opacity; its clusters are weakly separated (silhouette 0.357) with moderate cross-seed stability (ARI 0.546). **RQ1 answer: on this corpus, Node2Vec does not beat — indeed underperforms — the trivial interpretable miner.** This comparison is a policy-set-agreement + stability *proxy*; the decisive downstream paired-utility significance test is future work. Per DESIGN §2 this is a valid, reportable (negative) result and the interpretable method ships as primary. No prune/risk policies were mined on the clean Tier-B corpus.

### 7.4 RQ3 — distilled judge

| Comparison | κ | Reading |
|---|---|---|
| Student vs gold | **1.00** | the headline: the CPU judge matches exact gold |
| Teacher vs gold | 0.51 | the LLM teacher is the noisier oracle |
| Student vs teacher | 0.51 | diagnostic only |
| Calibration | ECE 0.18, Brier 0.038 `[v1 legacy]` | superseded by temperature-scaled ECE 0.0012 / Brier on group-disjoint test |

The distilled judge reproduces gold labels exactly on this corpus and beats its own noisy teacher (κ 0.51). The gold signal here is deterministic (the `::DEGRADED` suffix), so κ=1.0 reflects a clean-separation task, not human-annotation difficulty — see §8.

### 7.5 Mechanism check (Tier A, not headline)

| Metric | Value |
|---|---|
| Injected-failure detection (P / R / F1) | 1.0 / 1.0 / 1.0 (tp=16, fp=0, fn=0) |
| Planted-duplication recovery | 0.99 (Tier A) / 0.93 (Tier B) |
| Tier-A cost saved (planted dup 0.36) | 35.5% (CI 30.0 – 41.0) |

Tier A confirms the machinery recovers a known signal; its lower cost saving simply reflects its lower planted duplication. It is shown to validate the mechanism, never as impact.

### 7.6 Safety & determinism

Safety invariants pass on 300/300 traces (no illegal tool, no schema violation, all terminate, no loop). Harness-regression: **0/300 regressed** — reruns of the same seeded workload produce identical normalized trajectories. Deterministic replay is what makes the cost/latency numbers free and repeatable.

---

## 8. Discussion & Threats to Validity

- **Offline mock oracle.** The reported run uses `MockProvider`, whose quality signal is a deterministic `::DEGRADED` suffix on hard prompts routed to the small model. This is why judge κ=1.0 and safety = 1.0: the task is cleanly separable. These numbers demonstrate the *mechanism and plumbing are correct*; they do **not** claim a real model would be judged perfectly. The real-provider and sentence-transformer paths are implemented and unit-tested against fakes but not exercised against a paid API in the sandbox.
- **Hashing-embedder limits.** The default embedder is a 256-dim hashing embedder. It captures token-overlap similarity (hence semantic hits on *formatting* variants) but not deep paraphrase. Real paraphrase caching needs `embedder="st"` (sentence-transformers); the semantic-hit rate of 0.143 should be read as a floor for lexical variants, not a paraphrase result.
- **Single-host, benchmark-driven.** All numbers are single-machine, single-process; there is no concurrency/throughput claim. Latency is modeled (baseline 800 ms, hit overhead 5 ms), not wall-clock from a live provider; the **shape** of the result (break-even hit-rate, hit vs miss asymmetry) is the contribution, not the absolute milliseconds.
- **What the numbers do claim:** given this workload's measured duplication, a safe-by-default cache saves ~93% of cost deterministically, at a bounded and disclosed false-hit cost, with no LLM in AEGIS's own loop.
- **What they do not claim:** that 93% transfers to any other workload (it is a function of duplication), that the semantic verifier is safe against reordering (it is not — 0.33 false-hit), or that a learned graph method is useless in general (only that it did not beat the baseline *here*).

---

## 9. Limitations & Future Work

Deferred deliberately, to avoid over-engineering ahead of a measured need (DESIGN §5, §18):

- **Real public traces (Tier B).** Swap the synthetic Zipf corpus for named public agent/chat-trace datasets; re-measure headline savings on discovered (not generated) duplication.
- **Sentence-transformer embeddings.** Flip `embedder="st"` to test paraphrase-level semantic caching; expect higher semantic-hit rate and a re-measured false-hit trade-off.
- **Real model benchmarking.** Run the local/hosted provider paths end-to-end for genuine cost/latency and a human-annotated gold set (report human–human κ as the ceiling).
- **Learned router.** Only after the heuristic router's mis-route ceiling is measured against real difficulty labels; report labeling budget and label noise.
- **Prune A/B.** Deterministic replay *cannot* validate prunes (pruning changes the trajectory, so no recorded output exists for the new context). Validate via live A/B with a task-success oracle; report task-success delta and breakage rate.

Explicitly *not* built (each gated behind a measured justification that has not arrived): Rust hot-path, Postgres, Neo4j, active learning. The value-per-complexity rule cut them from v1.

---

## 10. Conclusion

AEGIS shows that the wasteful structure in an agent's past trajectories can be turned into safe runtime savings by a local, zero-LLM operator, and that those savings can be proven deterministically and for free. On an emergent-structure synthetic Zipf corpus it saves 93.4% of cost at a 93.3% hit-rate, with a disclosed 0.33 worst-case false-hit and a 0.28 down-route quality cost. On the falsifiable core question (RQ1), a learned Node2Vec method does **not** beat a trivial interpretable miner (cache Jaccard 0.6 in the n=300 run) — reported plainly, as the methodology requires. The system is deterministic, local-first, numpy-only at its core, and reproducible from one seeded command. Its honesty is instrumented: mechanism data never counts as headline, the false-hit rate is non-zero by design, and negative results are shown rather than hidden.

---

## References

- **GPTCache** — Bang, F. *GPTCache: An Open-Source Semantic Cache for LLM Applications.* 2023.
- **FrugalGPT** — Chen, L., Zaharia, M., Zou, J. *FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance.* 2023.
- **RouteLLM** — Ong, I. et al. *RouteLLM: Learning to Route LLMs with Preference Data.* 2024.
- **LiteLLM** — BerriAI. *LiteLLM: unified interface / proxy for LLM APIs.* (software)
- **Portkey** — Portkey AI. *AI Gateway.* (software)
- **Langfuse** — Langfuse. *Open-source LLM engineering / observability platform.* (software)
- **Helicone** — Helicone. *Open-source observability for LLM applications.* (software)
- **VCR** — Ruby VCR. *Record HTTP interactions and replay them deterministically in tests.* (software; the record/replay pattern)
- **JudgeLM** — Zhu, L. et al. *JudgeLM: Fine-tuned Large Language Models are Scalable Judges.* 2023.
- **Prometheus** — Kim, S. et al. *Prometheus: Inducing Fine-grained Evaluation Capability in Language Models.* 2023.
- **Node2Vec** — Grover, A., Leskovec, J. *node2vec: Scalable Feature Learning for Networks.* KDD 2016.
- **Cohen's kappa** — Cohen, J. *A Coefficient of Agreement for Nominal Scales.* 1960.
- **Calibration (ECE)** — Guo, C. et al. *On Calibration of Modern Neural Networks.* ICML 2017.
- **OpenTelemetry** — CNCF. *OpenTelemetry tracing specification.* (schema provenance)

---

## Appendix: Reproducibility

**Environment.** Python 3.11 (`requires-python >= 3.11`); numpy-only core, no network, no GPU, no API key required. Package `aegis` 0.1.0.

**Seed & configuration.** Seed 42 throughout. Key defaults (`aegis/config.py`): `embedder="hashing"` (dim 256), `ann="brute"`, `similarity_threshold=0.83`, `default_cache_mode="exact"`, `router="heuristic"`, `policy_enforce=False` (shadow), `provider="mock"`. Mock pricing: large $(0.005, 0.015)$ / small $(0.0005, 0.0015)$ per 1k (in, out) tokens; hard-prompt threshold 7; hit overhead 5 ms; baseline latency 800 ms.

**Reproduce the headline artifact (offline, ~1 s):**
```bash
pip install -e .                              # numpy-only core
python -m aegis.cli bench --n 300 --seed 42   # -> artifacts/kpis.json + report.html
open artifacts/report.html                    # self-contained dashboard (CIs, tiers, break-even)
```

**Other entrypoints:**
```bash
python -m aegis.cli mock  --n 200 --db run.sqlite   # generate + run a workload into a trace db
python -m aegis.cli mine  --db run.sqlite           # mine policies + print the failure report
python -m aegis.cli report --kpis artifacts/kpis.json --out artifacts/report.html
python -m aegis.cli gateway --port 8080             # OpenAI-compatible gateway (needs .[serve])
python -m pytest -q                                 # 293 tests (292 passed, 1 skipped)
```

**Optional real-provider / real-embedding paths** (mechanism present, unit-tested against fakes):
```toml
# aegis.toml
[provider]
provider = "local"                            # zero-cost local LLM (Ollama/LM Studio/llama.cpp/vLLM)
local_base_url = "http://localhost:11434/v1"
[embeddings]
embedder = "st"                               # sentence-transformers for real paraphrase caching
```

**Determinism guarantee.** Identical `(n, seed)` yields byte-identical corpora and identical KPIs; harness-regression asserts 0/300 trajectory drift across reruns. The only thing a sandbox cannot do is call a real paid API — that path is implemented and tested, not exercised here.
