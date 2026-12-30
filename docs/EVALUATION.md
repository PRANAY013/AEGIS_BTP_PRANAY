# AEGIS — Evaluation Methodology

The scientific contract behind every number AEGIS reports. This is the viva-facing
document: it states *what* is measured, *on what corpus*, *against which baseline*,
and *how significance is established*. The actual results are in
[RESULTS.md](RESULTS.md); this file explains why those results are trustworthy.

Design references: DESIGN.md §2 (research questions), §11 (methodology), §12 (KPIs),
§16–18 (originality, risks, stretch goals). Code references: `aegis/eval_plane_a.py`,
`aegis/eval_plane_b.py`, `aegis/stats.py`, `aegis/metrics.py`, `aegis/workload.py`,
`aegis/miner.py`.

---

## 1. Research questions (DESIGN.md §2)

AEGIS is framed as three falsifiable questions, not a feature list. The defensible
novelty is **RQ1**; RQ2 and RQ3 are efficiency/eval questions using known techniques
measured honestly.

- **RQ1 (core / novel).** Can the *offline graph structure of past agent trajectories*
  predict — **with no LLM call** — which future requests are safe to cache or
  down-route, and which tool-calls are redundant? And does a *learned* graph
  representation (Node2Vec + clustering) beat a *trivial interpretable baseline*
  (exact-subpath / fingerprint n-gram dedup) at generating those policies?
  Implemented in `aegis/miner.py::mine_policies` (interpretable),
  `node2vec_ablation` (learned arm), and `compare_methods` (the head-to-head).

- **RQ2 (efficiency).** On real trace workloads, how much end-to-end **cost** and
  **latency** does a safe-by-default semantic cache + cascade router save, and at
  what measured **false-hit** and **mis-route** cost? Implemented in
  `aegis/eval_plane_a.py::replay_decision_layer` (cost/latency) and
  `aegis/eval_plane_b.py::false_hit_eval` / `quality_eval`.

- **RQ3 (eval).** How much task-quality signal does a **distilled CPU judge**
  preserve *relative to human-style gold* (not merely relative to its noisy LLM
  teacher), and is it **calibrated** (ECE/Brier) well enough to gate caching?
  Implemented in `aegis/judge.py`, scored in `aegis/metrics.py`.

The contribution rests on RQ1's *graph-to-policy operator* validated inside a
zero-LLM, local-first measurement loop. Cache/router/replay/judge individually are
prior art (DESIGN.md §3); the claim is the operator, measured honestly.

---

## 2. The three-tier corpus (never pooled) — DESIGN.md §11.1

The single most important methodological rule: **tiers are never averaged
together**, and **all headline numbers come only from Tier B**.

| Tier | Name | Origin | Duplication signal | Role |
|---|---|---|---|---|
| **A** | Mechanism / planted | `workload.generate_workload` — deterministic ReAct scenarios with a dialed `duplication`, `hard_frac`, `failure_frac` and *injected* failure modes | **Planted** (a knob) | Prove the machinery *recovers a known signal*. **Never a headline.** Ground-truth labels held out from the miner/eval. |
| **B** | Emergent-structure SYNTHETIC (headline) | `workload.generate_tier_b` — a bank of 20 natural intents sampled under a **Zipf popularity law** | **Emergent** (a property of the traffic, measured not dialed) | **All headline numbers.** Duplication/failure structure is *discovered*, and the natural duplication rate is reported alongside savings. |
| **C** | Adversarial | `workload.adversarial_pairs` — near-duplicate-but-different minimal pairs (number, negation, entity, antonym, tense, formatting, **word-order**, identical) | n/a | Stress the semantic cache; report where AEGIS **loses** (the false-hit rate). |

**Why headline == Tier B only.** A planted duplication rate is a number *the author
chose*; reporting savings on it is circular ("I set 40% duplication, I recovered
40% savings"). Tier B's duplication *emerges* from Zipf popularity of intents — the
cache hit-rate is a property of the workload, exactly as real traffic repeats. That
is the primary (synthetic) efficiency claim; true external validity awaits real production traces. Tier A exists to answer a *different*
question ("does the mechanism work at all?") and is labeled a mechanism-check
everywhere it appears. The KPI assembler (`aegis/metrics.py`) physically separates
`headline` / `diagnostic` / `mechanism` buckets so a mechanism-check can never be
promoted to a headline in the dashboard.

---

## 3. Baselines & train/test hygiene

### Baselines (DESIGN.md §11.2)
Honest comparison is always *against an alternative method*, never "AEGIS vs raw
provider" alone:

- **RQ1:** interpretable subpath mining **vs Node2Vec + clustering** (the ablation
  that tests whether a learned representation adds anything) — `miner.compare_methods`.
  The design also names GPTCache (cache) and RouteLLM/FrugalGPT (router) as external
  SOTA baselines; those are external tools not bundled offline.
- **RQ2:** AEGIS decision layer **vs the recorded baseline run** on the *same*
  requests (paired), so cost/latency deltas are per-request counterfactuals.
- **RQ3:** distilled student judge **vs the LLM teacher** and **vs gold**, three-way.

### Train/test hygiene (DESIGN.md §11.3)
Thresholds (similarity), router logic, judge distillation, and cluster-K are chosen
on a **dev split**; all reported numbers come from a **held-out test split** the
tuning never touched (`n_test = 240` for the judge). Ground-truth generator labels
(`dup_group`, `injected_failures`) live in `trace.meta` and are read **only** by the
mechanism scorer (`metrics._mechanism`) — never fed back into the miner or eval. This
is the "no grading your own homework" rule from DESIGN.md §7 M0.

---

## 4. Simple tool-agent + BFCL v3 (real tool-calling path)

To validate AEGIS on real tool calls (not only mock scripted prompts), the repo
includes a minimal in-repo loop:

- `aegis/tools.py` — deterministic local tools (`calculator`, `lookup_fact`, `utc_clock`) with JSON schemas.
- `aegis/tool_agent.py` — `ToolLoopAgent` runs `Gateway.chat` in a max-step loop, executes returned `tool_calls`, appends tool results, and records tool spans.
- `scripts/tool_agent_live.py` — live Groq smoke run proving a real model can call a tool through AEGIS and return a final answer.

For external benchmarking, the preferred first harness is **BFCL v3** (`bfcl-eval==2025.6.8`) because it has deterministic AST/state scoring and multi-turn tool-call categories. Integration lives in `benchmarks/bfcl/` and registers:

- `groq-<model>-direct-FC` (baseline: Groq OpenAI-compatible endpoint)
- `groq-<model>-aegis-FC` (treatment: same model through AEGIS `/v1/chat/completions`)

Run small subsets first (`--limit`) due to Groq free-tier limits. See `docs/AGENT_AND_BFCL.md` and `benchmarks/bfcl/README.md` for the full rationale/commands.

## 5. Statistical protocol — what `aegis/stats.py` implements (DESIGN.md §11.4)

Every headline KPI ships with uncertainty, computed in **pure numpy** (no
scipy/statsmodels), deterministic given a seed so a benchmark reproduces exactly.

- **Bootstrap CIs** — `bootstrap_ci(data, iters=10000, ci=0.95, seed)`: 95%
  percentile bootstrap on the mean. Constant data honestly collapses to
  `lo == hi == mean` (no sampling variability to estimate). Rates (hit-rate,
  quality-delta) go through `metrics._rate_with_ci`; the aggregate cost-saved %
  uses a dedicated ratio bootstrap (`metrics._bootstrap_pct_ci`) that resamples
  request indices and recomputes `100·Σ(base−aegis)/Σ(base)`.
- **Paired before→after tests** — `paired_bootstrap(a, b)`: bootstrap on the
  *elementwise* delta `a[i] − b[i]` where `a[i]` and `b[i]` are the **same request**
  under baseline vs AEGIS. Pairing removes per-request variance. Reports
  `mean_delta`, CI, and a two-sided bootstrap p-value.
- **Agreement** — `cohen_kappa(y1, y2)`: chance-corrected agreement for the judge
  (student-vs-gold, teacher-vs-gold, student-vs-teacher). Handles the single-class
  degenerate case explicitly.
- **Multiple-comparison correction** — `holm_bonferroni(pvals, alpha=0.05)`:
  step-down family-wise error control across the ~8 KPIs × ablations grid, so a win
  is not an artifact of running many tests.
- **Pre-registration & multi-seed (DESIGN.md §11.4).** The protocol calls for ≥10
  seeds varying workload/training/clustering, effect sizes with CIs, and a
  committed pre-registration hash of splits/metrics/thresholds/primary-vs-secondary
  before the final run. The current committed artifact is a **single-seed run
  (seed 42)**; the multi-seed sweep and pre-registration commit are the remaining
  rigor items (see [ROADMAP.md](ROADMAP.md)). The machinery to run any seed is
  present and deterministic.

---

## 6. Judge evaluation (RQ3) — DESIGN.md §11.5

The distilled CPU judge is evaluated **three ways, always together**, because each
number answers a different question:

- **Student-vs-gold** — *the number that matters*. How well the cheap local judge
  agrees with human-style ground truth. This is the headline (`judge_student_vs_gold`).
- **Teacher-vs-gold** — *diagnostic*. Exposes the LLM teacher's own bias/noise; the
  teacher is not the ceiling, gold is.
- **Student-vs-teacher** — *diagnostic only*. High agreement here without
  gold-agreement would just mean the student faithfully copied a biased teacher.

Because the judge **gates caching decisions**, calibration is reported alongside
agreement: **ECE** (expected calibration error) and **Brier** score. A judge that is
accurate but overconfident is unsafe as a gate.

---

## 7. Honest latency & false-hit measurement (DESIGN.md §11.8, §9.3)

### Latency — never "excluding embedding"
`eval_plane_a.replay_decision_layer` reports **end-to-end** latency:
- A **hit** pays the span's **measured** control-plane overhead
  (`Decision.cognitive_latency_ms`: norm + embed + ANN + verify + route, recorded
  by the gateway at runtime) and skips generation.
- A **miss** pays that same measured overhead **on top of** full generation latency.

Therefore AEGIS is a *net latency win only above the break-even hit-rate*
`= mean_measured_overhead / mean_baseline_latency`. The break-even rate and the
`is_latency_win` boolean are first-class outputs; p50/p95 are reported for both
baseline and AEGIS. There is no "we excluded the embedding step" sleight of hand.
(Legacy spans recorded before measured overhead existed fall back to the median
measured overhead in the same store, or a locally timed embed — never a fixed
constant. Measured p95 on the offline Tier-B run: ≈ 0.09–0.11 ms.)

### False-hit rate — adversarial gate, non-circular by construction
`eval_plane_b.false_hit_eval` runs the Tier-C adversarial minimal pairs through the
*same* gate as production: cosine `sim >= threshold` **and** the minimal-pair
verifier (`cache.HeuristicVerifier`, which blocks on number/negation/entity diffs
and — since the H3 upgrade — the ordered token sequence, so word-order swaps like
`"profit before tax"` vs `"tax before profit"` are caught). A **false hit** is a
*served* hit where the true answers differ. The reported false-hit rate is
**over served hits**, not over all pairs.

The adversarial set deliberately includes the pairs the verifier must reject; a
0.0 rate is only meaningful because the eval is non-circular (the harness provably
detects false hits when a pass-through verifier is substituted — see
`test_false_hit_eval_detects_false_hit_when_verifier_passes`) and because safe
formatting/identical pairs must still hit. On the current 40-pair mock set the
measured false-hit rate is **0.0** (10 served hits, 0 false; Wilson CI upper
≈ 0.28 — small-n uncertainty remains).

---

## 8. Threats to validity & reproducibility (DESIGN.md §11.9, §17)

**Threats, stated openly:**
- **Synthetic-workload / mock-only external validity.** The offline corpus is
  generated (Tier B intents + Zipf), not scraped from a production system. Real
  named public agent-trace datasets are the intended Tier B substitute and are *not*
  yet wired in — this is the single biggest external-validity gap.
- **Deterministic mock oracle.** Results come from `providers.MockProvider`, a
  deterministic cost/answer function. Costs are ~1e-4/request; the *shape* of the
  savings is real but absolute dollar figures are placeholders until a real hosted/
  local model is benchmarked.
- **Hashing embedder limits.** The default offline embedder is a hashing embedder,
  which captures exact and formatting-variant duplication but **not** true semantic
  paraphrase. Real paraphrase value requires sentence-transformers (`embedder="st"`),
  a tested-but-not-exercised-offline path.
- **Single-seed run.** The committed artifact is seed 42 only; multi-seed CIs across
  workload/clustering seeds are pending.
- **Judge circularity.** Mitigated by the human-gold three-way eval + calibration,
  but the gold set here is synthetic-canonical, not multi-annotator human.

**Reproducibility (DESIGN.md §11.9):**
- Every offline stage is **seedable and deterministic** — identical `(n, seed)` →
  identical workload, traces, and KPIs.
- One command reproduces the headline: `aegis bench --n 300 --seed 42`.
- Docker Compose provides a one-command stack; the core is numpy-only and needs no
  API key, network, or GPU.
- The reproducibility appendix (named datasets + licenses, seed list, hardware spec,
  pre-registration hash) is partially populated: seed and command are fixed, hardware
  is currently `unset` in the KPI meta and should be filled at report time.
