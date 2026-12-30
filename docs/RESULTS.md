# AEGIS — Results (legacy v1 mock reference)

> **Status (2026-12-30 errata):** The numbers below are **offline MockProvider
> mechanism results** from v1 and are **not** real-world efficiency claims. They
> are retained for reproducibility only. Three v1 figures have since been
> superseded by measured v2 results (same `bench --n 300 --seed 42` shape):
> adversarial false-hit **0.3333 → 0.0** (10/40 safe hits, 0 false; Wilson 95%
> CI [0, 0.2775]) after the ordered-sequence verifier (Step 2); judge ECE
> **0.1826 → 0.0012** after temperature scaling (raw 0.1940); and the fixed
> 5 ms hit overhead is replaced by **measured** per-span
> `Decision.cognitive_latency_ms` (bench p95 ≈ 0.09 ms; break-even ≈ 0.00008).
> Cost-saved 93.41% / hit-rate 0.9333 are unchanged. For current status see
> [STATUS_AUDIT.md](STATUS_AUDIT.md), [EXECUTION_PLAN.md](EXECUTION_PLAN.md), and
> [AGENT_AND_BFCL.md](AGENT_AND_BFCL.md). Note that `artifacts/kpis.json` on disk
> is overwritten by `make bench` (ignored by git; matches this table only when
> mock models `mock-small`/`mock-large` are unpolluted by `.env`).

Real numbers from a single deterministic run. Every figure below is copied verbatim
from `artifacts/kpis.json`; nothing is illustrative. Read [EVALUATION.md](EVALUATION.md)
first for what each number does and does **not** claim.

## Reproduce

```bash
aegis bench --n 300 --seed 42     # -> artifacts/kpis.json, artifacts/report.html
```

- **Command:** `aegis bench --n 300 --seed 42`
- **Requests:** n = 300 (Tier B headline); n = 292 usable (Tier A mechanism)
- **Seed:** 42 (deterministic; identical `(n, seed)` reproduces these exact numbers)
- **Provider:** `MockProvider` — deterministic offline cost/answer oracle, no API
  key, no network, no GPU. Absolute costs are ~1e-4/request placeholders; the
  *shape* of the savings is real, the dollar magnitude is not.
- **Embedder:** default offline hashing embedder (captures exact + formatting
  variants, not true paraphrase).
- **Hardware:** `unset` in the KPI meta — fill in at report time.

---

## 1. Tier-B headline (the only externally-valid numbers)

Duplication here is **emergent** (Zipf popularity of intents), measured not dialed.

| KPI | Value | 95% CI | n | What it means | What it does NOT claim |
|---|---|---|---|---|---|
| **Cost saved %** | **93.41%** | [90.51, 96.07] | 300 | Fraction of provider cost eliminated by the cache layer at the workload's natural duplication | Not a dollar figure — MockProvider costs are placeholders |
| Cost saved (abs, mean/req) | 0.0001 | [0.0001, 0.0001] | 300 | Paired per-request cost delta; bootstrap p = 0.0 | Absolute magnitude is mock-priced |
| **Cache hit-rate** | **0.9333** | [0.9033, 0.9600] | 300 | Requests served from cache (exact 0.79 + verifier-gated semantic 0.1433) | Inflated by the offline corpus's high repeat rate; real traffic will differ |
| **False-hit rate** | **0.3333** | — | 40 pairs | *Adversarial worst-case*: of 0.375 served hits, one third were wrong-answer | **Not** the production false-hit rate — this is the Tier-C stress set incl. word-order pairs the verifier cannot catch |
| **Downroute quality Δ** | **0.2767** | [0.2267, 0.3267] | 300 | Fraction of prompts the large model got right but the small model did not — the honest quality cost of down-routing | Not a claim that routing is free; it quantifies the loss |
| **Latency p50 / p95 (baseline)** | 800 / 800 ms | — | 300 | Recorded generation latency | — |
| **Latency p50 / p95 (AEGIS)** | 5 / 805 ms | — | 300 | p50 = a hit (embedding overhead only); p95 = a miss (overhead **on top of** generation) | Not "excluding embedding" — misses pay the 5 ms overhead too |
| **Break-even hit-rate** | 0.0063 | — | — | Above ~0.63% hit-rate AEGIS is a net latency win; here `is_latency_win = true` | Below break-even AEGIS would be a latency *regression* |
| **Judge student-vs-gold κ** | **1.0** | — | 240 test | Distilled CPU judge perfectly agrees with gold on this set | On this deterministic-mock gold; not a human multi-annotator κ |
| Judge calibration ECE / Brier | 0.1826 / 0.0375 | — | 240 | Calibration of the gating judge | ECE 0.18 is non-trivial miscalibration — the judge is accurate but not perfectly calibrated |
| **Safety pass-rate** | **1.0** | — | 300 traces | 0 illegal-tool, 0 schema-violation, 0 non-terminate, 0 loop | Tier-B traces carry no injected failures |
| **Regressions** | **0 / 300** | — | 300 | Deterministic replay: rerun produced identical normalized trajectories (0 unpaired) | Trajectory-level, under normalized-Levenshtein tolerance 0 |

**Diagnostic (Tier B, not headline):**

| Metric | Value | 95% CI | n |
|---|---|---|---|
| Small-model correct rate | 0.7233 | [0.6733, 0.7733] | 300 |
| Large-model correct rate | 1.0 | [1.0, 1.0] | 300 |
| Student-vs-teacher κ | 0.509 | — | 240 |
| Teacher-vs-gold κ | 0.509 | — | 240 |

Read together: the judge matches **gold** perfectly (κ = 1.0) while agreeing with its
noisy **teacher** only moderately (κ = 0.509) — i.e. the student did *not* merely copy
a biased teacher, it tracks ground truth better than the teacher does. The teacher's
own gold agreement is also 0.509, so the teacher is the noisy party here.

---

## 2. Tier-A mechanism check (NOT a headline)

Planted signal on the deterministic ReAct corpus. This proves the machinery
**recovers a known signal**; it is explicitly labeled mechanism-only.

| Metric | Value | Meaning |
|---|---|---|
| Injected-failure **precision** | **1.0** | tp = 16, fp = 0 |
| Injected-failure **recall** | **1.0** | tp = 16, fn = 0 |
| Injected-failure **F1** | **1.0** | Every planted failure (loop / schema / non-terminate) detected, no false alarms |
| **Duplication recovery** | **0.9875** | Of 160 planted duplicates, 98.75% recovered by the exact cache (formatting variants share a dup_group but not an exact_key, honestly lowering it below 1.0) |
| Cost saved % (Tier A) | 35.52% [30.04, 41.00] | On *dialed* 0.356 duplication — a mechanism figure, not an efficiency claim |
| Cache hit-rate (Tier A) | 0.3562 [0.3014, 0.4110] | Tracks the dialed duplication knob |
| Downroute quality Δ (Tier A) | 0.2586 [0.2069, 0.3103] | n = 290 |

> The top-level `mechanism` block reports `duplication_recovery = 0.93` over 300
> duplicates — this is the *emergent* recovery measured on the Tier-B corpus (same
> scorer, applied to the real tier); it is still a recovery/mechanism metric, not a
> headline efficiency number.

---

## 3. RQ1 — interpretable mining vs Node2Vec ablation

Does a *learned* graph representation beat the trivial interpretable baseline at
generating policies? (`min_support = 3`)

| Method | Cache policies | Prune policies | Risk flags | Silhouette | Stability ARI |
|---|---|---|---|---|---|
| **Interpretable** (subpath / fingerprint) | 30 | 0 | 0 | — | — |
| **Node2Vec + clustering** (k=3, silhouette-selected) | 18 | 0 | — | 0.3572 | 0.5464 |
| **Overlap (Jaccard)** | **0.6** | n/a | — | — | — |

**Honest reading:** the learned arm recovers only a **subset** (18 of the 30
cacheable fingerprints; cache Jaccard = 0.6) while adding cost, a dependency, and
opacity — clusters are weakly separated (silhouette 0.36) with moderate stability
(ARI 0.55 over ≥10 seeds). Per DESIGN.md §18, Node2Vec-as-primary is only justified
if it *beats* interpretable mining — **it does not** (it is strictly worse here).
This is a valid negative result: the interpretable baseline ships, the learned
method stays an ablation. Note: this is a policy-set-agreement + cluster-stability
*proxy*; the decisive downstream paired-utility significance test is future work
(see ROADMAP). No prune/risk policies exist on the clean Tier-B corpus.

---

## 4. Measured duplication per tier

The duplication rate is a **measured property**, reported so savings can be judged in
context (DESIGN.md §11.1).

| Tier | n | Exact-dup rate | Semantic-hit rate | Origin |
|---|---|---|---|---|
| **A** (mechanism) | 292 | 0.3562 | 0.0 | Planted knob |
| **B** (headline) | 300 | 0.79 | 0.1433 | Emergent Zipf (discovered, not dialed) |

Tier B's 0.79 exact + 0.1433 semantic = 0.9333 total hit-rate — the same figure as
the headline cache hit-rate, confirming the savings trace directly to *discovered*
repetition.

---

## 5. Runtime gateway & failure report (supporting)

**Gateway metrics** (the live treatment path, 300 requests):
exact hits 111, semantic hits 169, misses 20; small routes 20, large routes 0;
fail-open count 0; measured cost saved 0.003281.

**Failure-mode report** (`aegis mine`): flag counts — loop 1, hallucinated-tool 0,
schema-violation 7, no-terminate 8, low-quality 0. Riskiest subpaths by flag count:
`tool:calc` (9), `tool:search` (5), `tool:retrieval` (2). Redundant subpath:
`tool:search -> tool:search` (1).

---

## 6. One-line honesty summary

Cost savings (93%) and cache hit-rate (0.93) are real *for this corpus* but ride on an
unusually high emergent duplication rate; the false-hit rate (0.33) is an adversarial
worst-case, not production; the learned RQ1 arm does not beat the trivial baseline;
and all absolute costs are deterministic-mock placeholders pending a real-model
benchmark and a multi-seed sweep.
