# AEGIS — Roadmap

What is done, what is deliberately left undone, and what is worth doing next. Every
extension is graded against the project's governing principles: **local-first,
zero-runtime-LLM, and value-per-complexity** (DESIGN.md §5). "No component ships
unless it moves a §12 headline metric or is required for correctness/safety."

---

## Done / complete

All six v1 modules are built, wired, and tested — **292 tests pass, 1 skipped**
(293 collected), all offline and deterministic; hardened through repeated adversarial
review passes plus the M2/M3 v2 pillars, the 2026-12-31 consolidation to 19 files in
`aegis/` (18 modules + `__init__.py`), and the Step-6 offline ablation-arm harness.
Gate-0 correctness/hygiene from the v2 spec is complete, and live Groq + simple tool
agent + BFCL v3 smoke paths are working; see [STATUS_AUDIT.md](STATUS_AUDIT.md) for
what is still missing (M4 real-model ablations) and [AGENT_AND_BFCL.md](AGENT_AND_BFCL.md)
for the live paths.

| Area | Status |
|---|---|
| **M0 Mock agent + workload** | Deterministic seeded ReAct agent; Tier-A planted generator, Tier-B emergent-Zipf generator, Tier-C adversarial minimal pairs (`workload.py`) |
| **M1 Trace store** | SQLite spans/edges/decisions, schema-versioned, held-out `meta` labels (`store.py`, `schema.py`) |
| **M2 AgentGate** | Exact + verifier-gated semantic cache, cascade router (heuristic/judge-gated/conformal ATP/large-only), shadow policy engine, fail-open; dual serving + `[pricing]` + `cognitive_budget_ms`; `/health` + `/v1/models` (`gateway.py`, `cache.py`, `policy.py`) |
| **M3 TraceGraph miner + ATP/GER** | Interpretable subpath/fingerprint mining → policies; Node2Vec+clustering ablation; RQ1 head-to-head (`miner.py`). Online prefix ATP with temperature scaling + split conformal sets and leakage audit (`predictor.py`); partitioned cross-trace GER with ≤96-token compiler, shadow default / opt-in enforce (`experience.py`); deterministic Wilson-LCB SLM promotion/quarantine trust tiers (`policy.py`) |
| **M4 Eval suite** | Plane A (free: cost/latency/safety/regression) + Plane B (bounded: quality, false-hit, distilled judge vs gold + calibration) (`eval.py`, `judge.py`, `metrics.py`) |
| **M5 Dashboard** | Self-contained HTML report with CIs and tier labels (`metrics.py::render_report`) |
| **Dual-tier bench** | `aegis bench` runs Tier-A mechanism + Tier-B headline in one shot |
| **Statistical protocol** | Bootstrap CIs, paired bootstrap, Cohen's κ, Holm-Bonferroni — pure numpy (`metrics.py`) |
| **Local-LLM provider** | `providers.LocalLLMProvider` — zero-cost Ollama/LM Studio/llama.cpp/vLLM path, unit-tested against a fake server (no network) |
| **Gold-label plumbing** | `judge.py`; three-way judge eval (student/teacher/gold) + ECE/Brier |
| **Honest false-hit** | Adversarial worst-case measured honestly (0.0 on the 40-pair mock set post-H3 ordered-sequence verifier; non-circularity guarded by test) |
| **Honest latency** | End-to-end p50/p95 + break-even hit-rate, embedding overhead never excluded (measured per-span since M2; generation latency still mock-modelled offline) |
| **CLI `sweep`** | Multi-seed (≥10), corpus varied per seed, across-seed t-based 95% CI (`cli.py`) |
| **Gateway hardening** | HTTP input validation (400/413), `/admin/policies` bearer auth (401), Prometheus `/metrics` + JSON `/stats`, structured logging, `fail_open_rate` alerting |
| **Config robustness** | env overlay (`AEGIS_*`), per-field type coercion, clear errors on malformed TOML/JSON |
| **Packaging** | renderer shipped inside `aegis/` (non-editable `pip install .` verified in CI) |
| **Real-trace path** | `aegis/workload.py` loader (OpenAI/ShareGPT JSONL) + `aegis/real_bench.py` + `scripts/real_run.sh` — turnkey real-model/real-trace run (see [REAL_RUN.md](REAL_RUN.md)); sample gives a realistic ~10% saving at 12% natural duplication |
| **Step-6 ablation arms (offline)** | `ARM_PRESETS` B0–B5, `context_mode` (`none`/`placebo`/`flat_rag`/`ger`), B5 calibrated ATP failure-risk gate, `FlatRAGStore`, and `real_bench.run_arm_bench` / `--arms B0,...,B5` offline harness with per-arm KPIs and reports |
| **BFCL v3 preregistration** | Isolated-venv adapter; committed 1800-case group-disjoint train/cal/test manifest (`benchmarks/bfcl/prereg_bfcl_v3.json`, test 725); split-exact evaluation + machine-readable score summary |

---

## Deliberately NOT done (avoiding over-engineering)

These were cut or deferred *on purpose* — DESIGN.md §11–18 documents each as ballast
or a gated stretch goal. They are listed here so their absence reads as a decision,
not an omission.

- **Rust hot-path, Neo4j, Postgres, DuckDB** — cut in the adversarial design review;
  no measured bottleneck justifies them for a single-host benchmark project.
- **Node2Vec as the primary miner** — the ablation shows it does *not* beat the
  interpretable baseline (recovers a subset, cache Jaccard 0.6), so it stays an ablation.
- **Stage-2 NLI verifier** — deliberately not adopted: the ordered-sequence Stage-1
  verifier already meets the adversarial false-hit gate at ~0.01 ms, so no extra model
  is added to the hot path. Kept as an opt-in idea only if live traffic exposes misses.
- **Active learning for the judge** — not warranted at the current label budget.
- **Multi-host / distributed serving** — out of scope; project is local-first,
  single-host by design (DESIGN.md §4 non-goals).

---

## Possible extensions (graded by value / effort / principle-risk)

Ordered roughly by value-per-effort. "Principle risk" flags whether the extension
threatens local-first / zero-runtime-cost / no-overengineering.

### High value, low principle-risk

1. **Real Tier-B production traces.**
   *Adds:* the biggest external-validity win — replaces the generated Zipf corpus
   with named public agent/chat-trace datasets, so the headline duplication rate and
   savings are on real traffic, not synthesized. Directly closes the top threat in
   EVALUATION.md §7.
   *Effort:* medium (dataset sourcing, licensing, sanitization, an ingest adapter).
   *Principle risk:* none — stays offline/local.

2. **Live held-out BFCL run + live B0–B5 grid.**
   *Adds:* executes the preregistered 725-case test split and the already-implemented
   B0–B5 arms against a real provider, turning the offline arm-harness mechanism check
   into external-validity evidence. The manifest hash is committed; the live grid
   (and its provider-capacity / seed protocol) is the remaining gap (see
   EXECUTION_PLAN.md Steps 5–6).
   *Effort:* medium-high (provider cost/rate limits; multiple runs).
   *Principle risk:* none — evaluation is offline-provisioned; only target-model
   calls are paid.

3. **Sentence-transformer embeddings + real paraphrase value.**
   *Adds:* real semantic-cache value on true paraphrases (not just formatting
   variants). The code path exists (`embedder="st"`, unit-tested against a fake);
   this exercises it and measures the paraphrase hit-rate and its false-hit cost.
   *Effort:* low-medium (add the dependency, run, measure).
   *Principle risk:* low — CPU sentence-transformers stay local and zero-LLM-cost,
   but add model weight + first-load latency; keep it opt-in.

### Medium value, medium effort

4. **Real hosted/local model benchmarking.**
   *Adds:* replaces MockProvider placeholder costs with real dollar/latency figures;
   the local path is already zero-cost by design. This is what makes the cost-saved %
   a *dollar* claim instead of a shape claim.
   *Effort:* medium (run a real model once for Plane B; wire cost accounting).
   *Principle risk:* low for the local path; the hosted path is the one place a paid
   API is touched (offline-only, one-time, dev budget) — consistent with §7 M4.

5. **Prune-recommend A/B enforcement.**
   *Adds:* today prune is *recommend-only* (safe by design — replay cannot validate a
   prune, DESIGN.md §11.7). A live A/B with a task-success oracle would let prune
   policies graduate from shadow to enforcement with a measured task-success delta.
   *Effort:* medium (A/B harness + oracle).
   *Principle risk:* low if kept behind the shadow→A/B→enforce gate; do **not** allow
   silent hot-path mutation.

6. **Richer verifier (cross-encoder / NLI).** *(Not adopted for now: the Stage-1
   ordered-sequence verifier catches word-order pairs and mock false-hit is 0.0.)*
   *Adds:* possible hardening for subtler paraphrase traps on live traffic.
   *Effort:* medium (add a small NLI/cross-encoder, keep it CPU).
   *Principle risk:* medium — a cross-encoder per semantic hit adds latency and a
   model dependency on the hot path; must stay under the break-even budget and remain
   opt-in, or it violates zero-runtime-cost intent.

### Lower priority / higher principle-risk

7. **Learned router.**
   *Adds:* the router is currently heuristic + judge-gate; a learned difficulty
   classifier *might* lower the mis-route/quality-Δ cost. DESIGN.md §18 gates this on
   first *measuring the heuristic's mis-route ceiling* — do that before building it.
   *Effort:* medium-high (labels, training, calibration, mis-route reporting).
   *Principle risk:* medium — adds a model + label budget; justify only if the
   heuristic ceiling is shown to be the bottleneck.

8. **Distributed / multi-host serving.**
   *Adds:* horizontal scale.
   *Effort:* high.
   *Principle risk:* **high** — directly contradicts the local-first, single-host
   non-goal (DESIGN.md §4). Only pursue if the project's scope genuinely changes from
   "benchmark platform" to "production service."

---

## Decision guidance

If the goal is a stronger **BTP defense**, do #1 and #2 first — they add real-trace
and held-out external-validity evidence. #3 and #4 make the cache and cost claims
concrete. Everything from #5 onward trades against the zero-runtime-cost principle and
should wait for a *measured* need, exactly as the design intends. (`sweep`,
`prereg`, and Prometheus `/metrics` are already done.)
