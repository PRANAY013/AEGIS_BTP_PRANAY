# AEGIS v2 — Execution Plan (from `docs/STATUS_AUDIT.md`)

Scope: close the v2 research milestones in dependency order. Each step has a
measurable gate; a step is only checked off when its gate passes on the repo.

## Step 1 · H1 — Bounded retry/backoff for real providers  ✅ DONE (2026-12-29)
- [x] `OpenAICompatibleProvider`: retry only on 429 / 5xx / timeout, bounded
      (`max_retries=3`), exponential backoff with jitter, `Retry-After` honored
      and capped; fail loud after the last attempt (original exception raised).
- [x] No retry on other 4xx (400/401/403).
- [x] Config knobs: `[provider] provider_max_retries`, `provider_retry_backoff_s`,
      `provider_retry_max_s` + env overlays.
- [x] Tests: retry-then-success, bounded failure, no-retry on 400, timeout retry,
      `Retry-After` cap, config wiring.
- Gate: ✅ offline suite passes; `scripts/live_check.py` 6/6 on 3 consecutive
  runs; `scripts/real_run.sh --strict --oracle exact data/live_eval.jsonl`
  completed (observed `HTTP 429` retries with 6.00s `Retry-After` wait, then
  success, no silent fallback).

## Step 2 · H2/H3 — Fix measured RQ3 failures
- [ ] **2a** `HeuristicVerifier`: word-order/sequence check, negation scope,
      numeric order, tool-schema fingerprint. Zero new deps.
- [ ] **2b** `DistilledJudge`: temperature scaling fit on group-disjoint `cal`;
      split conformal abstention; report ECE on group-disjoint `test`.
- [ ] **2c** Opt-in Stage-2 local NLI verifier only if 2a leaves false-hit ≥ 0.05
      or break-even latency regresses.
- Gate: adversarial false-hit < 0.05; judge ECE < 0.05 on group-disjoint test
  (≥8 groups); verifier p95 ≤ 5 ms on CPU.

## Step 3 · M2 — Dual serving + measured overhead
- [ ] `DualProvider` (`small_provider`/`large_provider`, bases), nested
      `[pricing]` config, `cognitive_budget_ms`.
- [ ] Measure per-stage `cognitive_latency_ms` in `Decision`; replace hardcoded
      `HIT_OVERHEAD_MS = 5.0` in `eval_plane_a.py`.
- [ ] `GET /health` (non-blocking probe), `GET /v1/models` (`aegis-auto`, small,
      large).
- Gate: p95 control-plane overhead ≤ 15 ms on CPU.

## Step 4 · M3 — ATP + GER closed loop
- [ ] Schema v2 migration (SQLite WAL): Span/Edge/Decision fields from spec §7;
      `ACTION_ENRICH` shadow-only.
- [ ] `aegis/predictor.py`: WL/dynamic/embedding prefix featurizer + multi-head
      logistic ATP (≤ 1–2 ms).
- [ ] `aegis/experience.py`: partitioned `ExperienceStore`, contrastive branch
      divergence, deterministic ≤96-token `LessonCompiler`; cache keys computed
      on pre-enrichment messages.
- Gate: zero temporal / task-ID / enrichment leakage in automated audit tests;
  end-to-end p95 ≤ 15 ms.

## Step 5 · M4 — Real benchmark split + baselines
- [ ] Expand BFCL v3 adapter to multi-turn categories; group-disjoint
      train/cal/test (n_test ≥ 250); commit `prereg_sha256` before final test.
- [ ] B0 vanilla and B1 AEGIS-v1 with ≥ 10 seeds; decide provider capacity
      (throttled hosted vs. small local model) before the full grid.
- Gate: reproducible scripts + artifact provenance.

## Step 6 · M4 — Full ablation + paper artifacts
- [ ] B2 placebo, B3 flat RAG, B4 GER, B5 full cognitive AEGIS.
- [ ] Paired trace-clustered bootstrap + Holm–Bonferroni; Pareto plots; rewrite
      `docs/RESULTS.md` and `artifacts/kpis.json` with real numbers.
- Gate: complete tables/CI + reproducible scripts.

## Explicitly deferred
Langfuse/telemetry servers, agent frameworks, SWE-bench Docker, prefix-GRU,
SSE streaming, distributed serving. Optional small local `aegis inspect --trace ID`
only if debugging real traces becomes painful.

## Documentation sync rule
Whenever a gate passes, update `docs/STATUS_AUDIT.md` (evidence table) and this
checklist in the same commit.
