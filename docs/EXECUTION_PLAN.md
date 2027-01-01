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

## Step 2 · H2/H3 — Fix measured RQ3 failures  ✅ DONE (2026-12-30)
- [x] **2a** `HeuristicVerifier`: ordered token/number sequence check (word order,
      numeric order), negation, tool-schema fingerprint. Zero new deps.
- [x] **2b** `DistilledJudge`: temperature scaling fit on group-disjoint `cal`;
      split conformal abstention; report ECE on group-disjoint `test`.
      `judge_eval` now uses a deterministic 40/20/40 group-disjoint split.
- [x] **2c** Stage-2 NLI verifier not needed: Stage-1 false-hit is 0.0 (< 0.05)
      at p95 0.010 ms (far below the 5 ms budget), so keep the stack local/numpy.
- Gate: ✅ adversarial false-hit `0.0` (< 0.05); judge ECE `0.0012` post-scaling
  (raw `0.1940`) on group-disjoint test (8 test groups, 398 rows); verifier p95
  `0.010 ms`. **Disclosure:** this is still the offline mock bench (`::DEGRADED`
  lexical signal), a mechanism check, not real-model RQ3 evidence.
- Bonus: named model presets (`AEGIS_MODEL_PRESET=gpt-oss|qwen`, CLI `--preset`,
  `make ... PRESET=qwen`) for live scripts + tool agent + BFCL; Qwen preset sets
  `reasoning_effort=none` (needed for reliable forced tool calls on Groq).

## Step 3 · M2 — Dual serving + measured overhead  ✅ DONE (2026-12-30)
- [x] `DualProvider` (`small_provider`/`large_provider`, bases), nested
      `[pricing]` config, `cognitive_budget_ms`.
- [x] Per-stage `cognitive_latency_ms` measured in `Decision` (persisted via
      additive SQLite migration); hardcoded `HIT_OVERHEAD_MS` removed —
      `eval` replays each span's measured overhead (median/timed-embed
      fallbacks only for legacy spans with no recorded decision).
- [x] `GET /health` (bounded 1s `/models` probe per backend, no generation),
      `GET /v1/models` (`aegis-auto`, small, large; deduped when equal).
- Gate: ✅ p95 control-plane overhead `0.113 ms` (300-request Tier-B gateway
  run; budget 15 ms, 0 overruns). Live dual smoke on Groq (small
  `gpt-oss-20b` → easy prompt, large `qwen3.8-27b` → budget-forced) passed;
  `/health` reported both backends reachable + listed.
- Caveat: `reasoning_effort` is global per config (Qwen preset sets `"none"`);
  mixed-family dual serving must leave it empty — GPT-OSS rejects `"none"`
  with HTTP 400 (verified live). Per-route effort is a possible refinement.

## Step 4 · M3 — ATP + GER closed loop  ✅ DONE (2026-12-30)
- [x] Schema v2 migration (SQLite WAL): Span/Edge/Decision fields from spec §7;
      `ACTION_ENRICH` shadow-only.
- [x] `aegis/predictor.py`: WL/dynamic/embedding prefix featurizer + multi-head
      logistic ATP (≤ 1–2 ms).
- [x] `aegis/experience.py`: partitioned `ExperienceStore`, contrastive branch
      divergence, deterministic ≤96-token `LessonCompiler`. Cache identity is
      lesson-isolated in enforce mode (lookup+store on the enriched key) while
      the recorded span fingerprint stays on pre-enrichment messages; shadow
      mode keeps pre-enrichment keys.
- [x] Deterministic agent promotion/quarantine (`aegis/policy.py`):
      Wilson-LCB trust tiers from completed traces. Poor agents (clean-success
      rate < 0.5 over ≥5 traces, or any security flag) are quarantined to
      probation — large-model only, semantic cache downgraded to exact, no
      down-routing, no GER coaching, GER admission blocked. Consistently clean
      agents (≥8 traces, Wilson LCB ≥ 0.65) are promoted to trusted and keep
      full privileges. Tier is causal (prior completed traces only), exposed in
      `ChatResult.agent_tier`, metrics, and the HTTP `aegis` payload.
- Gate: ✅ zero temporal / task-ID / enrichment leakage in automated audit
  tests (`leakage_audit` ok on all three invariants); end-to-end p95 ≤ 15 ms
  (gateway cognitive p95 ≈ `0.45–0.5 ms`, ATP predict p95 ≈ `0.08 ms` on the
  300-trace Tier-B mock run; wall-clock budget overruns are load-sensitive and
  the end-to-end test allows ≤5% tail instead of asserting exact zero).
  **Caveats, measured not hidden:** mock ATP calibration is weak — ECE_test
  `0.069` (the `atp-fit` CLI's strict 0.05 threshold is *not* met and it exits
  non-zero; conformal coverage `0.883` vs 0.90 nominal at α=0.1); GER admitted
  25 traces and produced **4 distinct lessons** (7 per-ingest upsert returns;
  the other 275 traces hit the 25/agent anti-Sybil cap because the mock
  workload is a single agent). All of this is the offline mock mechanism check,
  not real-model ATP/GER evidence (Step 5/6).

## Step 4b · Post-consolidation hardening + regression pass  ✅ DONE (2026-12-31)
- [x] Aggressive module consolidation **31 → 19 files** (18 modules + `__init__.py`);
      deleted all compatibility shims and the stale `dashboard/` package; updated
      tests and docs to canonical imports. Layout decision documented in
      `docs/ARCHITECTURE.md` / `docs/STATUS_AUDIT.md` (`real_bench.py` stays a
      separate CLI-level pipeline; `render_report` stays in `metrics.py`).
- [x] Fixed and regression-tested all remaining audit findings (GER-enforced
      cache scope, persisted-artifact recompile + lesson token cap + aligned IDs,
      `load_policies` parsing, semantic-cache TTL/LRU/per-scope bounds, explicit
      `cache_mode="off"` protection, lazy/reused embeddings, memoized GER
      embeddings, geometric ANN buffer, trace-store index, bounded latency ring
      buffer, full HTTP body cap, test-only alias/wrapper cleanup, de-flaked
      wall-clock assertions).
- [x] Docs/counts/changelog refreshed; bench deterministic KPIs unchanged
      (93.4146% / 0.9333 / false-hit 0.0 / judge ECE 0.00117725).
- Gate: ✅ offline suite green at that checkpoint (now 292 passed / 1 skipped), compileall clean, bench
  deterministic non-timing diffs = 0.

## Step 5 · M4 — Real benchmark split + baselines
- [x] Expand BFCL v3 adapter to multi-turn categories; group-disjoint
      train/cal/test (n_test ≥ 250); commit `prereg_sha256` before final test.
      — `aegis_bfcl.py` accepts comma-separated categories and BFCL collection
      names, supports `--from-prereg --split` on generate/evaluate, and has an
      offline `prereg` command. Committed `benchmarks/bfcl/prereg_bfcl_v3.json`
      (1800 cases across 8 Python non-live categories: `simple`, `parallel`,
      `multiple`, `parallel_multiple`, `multi_turn_base`,
      `multi_turn_miss_func`, `multi_turn_miss_param`, `multi_turn_long_context`;
      splits 690/385/725; `prereg_sha256 =
      1cfe9e2b5a60c58b5f59dc2c85510afc926b93afd459cb6f6032a979d45f351e`).
      **Scope/exclusions:** excludes `irrelevance`, `java`, `javascript`, and all
      `live_*` categories (Python non-live function calling only). Splits target
      ~40/20/40 **by group count**, not case count, so case fractions can skew
      (e.g. `multi_turn_miss_func` 61/46/93 = ~30.5%/23%/46.5%); report per-category
      counts.
- [x] Harden BFCL adapter and cover offline: manifest schema/hash/partition
      verification; `prereg --force` overwrite refusal; resolve
      `BFCL_PROJECT_ROOT` before any `bfcl_eval` import; generate/evaluate
      `--preset` + model-ID mapping validation; Qwen `reasoning_effort="none"`
      parity for direct and AEGIS; sanitized slugs; stale result quarantine;
      `--limit`/`--from-prereg` conflict rejection; exact split-ID scoring
      (reject extra/merged or missing IDs; continue other categories on one
      failure); machine-readable `aegis_score_summary.json`. Covered by
      group-disjoint/regeneration, manifest tamper, CLI overwrite/category/conflict,
      split-exact evaluation, path-isolation, preset/handler-parity tests in
      `tests/test_bfcl_adapter.py`.
- [ ] Run the committed test split (725 cases) for B0 direct and B1 AEGIS-v1
      with **multiple seeds** (see protocol gap below); decide provider capacity
      (throttled hosted vs. small local model) before the full grid. Provider capacity is the gating
      external dependency; use `--from-prereg benchmarks/bfcl/prereg_bfcl_v3.json
      --split test`. **Protocol gap:** the manifest `seed` (42) is only the split
      seed; `generate` currently has no per-run sampling `--seed` flag
      (`--temperature` defaults to 0.001), so "≥10 seeds" must be implemented
      (e.g. per-run temperature/seed policy) without changing the fixed manifest
      hash and recorded honestly before claiming multi-seed evidence.
- Gate: reproducible scripts + artifact provenance. (Live run not yet executed;
  offline adapter/hardening gate passes.)

### Step 5 runbook (ready to execute when provider capacity is available)
1. Configure `.env`/`aegis.toml` for the target backend (repo `.env` already has
   Groq `AEGIS_PROVIDER=openai`, `AEGIS_BASE_URL=https://api.groq.com/openai/v1`,
   `AEGIS_API_KEY`, `AEGIS_SMALL_MODEL=openai/gpt-oss-20b`,
   `AEGIS_LARGE_MODEL=openai/gpt-oss-120b`; never print keys). Start the gateway
   in one terminal:
   `python3 -m aegis.cli --config aegis.toml gateway --host 127.0.0.1 --port 8080`
   and verify `curl -s http://127.0.0.1:8080/health`.
2. Register/inspect BFCL IDs in the isolated venv:
   `benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py register
   --model openai/gpt-oss-120b` (or `--preset qwen`) → prints
   `groq-openai-gpt-oss-120b-direct-FC` and `groq-openai-gpt-oss-120b-aegis-FC`.
   Direct uses `GROQ_*`/`AEGIS_BASE_URL`/`AEGIS_API_KEY`; AEGIS uses only
   `AEGIS_BFCL_BASE_URL=http://127.0.0.1:8080/v1` (plus optional
   `AEGIS_GATEWAY_API_KEY`) so it cannot bypass the gateway.
3. Use a separate absolute `BFCL_PROJECT_ROOT` per arm/seed (e.g.
   `"$PWD/artifacts/bfcl/test_gptoss_direct"` / `"..._aegis"`). Generate with
   `benchmarks/bfcl/.venv/bin/python benchmarks/bfcl/aegis_bfcl.py generate
   --model <registered-id> --from-prereg benchmarks/bfcl/prereg_bfcl_v3.json
   --split test --allow-overwrite` (stale result files for affected categories
   are quarantined automatically; `--limit` cannot be combined with
   `--from-prereg`).
4. Score with `... evaluate --model <registered-id> --from-prereg
   benchmarks/bfcl/prereg_bfcl_v3.json --split test`; inspect
   `$BFCL_PROJECT_ROOT/score/<model>/aegis_score_summary.json` for manifest
   hash, model/API model, split, seed, expected/scored counts, and per-category
   accuracy/errors. Record provenance with the manifest's `prereg_sha256`,
   model, split, temperature, and counts in artifacts; if a category is missing,
   rerun it rather than scoring merged rows.
5. Do not rewrite the manifest/hash (the adapter validates it and refuses
   overwrite without `--force`) or touch the test split for tuning; tune only on
   `train`/`cal`.

## Step 6 · M4 — Full ablation + paper artifacts
- [x] Implement B0–B5 arms and offline harness:
      - **B0** baseline: `default_cache_mode="off"`, `router="large_only"`,
        `context_mode="none"`, no policy enforcement (fresh store).
      - **B1** cache + heuristic router, no context, policy enforced.
      - **B2** `router="atp_conformal"`, `context_mode="placebo"`,
        `context_enforce=True` (deterministic fixed 96-word non-retrieved block).
      - **B3** same router, `context_mode="flat_rag"` (redacted raw trajectory
        excerpts, cosine top-k, isolation/redaction, `flat_rag_path`).
      - **B4** same router, `context_mode="ger"` (GER lessons, `experience_path`).
      - **B5** B4 plus `ger_risk_gate=True`: enrich only when calibrated ATP
        prediction `conformal_set_fail` contains `1`; abstain fail-closed if
        predictor missing/uncalibrated.
      Config fields: `context_mode`, `context_enforce` (ORed with legacy
      `ger_enforce`), `ger_risk_gate`, `flat_rag_path`, `context_token_budget`;
      presets in `aegis.config.ARM_PRESETS` / `apply_arm_preset`. Defaults remain
      pre-Step-6 (`context_mode="ger"`, `context_enforce=False`,
      `ger_risk_gate=False`). `real_bench.run_arm_bench` (CLI `real_bench --arms
      B0,...,B5`) builds policies/ATP/GER/flat-RAG artifacts from one baseline
      trace store and runs each arm on a fresh store with per-arm KPI JSON +
      HTML report; offline tests in `tests/test_ablation_arms.py`. **Caveat:**
      offline arm harness artifacts are mechanism checks (trained from the same
      offline trace set); for live BFCL use only `train`/`cal` artifacts, never
      the held-out test split.
- [ ] Run the live B0–B5 grid on held-out data; compute paired trace-clustered
      bootstrap CIs + Holm–Bonferroni across arms/KPIs; Pareto plots; rewrite
      `docs/RESULTS.md` and `artifacts/kpis.json` with real numbers.
- Gate: complete tables/CI + reproducible scripts. (Offline synthetic headline
  numbers stay labelled MockProvider mechanism results until this gate passes;
  arms B2–B5 are implemented and offline-tested, but live arm results remain.)

## Explicitly deferred
Langfuse/telemetry servers, agent frameworks, SWE-bench Docker, prefix-GRU,
SSE streaming, distributed serving. Optional small local `aegis inspect --trace ID`
only if debugging real traces becomes painful.

## Documentation sync rule
Whenever a gate passes, update `docs/STATUS_AUDIT.md` (evidence table) and this
checklist in the same commit.
