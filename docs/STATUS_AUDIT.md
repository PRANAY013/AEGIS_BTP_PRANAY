# AEGIS — Status Audit (2026-12-29)

Evidence-based check against the original v2 plan
([docs/superpowers/specs/2026-12-28-aegis-design.md](superpowers/specs/2026-12-28-aegis-design.md)).
Every claim below is tied to a command, a file, or a measured result. No mock number
is treated as a real-world result.

## 1. Where we are in the plan

| Spec milestone | Status | Proof |
|---|---|---|
| **M1 · Gate-0 Correctness & Hygiene** | **Done** | `f092a75`, `998fa62`, `c0edc62`; 188 passed / 1 skipped offline (`pytest -o addopts=""`); `scripts/live_check.py` 6/6 on Groq before free-tier throttling; labelled oracle path + `--strict` fail-loud |
| **M2 · Dual Serving & Calibrated Scoring** | **Not started** | No `DualProvider`, no `[pricing]` config, no `cognitive_budget_ms`, no `/health` (404), no `/v1/models`, no NLI verifier, no temperature scaling / conformal abstention. Groq token prices are in `aegis/providers.py`, but that is pricing data, not dual serving or calibration. |
| **M3 · ATP + GER Closed Loop** | **Not started** | `aegis/predictor.py` and `aegis/experience.py` do not exist; `SCHEMA_VERSION = 1` (`aegis/schema.py`); no `ACTION_ENRICH`, no `cognitive_latency_ms`, no `<= 96`-token lesson compiler. |
| **M4 · Real-Benchmark Ablations & Paper** | **Smoke only** | BFCL v3 `simple` subset n=2, direct vs AEGIS, both 2/2; AEGIS repeat run 2 exact hits / 0 upstream calls. No ≥250-case test split, no ≥10-seed sweep on real benchmarks, no B0–B5 arms, no updated paper results. |

So the honest step is: **Gate-0 complete; live plumbing proven; v2 research pillars and
publication-grade evaluation still ahead.** The simple tool agent and BFCL v3 adapter are
working scaffolding for M4, not M4 itself.

## 2. What actually works (measured)

- **Offline correctness suite:** 188 passed, 1 skipped with `.env` present (hermetic
  env fixture in `tests/conftest.py`).
- **Offline synthetic benchmark:** `AEGIS_PROVIDER=mock ... aegis bench --n 300 --seed 42`
  reproduces the v1 shape: 93.41% cost saved, 0.9333 cache hit-rate, 0.2767 downroute
  quality Δ, 0.3333 adversarial false-hit, safety 1.0, 0/300 regressions. These are
  **MockProvider mechanism numbers**, not real efficiency claims; latency is explicitly
  `modeled: true` in `artifacts/kpis.json`.
- **Live Groq provider + gateway:** `scripts/live_check.py` passed 6/6 earlier (small,
  large, multi-turn, `tool_calls`, exact cache with tools, JSON mode).
- **Real tool-calling loop:** `scripts/tool_agent_live.py` passed — Groq called
  `calculator`, AEGIS recorded spans, answer `396` in 2 steps.
- **BFCL v3 direct vs AEGIS:** 2 `simple` cases, both 2/2. Gateway `/stats` confirmed
  the AEGIS arm truly used the proxy (2 requests → 2 `small_routes`), and a repeat
  run produced 2 exact hits, 0 upstream calls, `cost_saved > 0`.
- **Real Groq pricing:** official rates added for `openai/gpt-oss-20b` and
  `openai/gpt-oss-120b` in `aegis/providers.py`, so cost accounting for those two
  models is grounded.
- **Fail-loud integrity:** non-mock `quality_eval` without an oracle and
  `scripts/real_run.sh --strict` with an unreachable provider exit non-zero (verified
  on a Groq 429).

## 3. What is not working fine (with evidence)

1. **Groq free-tier 429s.** During this audit `scripts/live_check.py` dropped to 5/6
   (`large` model 429) and `scripts/real_run.sh --strict --oracle exact
   data/live_eval.jsonl` failed with `429 Too Many Requests`. `OpenAICompatibleProvider`
   has no bounded retry/backoff on 429, so transient throttling fails the whole run.
   `--strict` did the right thing (failed loud), but real benchmarks need backoff.
2. **Offline bench broke when `.env` configured a real provider (fixed in this commit).**
   `aegis bench` inherits `AEGIS_PROVIDER=openai` from `.env` and crashed in
   `_judge_eval`; forcing `AEGIS_PROVIDER=mock` still leaked
   `AEGIS_SMALL_MODEL=openai/gpt-oss-20b`, which silently zeroed
   `downroute_quality_delta` (0.0) because `MockProvider` only degrades `mock-small`.
   `cmd_bench` / `cmd_sweep` now pin `provider=mock`, `small_model=mock-small`,
   `large_model=mock-large`; regression test added in `tests/test_cli_bench.py`.
3. **Docs / artifact drift.** `docs/RESULTS.md` cites `n=300, seed=42` (93.41%) while
   the on-disk `artifacts/kpis.json` was `n=20, seed=1` (34.74%) before this audit
   (and gets rewritten by any `make bench`). `docs/ROADMAP.md` still says "137 tests"
   (now 188+1 skipped) and does not mention the live/BFCL paths. `Makefile` `gateway`
   target had `--config` in the wrong position (failed with `unrecognized arguments`).
   All of these are corrected or flagged in this commit.
4. **RQ3 quality targets still missed.** Latest grouped-split judge on the mock bench:
   `ECE = 0.1883` (target `< 0.05`), `kappa_student_gold = 1.0` with only 8 test
   groups — still a lexical diagnostic on planted `::DEGRADED`, not a real calibration
   result. Adversarial false-hit is still `0.3333` (target `< 0.05`) because the
   Stage-2 NLI verifier does not exist.
5. **No external validity yet.** Only 2 BFCL cases and 10 labelled `live_eval.jsonl`
   prompts have been run on Groq; no ≥250-case held-out BFCL test split, no multi-seed
   real runs, no B0–B5 ablation table, no real-trace false-hit labels.
6. **Missing v2 HTTP endpoints.** `GET /health` returns 404; `/v1/models` does not
   exist. `build_app` explicitly rejects `stream=True` (400), fine while no harness
   needs SSE.

## 4. Should we add Langfuse or another observation layer?

**No — not now.** Reasons grounded in the repo:

- AEGIS already *is* the observation layer: `TraceStore` (SQLite spans/edges/decisions),
  `GET /stats`, Prometheus `GET /metrics`, structured gateway logs, and the HTML
  dashboard (`dashboard/report.py`). `docs/REPORT.md` already positions Langfuse/
  Helicone as related work in the telemetry row, not as a missing AEGIS feature.
- Langfuse adds a server, database, API key, and SDK dependency on the hot path. That
  fights the governing principles: **local-first, zero-runtime-LLM, value-per-complexity**
  (DESIGN.md §5), and would duplicate data already stored in `aegis.sqlite`.
- The real observability gaps are smaller and local: (a) propagate `trace_id` /
  `session_id` / `agent_id` through `ToolLoopAgent` and the BFCL HTTP handler (the
  gateway accepts them today), (b) include `tool` spans in the HTTP decision response
  or a `/traces` read endpoint, (c) add a small CLI `aegis inspect --trace ID` to print
  the decision chain. Each is ~20–50 lines with zero new services.
- **When Langfuse would make sense:** only if AEGIS becomes a deployed service shared
  by multiple agents/people and needs a hosted UI + dataset/annotation workflow. Even
  then, export from `TraceStore` asynchronously rather than replacing it.

## 5. What can be simplified

- Keep `numpy`-only core and optional extras; do not add a framework dependency for
  `ToolLoopAgent` (~150 lines) or the BFCL adapter (~250 lines).
- `docs/RESULTS.md` mock tables can be marked explicitly as **legacy v1 reference** so
  nobody re-quotes 93% as a real saving.
- `requirements-dev.txt` already lists the extras; BFCL's conflicting pins stay in
  `benchmarks/bfcl/requirements.txt` + isolated `.venv`, never in the core env.
- `Makefile` now exposes the real commands (`make help`) and no longer has a broken
  `gateway` invocation.

## 6. Hypotheses for the next step (falsifiable)

| ID | Hypothesis | Test / null criterion |
|---|---|---|
| H1 | Bounded 429/5xx backoff in `OpenAICompatibleProvider` makes hosted Groq runs reliable without masking genuine outages. | `live_check.py` 6/6 across 3 consecutive runs; strict 429 still fails after bounded retries. |
| H2 | Temperature scaling on grouped-split `cal` brings judge `ECE < 0.05` without dropping κ. | Group-disjoint `test` (≥8 groups, ≥200 rows); falsified if ECE ≥ 0.05. |
| H3 | Stage-2 local NLI verifier cuts Tier-C adversarial false-hit from 0.3333 to `< 0.05` within ≤5 ms. | Existing 40 adversarial pairs + new minimal-pair set; falsified if ≥0.05 or break-even hit-rate rises above measured repetition. |
| H4 | Prefix-graph ATP features beat heuristic routing on BFCL multi-turn under the ≤15 ms budget. | BFCL multi-turn test split (n≥250), ≥10 seeds, paired cluster bootstrap + Holm; falsified if ≤0.01 AUROC gain or p95 >15 ms. |
| H5 | AEGIS caching/routing preserves BFCL accuracy while cutting cost on repeated/near-duplicate calls. | Direct vs AEGIS arms on same BFCL test split; non-inferiority on pass@1 + cost CI. |

**Recommended order:** H1 (unblocks all real runs) → H2/H3 (fixes documented RQ3
failures on the offline suite) → M2 dual serving + `/health` + `/v1/models` → M3 ATP/GER
→ M4 full BFCL ablations. Do not start M3 before H2/H3 are measured, or the cognitive
overhead budget cannot be attributed honestly.

## 7. Progress log

- **2026-12-29 — H1 complete.** `OpenAICompatibleProvider` now bounds retries on
  429/5xx/timeout (default 3, jittered exponential backoff, `Retry-After` capped,
  fail-loud after last attempt; 4xx other than 429 never retried). Config knobs +
  env overlays added. Evidence: offline suite green; `scripts/live_check.py` 6/6
  three consecutive times; strict live labelled bench completed on Groq despite
  repeated 429s (retried after 6s `Retry-After`). Next: H2/H3 (Step 2 in
  `docs/EXECUTION_PLAN.md`).
- **2026-12-30 — H2/H3 complete on the offline mock bench.** `HeuristicVerifier`
  now compares ordered token/number sequences and canonical tool-schema
  fingerprints, closing the word-order hole: adversarial false-hit `0.0` (was
  `0.3333`), safe formatting hits still pass, verifier p95 `0.010 ms`.
  `DistilledJudge` gained scalar temperature scaling + split conformal prediction
  sets; `_judge_eval` uses a 40/20/40 group-disjoint train/cal/test split and fits
  T on `cal`. Group-disjoint test ECE `0.0012` (raw `0.1940`), 8 test groups /
  398 rows, conformal coverage `1.0` at alpha `0.1`. This is still a mock
  mechanism check (lexical `::DEGRADED` signal), not real-model RQ3 evidence.
  Added model presets for easy GPT-OSS ↔ Qwen swapping (`AEGIS_MODEL_PRESET`,
  `--preset`, `make ... PRESET=qwen`) including tool agent and BFCL; verified
  live Qwen `live_check.py` 6/6 and `tool_agent_live.py` PASS. Next: M2 (Step 3).
