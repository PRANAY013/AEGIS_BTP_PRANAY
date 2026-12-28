# AEGIS Trajectory-Based Prompt Enrichment

## Master Design, Architecture, Research Positioning, and Evaluation Plan

**Status:** proposed AEGIS extension; not a claim about the current benchmark

**Purpose:** evolve AEGIS from a passive cache-and-route gateway into a conservative, experience-aware coaching layer that can reuse verified procedural lessons from prior agent trajectories.

---

## 1. Executive decision

The proposed capability is worthwhile, feasible on top of the existing AEGIS design, and substantially more aligned with AEGIS's stated graph-to-policy research question than the current cache-only path.

It must **not** be framed as “automatically improve any lousy prompt.” Prompt enrichment changes the provider input, so it can increase token cost, latency, prompt-injection exposure, schema breakage, and task error. The right first version is a **policy-gated, retrieval-backed coaching experiment**:

1. keep the current exact-cache path unchanged;
2. invoke enrichment only after a cache miss and only for approved route/task classes;
3. retrieve only completed, validated, provenance-safe historical trajectories;
4. compile them into a short, structured, non-authoritative hint with a strict token budget;
5. insert the hint in a clearly delimited AEGIS control channel, never as untrusted user content;
6. begin in shadow mode, then run a randomized live A/B experiment with a task-success oracle;
7. enforce only policies whose measured benefit exceeds their quality, safety, token, and latency cost.

This adds a new M2 action, `enrich`, and gives M3 a direct causal role: mined clusters/subpaths can nominate a request as one for which historical experience is useful. It does **not** replace caching, routing, or the existing deterministic replay plane.

---

## 2. Problem statement and terminology

### 2.1 Current AEGIS

Current AEGIS is an optimization proxy. It normalizes a request, checks an exact cache, optionally considers semantic similarity, selects a model route, records decision metadata, and forwards a miss to the provider. Its value proposition is avoiding redundant inference and making every decision observable.

This is deliberately passive on a miss: except for model selection, the provider receives the original request unchanged.

### 2.2 Proposed capability

**Trajectory-Based Prompt Enrichment (TPE)** uses prior completed agent executions as a local episodic/procedural memory. On an eligible cache miss, AEGIS retrieves comparable historical traces, extracts evidence-backed successful or failed action patterns, and presents a compact lesson to the agent before it chooses its next action.

The unit of reuse is not a previous final answer. It is a **procedural lesson** such as:

> Before attempting a write operation, inspect the target path and existing file. In 18 validated comparable runs, `read_file` preceded `write_file`; direct writes failed in 11/13 observed attempts. Treat this as guidance, verify the current state, and obey the task's tool/schema contract.

The model remains responsible for the task. The hint is evidence and guidance, not a command to blindly copy a prior trajectory.

### 2.3 Terms

| Term | Meaning in this design |
|---|---|
| **Trace** | A complete execution record: request, spans, tool calls/results, decisions, outcome, quality/safety labels, and provenance. |
| **Trajectory fragment** | A bounded contiguous subpath from a trace, e.g. `read_file ? parse ? write_file`. |
| **Experience** | A trace or fragment eligible for reuse because it passed an explicit validation policy. |
| **Lesson** | A structured, compact representation of observed procedural evidence, generated deterministically in v1. |
| **Enrichment** | Adding an AEGIS-owned lesson to an eligible provider request. |
| **Coach policy** | A policy that decides when to retrieve, what to retrieve, how much context to add, and whether to enforce or only shadow-log enrichment. |
| **Success oracle** | A task-specific, independent criterion for whether an execution succeeded; it is required for claims that enrichment improves quality. |

---

## 3. Why this is a meaningful AEGIS extension

### 3.1 From answer reuse to process reuse

| Current path | Trajectory-enrichment path |
|---|---|
| “Have we seen an equivalent request?” | “What validated prior procedure is relevant to this state?” |
| Reuse a final response | Reuse compact procedural evidence |
| On hit: bypass provider | On eligible miss: assist provider |
| Primary benefit: cost and latency | Primary benefit: task success/reliability; cost is a measured trade-off |
| Correctness comes from exact equivalence | Correctness cannot be assumed; it needs policy gates and live evaluation |

The proposed capability therefore belongs after a cache miss, not inside the cache implementation. It should never degrade the exact-cache guarantee.

### 3.2 Relationship to the existing research questions

The extension sharpens AEGIS RQ1:

> Can offline structure in validated past trajectories predict when a compact procedural lesson improves the success of a future agent run, relative to the same gateway with no lesson?

Suggested additional research question:

> **RQ4 — Trajectory coaching.** On held-out agent tasks, can policy-gated retrieval and deterministic compression of validated historical trajectories improve task success or reduce avoidable tool failures, at a measured token/latency cost and without increasing schema, safety, or prompt-injection failures?

This is more falsifiable than “experience improves reasoning.” It forces a comparison against no enrichment, generic dynamic few-shot examples, and retrieval without the AEGIS policy gate.

---

## 4. Research grounding and what each work contributes

No cited work proves that AEGIS enrichment will work for every agent, model, or task. Together, however, they establish that non-parametric reuse of experience, selective memory retrieval, reflection, and reusable procedural artifacts are practical research directions. They also motivate compact retrieval rather than dumping entire trajectories into a prompt.

| Work | Verified contribution | Direct inspiration for AEGIS | Important limit for AEGIS |
|---|---|---|---|
| [Retrieval-Augmented LLM Agents: Learning to Learn from Experience (Ferraz et al., 2026)](https://arxiv.org/abs/2603.18272) | Studies retrieval-augmented agents that use prior trajectories and analyzes storage/query/trajectory-selection choices; finds training and retrieval can improve generalization. | Treat trajectory selection as a first-class experimental variable; retrieve experiences, not only documents. | Its strongest results include fine-tuning/retrieval training; AEGIS v1 is training-free and cannot inherit those gains. |
| [ExpeL: LLM Agents Are Experiential Learners (Zhao et al., 2023)](https://arxiv.org/abs/2308.10144) | Collects experiences, extracts natural-language knowledge, and recalls insights plus past experiences at inference without parameter updates. | Separate experience collection from inference; store distilled insight as well as raw experience. | Uses an LLM to extract knowledge; AEGIS's default runtime must remain zero-internal-LLM. |
| [Reflexion (Shinn et al., 2023)](https://arxiv.org/abs/2303.11366) | Uses verbal feedback/reflections stored in episodic memory to improve later trials. | Record failure-aware lessons; require explicit feedback/success signals. | Reflections can be wrong or overly broad; AEGIS must store evidence and validate outcomes, not trust prose alone. |
| [Generative Agents (Park et al., 2023)](https://arxiv.org/abs/2304.03442) | Stores experiences, synthesizes reflections, and dynamically retrieves them to plan behavior; ablations show observation/planning/reflection matter in its domain. | Use relevance plus temporal/provenance signals; support a memory-to-reflection pipeline. | Its social simulation setting and evaluation do not establish reliability for tool-using production agents. |
| [Voyager (Wang et al., 2023)](https://arxiv.org/abs/2305.16291) | Builds a retrievable library of interpretable, compositional skills and reuses them in new environments. | Prefer reusable typed procedures over opaque raw transcripts; scope lessons by environment/tool contract. | Minecraft skill code is not equivalent to natural-language hints in arbitrary OpenAI-style agents. |
| [MemGPT (Packer et al., 2023)](https://arxiv.org/abs/2310.08560) | Uses hierarchical memory management to work within bounded context. | Make prompt budget and memory tiers explicit; do not treat context as free. | It focuses on context management, not causal proof that a retrieved lesson improves task success. |
| [Lost in the Middle (Liu et al., 2023)](https://arxiv.org/abs/2307.03172) | Shows that long-context models may use relevant information unreliably, especially when it appears in the middle of long prompts. | Use short, high-signal lessons placed in a stable prompt position; evaluate token budget. | The effect is model/task dependent; placement and budget must be measured per target model. |
| [RAG (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) | Establishes retrieval-conditioned generation for knowledge-intensive tasks. | Reuse retrieval, indexing, provenance, and ablation discipline. | Documents/facts differ from agent procedures; retrieval correctness alone does not make a suggested action safe. |

### 4.1 Positioning statement

AEGIS TPE is **not** a new foundation model, a replacement for RAG, or a claim to have invented memory-augmented agents. Its differentiating contribution should be:

> A local-first, policy-gated, trace-provenance-aware mechanism that converts validated agent trajectories into bounded procedural hints and measures the resulting quality–cost–safety trade-off end to end.

That positioning is credible because it combines current AEGIS strengths—trace schema, policy shadowing, fail-open behavior, deterministic accounting, adversarial evaluation—with a new output-changing intervention evaluated explicitly.

---

## 5. Design principles and non-goals

### 5.1 Required principles

1. **Preserve the exact-cache contract.** An exact hit returns before enrichment and remains independent of it.
2. **No unconditional mutation.** Enrichment is off by default and must be enabled per route/task class.
3. **Fail closed for enrichment.** If retrieval, validation, template rendering, or sanitization fails, omit the hint and forward the original request. “Fail-open” means no AEGIS-caused request failure; it does not mean send unsafe/unvalidated context.
4. **Evidence before prose.** Every hint includes a machine-readable provenance bundle; v1 creates prose through deterministic templates rather than an AEGIS LLM call.
5. **Bounded context.** Enrichment has a hard token/character budget and a measured latency budget.
6. **Least authority.** A hint advises; it does not silently change tool arguments, decoding parameters, permissions, or policy enforcement.
7. **Task-local trust.** Do not transfer an experience across incompatible tool registries, system-prompt families, tenants, or data-security domains.
8. **Shadow before enforcement.** Measure “would enrich” eligibility and counterfactual cost before live intervention.
9. **Independent evaluation.** An enrichment model cannot grade its own success. The task-success oracle and quality labels must be held out from the retrieval/indexing path.

### 5.2 Non-goals for v1

- No raw chain-of-thought storage or injection.
- No autonomous prompt rewriting, tool-call rewriting, or action execution.
- No cross-tenant memory retrieval.
- No LLM summarizer in the hot path.
- No claim that enriched prompts are safe merely because retrieved traces succeeded before.
- No semantic-enrichment result on synthetic/mock-only tasks presented as real-agent reliability evidence.

---

## 6. Where it plugs into the current AEGIS architecture

### 6.0 Integration baseline and repository assumptions

This proposal is intentionally an extension of the AEGIS interfaces described in the current repository documentation, not a second gateway. The relevant current seams are:

| Existing seam | Current responsibility | TPE integration requirement |
|---|---|---|
| `aegis.gateway.Gateway.chat(...)` | Normalizes a chat request, applies cache/router/policy decisions, calls the provider, and returns `ChatResult`. | Add an optional `enrichment_context` input and an `EnrichmentDecision` result before `provider.complete(...)`; do not change exact-cache semantics. |
| `aegis.store.TraceStore` and `schema.{Trace,Span,Edge,Decision}` | Persist completed spans, edges, and AEGIS decisions. | Persist an append-only enrichment decision plus session/parent-span linkage and eventual outcome attachment. |
| `aegis.policy.PolicyEngine` | Applies cache/route/prune policy artifacts, shadow by default. | Recognize a narrow `action="enrich"`; it can only emit a lesson or a shadow decision, never modify tool arguments. |
| `aegis.miner` | Mines interpretable subpaths/fingerprints and compares the learned ablation. | Mine candidate enrich conditions from training traces; it must not use test outcomes to create a policy. |
| `aegis.providers.*` | Sends the provider-compatible request. | Use an adapter capability check to decide whether an AEGIS guidance message is allowed; otherwise emit an out-of-band coach event only. |

The repository could not be fetched live during this review, so these names are based on the provided API/architecture documents and must be checked against the checked-out source before coding. The first implementation task is a short interface audit—not an assumption that every current provider supports a system/developer-message insertion point.

### 6.1 Module changes

| Current module | New responsibility |
|---|---|
| **M1 Trace Store** | Persist trace provenance, validation outcome, tool-registry fingerprint, trajectory-fragment summaries, lesson evidence, and enrichment decisions. |
| **M2 AgentGate** | Add an `EnrichmentGate` after cache miss and before the provider; render a bounded AEGIS-owned control message only when a policy permits it. |
| **M3 TraceGraph Miner** | Mine recurring successful/failed subpaths and emit `enrich` policies with confidence, scope, expected effect, and evidence thresholds. |
| **M4 Eval Suite** | Add live outcome evaluation, enrichment-ablation experiments, token/latency overhead, schema breakage, retrieval precision, and unsafe-intervention rate. |
| **M5 Dashboard** | Show enrichment eligibility, acceptance, provenance, cost overhead, success delta, negative cases, and policy promotion status. |

### 6.2 Runtime decision order

```mermaid
flowchart TD
    A["Incoming OpenAI-style request"] --> N["Normalize full request and scope"]
    N --> X{"Exact cache hit?"}
    X -->|"yes"| XC["Return exact cached response; trace decision"]
    X -->|"no"| S{"Semantic cache enabled and verifier passes?"}
    S -->|"yes"| SC["Return semantic response; trace decision"]
    S -->|"no"| P["PolicyEngine evaluates cache-miss context"]
    P --> E{"Enrichment policy eligible?"}
    E -->|"no"| R["Router selects model"]
    E -->|"yes"| Q["Retrieve validated trajectory fragments"]
    Q --> V{"Scope, provenance, quality, risk and budget gates pass?"}
    V -->|"no"| R
    V -->|"yes"| H["Deterministic lesson compiler + sanitizer"]
    H --> I["Insert bounded AEGIS guidance message"]
    I --> R
    R --> L["Provider call"]
    L --> T["Store trace, decision, enrichment and outcome"]
    T --> M["Offline miner / evaluator"]
    M --> P
```

### 6.3 Why this placement matters

- It keeps caching and coaching semantically distinct.
- A request that can be safely bypassed is not charged extra enrichment tokens.
- The policy engine has access to cache result, route, request scope, tool fingerprint, and the partial trajectory state **only if the application supplies it or AEGIS maintains it by `trace_id`/`session_id`**.
- The provider receives either the original request or an explicitly instrumented enriched request; both can be compared fairly.

### 6.4 Live-state requirement (a critical missing assumption)

Historical trajectory mining alone cannot tell AEGIS what step an agent is currently executing. The present gateway API is request-oriented: `Gateway.chat(..., trace_id, session_id, parent_id, ...)` sees a call but does not necessarily see tool results or agent state between calls. TPE therefore supports two explicit integration modes:

1. **Request-level coach (v1):** enrich only from the normalized incoming request plus static scope (`agent_id`, toolset, response format). This is feasible through the current gateway and is the correct first prototype.
2. **Step-level coach (v2):** an agent integration writes tool spans/results to `TraceStore` before the next model call and supplies `trace_id` plus `parent_id`. `SessionStateResolver` reconstructs a bounded live prefix from those spans. Only this mode may issue lessons such as “before the next write, inspect current state.”

If neither condition holds, AEGIS must abstain. It must not infer a live trajectory phase from loose prompt similarity.

---

## 7. Detailed component architecture

### 7.1 New package layout

```text
aegis/
  enrichment.py        # EnrichmentGate orchestration; no provider-side generation
  experience_store.py  # trace/fragment eligibility, local ANN/index interface
  lessons.py           # typed Lesson + deterministic templates + sanitization
  provenance.py        # scope/fingerprint/tenant and content-trust checks
  outcome.py           # oracle adapters and delayed outcome attachment
  schema.py            # extensions to Trace / Span / Decision
  policy.py            # new action=enrich and CoachPolicy conditions
  miner.py             # enrich-policy mining from validated subpaths/clusters
  eval_enrichment.py   # live A/B and offline diagnostics
```

These can initially be small modules. The core remains local CPU: hashing or sentence embeddings, ANN/brute retrieval, string/token normalization, small numeric confidence calculations, and deterministic templates.

### 7.2 Experience admission pipeline (offline / asynchronous)

Only high-quality experiences enter the retrieval index.

```mermaid
flowchart LR
    C["Completed trace"] --> O["Attach independent outcome"]
    O --> G{"Admission gates"}
    G -->|"pass"| F["Extract typed fragments"]
    G -->|"fail / unknown"| Z["Keep trace for observability; exclude from coaching"]
    F --> D["Deduplicate and redact"]
    D --> E["Embed/index fragment + evidence stats"]
    E --> I["Experience index"]
```

**Admission gates, all required in v1:**

1. terminal trace and known outcome;
2. task-success oracle passed, or human-validated success;
3. no policy/security/schema violation;
4. no unresolved provider/tool error;
5. compatible `agent_id`, tool-registry fingerprint, system-prompt family, schema version, tenant/namespace, and data classification;
6. PII/secret redaction completed;
7. no `untrusted_external_text` in fields that could become a lesson;
8. trace is not currently under a rollback/quarantine marker.

Negative traces are useful but need a separate type: they can support a **risk warning** only when the failure cause is independently confirmed. They must never be presented as a procedural instruction.

### 7.3 Fragment representation

Do not retrieve raw whole traces by default. Store bounded, typed fragments.

```json
{
  "fragment_id": "xf_...",
  "trace_id": "tr_...",
  "namespace": "tenant:agent:toolset:v3",
  "task_signature": "sha256:...",
  "state_signature": "sha256:...",
  "toolset_fingerprint": "sha256:...",
  "start_span_id": "sp_...",
  "end_span_id": "sp_...",
  "action_sequence": ["tool:read_file", "tool:parse_json", "tool:write_file"],
  "preconditions": ["target_exists:unknown"],
  "outcome": "success",
  "oracle_version": "task_oracle:v2",
  "evidence": {"support": 18, "attempts": 23, "success_rate": 0.913},
  "embedding": "local-vector-reference",
  "redaction_version": "v1",
  "created_at": "..."
}
```

`task_signature` represents the normalized task/request class. `state_signature` represents relevant current state, such as tool availability, file/path context, schema/output mode, or phase of the agent trajectory. In v1, signatures can be deterministic hashes plus lexical feature vectors; later versions may use local sentence embeddings behind the existing optional `embedder="st"` path.

### 7.4 Retrieval

Retrieval is constrained nearest-neighbor search, not unconstrained “find something similar.”

1. Filter first by hard scope compatibility: namespace, tenant, agent family, toolset fingerprint, schema/output mode, data classification, and source status.
2. Retrieve top `K_raw` candidates by task/state similarity.
3. Rerank by a local score:

`score = 0.45 task_similarity + 0.25 state_similarity + 0.15 empirical_success + 0.10 support_confidence + 0.05 recency`

4. Apply diversity selection: do not return multiple copies of the same trace or identical action sequence.
5. Reject if the best candidate does not exceed `min_similarity`, support count, success-rate, or margin-over-runner-up requirements.

The numeric weights are initial defaults, not research results. Tune them on a dev split only; freeze them before held-out evaluation.

### 7.5 Lesson compiler

V1 should be deterministic and templated. That preserves AEGIS's zero-runtime-internal-LLM principle and makes every injected token auditable.

**Input:** selected fragment(s), current request scope, policy limits.

**Output:** a typed `Lesson`, optionally rendered as a provider message.

```json
{
  "lesson_id": "ls_...",
  "kind": "successful_sequence",
  "claim": "Inspect relevant existing state before modifying it.",
  "recommended_sequence": ["read_file", "parse_json", "write_file"],
  "evidence": {"support": 18, "attempts": 23, "success_rate": 0.913},
  "constraints": ["verify current state", "do not reuse prior tool arguments", "follow current schema"],
  "source_fragment_ids": ["xf_...", "xf_..."],
  "token_budget": 96,
  "template_version": "coach-v1"
}
```

**Required rendering rules:**

- no raw user, tool, or provider text in the rendered lesson;
- no secrets, paths, IDs, query values, credentials, or copied tool arguments;
- no instruction to override system/developer/user policies;
- modal language: “consider”, “verify”, “historically associated with”; not “must”; 
- state that the current task is authoritative and the agent must validate applicability;
- include only typed tool names and aggregate evidence;
- stop at `max_enrichment_tokens` (initial default: 96) and drop lower-priority fields first.

### 7.6 Provider insertion contract

The safest interface is an explicit AEGIS-controlled guidance field supported by an application integration adapter. It is **not** inherently safe to call a prompt message "hidden": most model APIs provide no cryptographic trust boundary between a system/developer message and text that later appears in the context. The application must know that enrichment is enabled, and the trace must record the exact rendered-hash, message role, placement, and adapter capability used.

For a generic OpenAI-style gateway, insert a distinct AEGIS message only if the target provider and application contract allow it. It should be placed after the application’s fixed system/developer policy and before user content. If the target API does not support that role or the application signs/validates an exact prompt layout, emit an out-of-band `coach_recommendation` event instead; do not mutate the request.

```text
[Application system/developer policy — unchanged]

[AEGIS operational guidance — bounded, trusted, non-authoritative]
Historical evidence for a comparable completed task suggests:
- Consider: read_file -> parse_json -> write_file.
- Evidence: 18 successful / 23 validated comparable traces.
- Verify the current state and follow this request's tools, schema, and instructions.

[Original application/user messages — byte-for-byte unchanged]
```

The integration must be opt-in because some agents require exact prompt layouts, signed prompt templates, tool schemas, or output formats. The adapter must reject enrichment for structured-output routes unless a contract test proves that the added message preserves the required output. This is particularly important because the documented gateway currently exposes only a limited OpenAI-shaped subset and does not support streaming.

### 7.7 New policy type

```json
{
  "policy_id": "coach_read_before_write_v1",
  "scope": {
    "agent_id": "coding-agent",
    "toolset_fingerprint": "sha256:...",
    "route": "coding",
    "namespace": "tenant-a"
  },
  "condition": {
    "cache_result": "miss",
    "state_pattern": ["tool:write_file"],
    "min_support": 12,
    "min_success_rate": 0.90,
    "min_retrieval_similarity": 0.86,
    "max_enrichment_tokens": 96
  },
  "action": "enrich",
  "expected_effect": {
    "metric": "tool_failure_rate",
    "direction": "decrease"
  },
  "confidence": 0.74,
  "mode": "shadow",
  "kill_switch": true,
  "evidence_ref": "policy-evidence/coach_read_before_write_v1.json"
}
```

This extends the existing `Policy` action set with `enrich`. It must not overload `cache-eligible`, `downroute`, or `prune-recommend`.

---

## 8. Safety, security, and privacy model

Trajectory enrichment makes AEGIS an input-modifying middleware. That requires stronger controls than caching.

| Risk | Failure mode | Required mitigation |
|---|---|---|
| Retrieval mismatch | Similar wording but incompatible task/state leads to bad advice. | Hard scope filters; state/tool fingerprints; high threshold and margin; human-reviewed initial policies; A/B evaluation. |
| Prompt injection replay | A prior trace/tool output contains malicious instructions that are reintroduced later. | Never render raw historical text; use typed fields only; sanitize; trust-label sources; block untrusted text. |
| Cross-tenant leakage | One user’s trace influences another user’s run. | Namespace isolation is mandatory; default-deny cross-tenant retrieval; encrypted/redacted storage. |
| Secret/PII leakage | Hints copy paths, tokens, IDs, or content from stored traces. | Redact before admission; templates use aggregate evidence and tool types only; audit tests. |
| Schema/tool breakage | Added message changes strict agent behavior or structured output. | Per-route opt-in; schema compatibility gate; out-of-band adapter; test with structured/tool outputs. |
| Context bloat | Too many examples increase cost and distract the model. | One compact lesson; hard budget; placement tests; measure net token and latency delta. |
| Feedback loop | A bad enriched output is later stored and reinforces itself. | Record enrichment provenance; exclude enriched traces from the index by default; promote only after independent outcome validation. |
| Stale experience | Prior procedure becomes wrong after tools/data change. | Tool/schema/prompt-version fingerprints, TTL, policy expiry, recency weighting, kill switch. |
| Overconfident claims | Frequency is mistaken for correctness. | Report support, success rate, uncertainty; use non-authoritative language; require oracle evidence. |

### 8.1 Fail-open versus fail-closed

- **Gateway availability:** fail open to the original provider request if the enrichment subsystem fails.
- **Enrichment eligibility:** fail closed—do not add a lesson when any safety or evidence gate is uncertain.
- **Provider failure:** return the documented upstream failure; enrichment cannot rescue an unavailable provider.

### 8.2 Stored-data retention

Add configuration for `experience_retention_days`, redaction version, allowed namespaces, and raw-payload retention. Default storage should preserve fingerprints, typed action sequences, outcome labels, and aggregated lesson evidence; raw text should be retained only if explicitly configured and authorized.

### 8.3 Causality and poisoned experience

An observed sequence is not proof that it caused success. “`read_file` occurred before `write_file` in 18 successful runs” may reflect task type, agent version, or a hidden environment condition rather than a universally useful rule. The lesson compiler must describe observation, never necessity, unless a controlled intervention has established the effect. For example, render “historically associated with success; verify applicability,” not “the successful path requires.”

An attacker or a faulty agent can also create misleading *typed* traces without injecting raw text. Admission therefore needs more than sanitization: only traces from approved agent versions and trusted environments may contribute, success outcomes must come from an independent oracle, and anomalous policy-support spikes must be quarantined. Human review is required for the first enforced policy in every new namespace/toolset.

---

## 9. Cost and latency economics

Enrichment should not be sold as a cost reducer. It is a selective reliability investment.

For one request:

`net_cost_delta = retrieval_cpu_cost + added_input_tokens * input_price + changed_output_tokens * output_price + downstream_retry_cost_delta`

`net_latency_delta = retrieval_latency + added_prefill_latency + changed_generation_latency + avoided_retry_latency`

The intervention is worthwhile only if its measured task-success benefit and avoided failure/retry cost justify this delta for the target route.

### 9.1 Budget defaults for a pilot

| Parameter | Pilot default | Reason |
|---|---:|---|
| Raw candidates | 20 | Allows filtered retrieval without large context. |
| Reranked fragments | 3 | Evidence aggregation, not few-shot transcript dumping. |
| Rendered lessons | 1 | Avoid contradictory advice. |
| Max added tokens | 96 | Small enough to make overhead measurable and bounded. |
| Minimum support | 12 traces | Avoid a one-off anecdote. |
| Minimum observed success | 0.90 | Conservative initial gate. |
| Minimum retrieval similarity | tune on dev split | Model/domain-dependent; never choose from test data. |
| Policy TTL | 30 days or toolset change | Prevent stale procedural transfer. |

The number `96` is a starting engineering budget. It must be ablated at 0, 32, 64, 96, and 160 tokens. The literature on long-context behavior supports keeping evidence compact and well-positioned; it does not establish a universal ideal budget.

---

## 10. Evaluation plan: what would count as proof

### 10.1 Separate what deterministic replay can and cannot show

| Evaluation | Can replay do it? | Required evidence |
|---|---|---|
| Enrichment eligibility, retrieval latency, token overhead | Yes | Recorded requests/index and deterministic templates. |
| Prompt/schema integrity | Partly | Contract tests plus provider integration tests. |
| Cache/router accounting | Yes | Current Plane A method. |
| Task-success improvement | No | New generations with independent task oracle or human labels. |
| Tool-failure reduction | No | Live execution/environment outcome. |
| Semantic/safety regression | No | Labeled adversarial tasks and live A/B. |
| Generalization to real agents | No | Held-out real traces/workloads and target models. |

### 10.2 Corpus requirements

The current synthetic M0 workloads are appropriate for a mechanism test only. The primary study needs:

1. public, licensed, or clean-room real agent trajectories;
2. task inputs, tool/action spans, tool outcomes, final outcomes, and versioned tool schemas;
3. a task-success oracle or a human-labeled held-out subset;
4. PII/provenance review;
5. chronological or environment-separated train/dev/test partitions.

Plain conversation JSONL is sufficient only for prompt-level experience retrieval. It is not sufficient to validate tool-trajectory coaching or graph-mined subpaths.

**Index isolation rule:** for every evaluation request at time `t`, the retrieval index may contain only admission-approved traces completed before `t` in the training partition. It may not contain the request’s own prior attempt, a duplicate produced from the same benchmark item, another experimental arm’s output, or any trace whose outcome uses the test label. Reset or version the index at split boundaries and record its snapshot hash in every result artifact. This is necessary because experience retrieval can otherwise leak the answer/procedure from evaluation into the context and inflate success.

### 10.3 Experimental arms

All arms use the same provider, decoding configuration, workload, cache policy, and budget reporting.

| Arm | Purpose |
|---|---|
| A0: no enrichment | Primary control: current cache/router gateway. |
| A1: random lesson | Detect whether any added text/attention helps rather than retrieval quality. |
| A2: nearest raw trajectory excerpt | Tests raw few-shot/trajectory retrieval; token-matched. |
| A3: retrieved deterministic lesson, no M3 policy | Tests retrieval+compression alone. |
| A4: M3 policy-gated deterministic lesson | Proposed AEGIS method. |
| A5: oracle-relevant lesson (analysis only) | Upper-bound diagnostic; never a production baseline. |

Primary comparison: **A4 vs A0**. Important mechanism comparisons: A4 vs A3 (value of graph policy), A3 vs A2 (value of compression), and A3/A4 vs A1 (value of relevant experience rather than extra tokens).

`A1` must be a token-matched deterministic template constructed from a compatible but non-retrieved action vocabulary; it must not insert arbitrary raw historical content. Randomization occurs at the session/task level before any provider call, with all arms reading the same frozen, time-valid index snapshot.

### 10.4 Primary and secondary outcomes

**Pre-register one primary outcome per domain:** task success rate or task success score.

Secondary outcomes:

- tool failure/breakage rate;
- completion/termination rate;
- structured-output/schema-validity rate;
- retry count;
- input tokens, output tokens, provider cost, estimated compute cost;
- end-to-end p50/p95 latency;
- enrichment eligibility, retrieval precision, abstention rate;
- adverse-intervention rate: enriched runs that fail when matched controls succeed;
- prompt-injection/sensitive-data leakage test pass rate.

Report per-request paired deltas, bootstrap confidence intervals, effect size, and correction across the pre-declared outcome family. Use at least 10 workload/model seeds where randomization exists. Freeze retrieval thresholds, template version, lesson budget, and policy conditions on a dev split.

### 10.5 Promotion gate

A coach policy may move from `shadow` to `canary` only if a held-out A/B test satisfies all gates:

1. primary success delta CI lower bound is greater than 0;
2. no statistically/materially meaningful increase in schema/tool/safety failure;
3. added cost/latency stays below the declared route budget, or is justified by reduced retries;
4. zero cross-namespace retrievals and zero unredacted-data incidents;
5. retrieval provenance coverage and abstention behavior meet target thresholds;
6. results replicate across seeds and at least one non-mock model or real environment.

`enforce` should mean only “inject for this narrow scope,” never global prompt mutation.

---

## 11. Implementation roadmap

### Phase 0 — Contract and threat model

- Add `action="enrich"` to policy schema, but keep it non-enforcing.
- Define trace admission fields, namespace isolation, redaction, toolset/system-prompt fingerprints, and outcome-oracle interface.
- Add unit/property tests proving raw historical text cannot enter rendered lessons.

### Phase 1 — Shadow retrieval and observability

- Build fragment extraction and local index from only validated traces.
- On eligible misses, retrieve and record `would_enrich`, selected fragment IDs, score breakdown, expected token overhead, and rejection reason.
- Do not modify requests.
- Dashboard: coverage, abstention, candidate age, support distribution, and retrieval scope failures.

### Phase 2 — Deterministic lesson rendering in a controlled mock/task environment

- Implement templates for `successful_sequence`, `risk_warning`, and `schema_reminder`.
- Add static prompt-integrity tests and adversarial prompt-injection fixtures.
- Run a token-budget/placement study.

### Phase 3 — Canary A/B on a real agent with an oracle

- Enable an opt-in route for a small percentage of eligible requests.
- Randomize at trace/session level; preserve original request for control.
- Compare A0–A4 arms and publish negative cases.

### Phase 4 — M3 policy utility test

- Mine candidate coach policies from training traces.
- Evaluate policy-gated vs retrieval-only enrichment on held-out traces.
- Keep Node2Vec/learned miner as an ablation until it beats interpretable policy mining on downstream utility.

### Phase 5 — Optional offline distillation

Only after the deterministic-template version proves useful, consider an offline/one-time LLM or human-assisted lesson distillation pipeline. Store a reviewed structured lesson artifact; do not introduce a generative summarizer into the hot path without a measured reason.

---

## 12. API, configuration, and trace specification

### 12.1 Configuration

```toml
[enrichment]
enabled = false
mode = "shadow"                    # off | shadow | canary | enforce
namespaces = ["default"]
max_enrichment_tokens = 96
min_support = 12
min_success_rate = 0.90
min_similarity = 0.86
max_fragment_age_days = 30
allow_raw_trace_text = false
require_toolset_match = true
require_schema_match = true
exclude_previously_enriched_traces = true
template_version = "coach-v1"
token_counter = "provider_or_conservative_estimate"
```

### 12.2 Gateway metadata

Add an `aegis.enrichment` block to responses and decision logs:

```json
{
  "eligible": true,
  "mode": "shadow",
  "applied": false,
  "reason": "shadow_mode",
  "policy_id": "coach_read_before_write_v1",
  "retrieved": 3,
  "lesson_id": "ls_...",
  "added_input_tokens": 74,
  "retrieval_latency_ms": 3.1,
  "source_age_days_p50": 4.0,
  "provenance_status": "validated"
}
```

The public API should not expose source trace contents or identifiers to untrusted clients. Use opaque lesson IDs and restrict detailed provenance to secure internal logs.

### 12.3 Schema additions

```text
Experience { experience_id, trace_id, fragment_ids[], namespace, toolset_fingerprint,
             state_signature, outcome, oracle_version, admission_status,
             success_rate, support, redaction_version, expires_at }

Lesson     { lesson_id, kind, template_version, evidence_summary,
             source_fragment_ids[], rendered_hash, token_count, safety_status }

Decision   { ...existing fields, enrichment_eligible, enrichment_applied,
             enrichment_policy_id, lesson_id, retrieval_scores, added_tokens,
             retrieval_latency_ms, enrichment_rejection_reason }
```

---

## 13. Feasibility assessment

### Technically feasible now

The existing AEGIS architecture already has most prerequisites:

- normalized request fingerprints and local embeddings/ANN;
- SQLite trace and decision persistence;
- graph/subpath miner and typed policy artifacts;
- a gateway insertion point before provider calls;
- shadow policies, kill switches, failure telemetry, deterministic replay, and HTML reporting;
- optional local sentence-transformer embeddings and local-model provider path.

V1 can remain local CPU and numpy-first. A deterministic template compiler avoids an additional runtime LLM. The only material new requirement is **reliable outcome data**; without it, AEGIS cannot decide which experiences are worth transferring or prove enrichment quality.

### The hard part is evaluation, not indexing

Retrieval and templating are straightforward to implement. The difficult work is obtaining valid real agent traces, versioned tool/environment context, a success oracle, redaction, and a fair A/B evaluation. This should be presented as the central experimental investment, not as a minor final benchmark step.

---

## 14. Final recommendation

Build this as **AEGIS Coach** or **Trajectory-Based Prompt Enrichment**, but keep it a carefully bounded extension rather than a vague “agent intelligence” layer.

The first publishable/capstone-quality claim should be:

> On a held-out, outcome-labeled agent workload, AEGIS's policy-gated retrieval of validated trajectory fragments and deterministic bounded lessons changes task success and tool-failure rates by a measured amount relative to the same cache/router gateway without enrichment, while explicitly reporting token, latency, schema, security, and adverse-intervention costs.

That claim is specific, falsifiable, and aligned with both the current AEGIS design and the research evidence. If the result is negative, it still answers an important question: whether trace similarity can support reliable procedural transfer under a tight local-runtime budget.

---

## References

1. Ferraz, T. P., Deffayet, R., Nikoulina, V., Déjean, H., & Clinchant, S. (2026). *Retrieval-Augmented LLM Agents: Learning to Learn from Experience.* [arXiv:2603.18272](https://arxiv.org/abs/2603.18272).
2. Zhao, A., Huang, D., Xu, Q., Lin, M., Liu, Y.-J., & Huang, G. (2023). *ExpeL: LLM Agents Are Experiential Learners.* [arXiv:2308.10144](https://arxiv.org/abs/2308.10144).
3. Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., & Yao, S. (2023). *Reflexion: Language Agents with Verbal Reinforcement Learning.* [arXiv:2303.11366](https://arxiv.org/abs/2303.11366).
4. Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* [arXiv:2304.03442](https://arxiv.org/abs/2304.03442).
5. Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. (2023). *Voyager: An Open-Ended Embodied Agent with Large Language Models.* [arXiv:2305.16291](https://arxiv.org/abs/2305.16291).
6. Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). *MemGPT: Towards LLMs as Operating Systems.* [arXiv:2310.08560](https://arxiv.org/abs/2310.08560).
7. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023). *Lost in the Middle: How Language Models Use Long Contexts.* [arXiv:2307.03172](https://arxiv.org/abs/2307.03172).
8. Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
