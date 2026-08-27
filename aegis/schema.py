"""Canonical trace / decision data model for AEGIS (M1 contract).

Every module reads and writes these types; they are the stable interface that
lets the gateway (M2), miner (M3), and eval suite (M4) interoperate. Bump
SCHEMA_VERSION on any breaking change so older traces can be detected on replay.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = 1

# --- Span kinds (nodes in the trajectory graph) ---
KIND_LLM = "llm"
KIND_TOOL = "tool"
KIND_PLAN = "plan"

# --- Trace outcomes ---
OUTCOME_OK = "ok"
OUTCOME_FAIL = "fail"

# --- Reliability flags (added by detectors/judge in a later enrichment pass) ---
FLAG_LOOP = "loop"
FLAG_HALLUCINATED_TOOL = "hallucinated_tool"
FLAG_SCHEMA_VIOLATION = "schema_violation"
FLAG_NO_TERMINATE = "no_terminate"
FLAG_LOW_QUALITY = "low_quality"
ALL_FLAGS = [
    FLAG_LOOP,
    FLAG_HALLUCINATED_TOOL,
    FLAG_SCHEMA_VIOLATION,
    FLAG_NO_TERMINATE,
    FLAG_LOW_QUALITY,
]

# --- Cache decision results ---
CACHE_EXACT_HIT = "exact_hit"
CACHE_SEMANTIC_HIT = "semantic_hit"
CACHE_MISS = "miss"

# --- Router routes ---
ROUTE_SMALL = "small"
ROUTE_LARGE = "large"

# --- Policy actions (M3 -> M2) ---
ACTION_CACHE_ELIGIBLE = "cache-eligible"
ACTION_DOWNROUTE = "downroute"
ACTION_PRUNE_RECOMMEND = "prune-recommend"
ACTION_RISK_FLAG = "risk-flag"
ACTION_ENRICH = "enrich"
ALL_ACTIONS = [
    ACTION_CACHE_ELIGIBLE,
    ACTION_DOWNROUTE,
    ACTION_PRUNE_RECOMMEND,
    ACTION_RISK_FLAG,
    ACTION_ENRICH,
]


def new_id(prefix: str = "") -> str:
    """Short unique id; prefix keeps ids human-readable in logs/db."""
    return f"{prefix}{uuid.uuid4().hex[:16]}"


@dataclass
class Span:
    """One step of an agent run: an LLM call, a tool call, or a plan step."""

    span_id: str
    trace_id: str
    kind: str  # KIND_LLM | KIND_TOOL | KIND_PLAN
    parent_id: Optional[str] = None
    model: Optional[str] = None
    tool_name: Optional[str] = None
    # cache / replay keys (populated for LLM spans)
    request_fingerprint: Optional[str] = None  # hash excluding model+seed (cross-model)
    exact_key: Optional[str] = None            # hash of the full normalized request
    embedding: Optional[list[float]] = None     # semantic vector (LLM spans)
    request_params: dict = field(default_factory=dict)  # model, temperature, ...
    input: Any = None
    output: Any = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    ts: float = field(default_factory=time.time)
    flags: list[str] = field(default_factory=list)

    def node_label(self) -> str:
        """Typed label used as the trajectory-graph node identity by M3."""
        if self.kind == KIND_TOOL:
            return f"tool:{self.tool_name or 'unknown'}"
        if self.kind == KIND_LLM:
            return f"llm:{self.model or 'unknown'}"
        return f"plan:{self.tool_name or 'step'}"


@dataclass
class Edge:
    """A transition between two spans (trajectory-graph edge)."""

    trace_id: str
    from_span: str
    to_span: str
    transition_type: str = "next"


@dataclass
class Trace:
    """A full agent run."""

    trace_id: str
    session_id: str
    agent_id: str
    schema_version: int = SCHEMA_VERSION
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    outcome: str = OUTCOME_OK
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    task: str = ""
    # `meta` may hold Tier-A ground-truth injection labels. These are HELD OUT
    # from the M3/M4 pipeline at mine/eval time (see DESIGN.md §7 M0, §11.1).
    meta: dict = field(default_factory=dict)


@dataclass
class Experience:
    """Validated trajectory fragment eligible for TPE retrieval."""

    experience_id: str
    trace_id: str
    fragment_ids: list[str] = field(default_factory=list)
    namespace: str = "default"
    toolset_fingerprint: Optional[str] = None
    state_signature: Optional[str] = None
    outcome: str = OUTCOME_OK
    oracle_version: Optional[str] = None
    admission_status: str = "pending"
    success_rate: float = 0.0
    support: int = 0
    redaction_version: Optional[str] = None
    expires_at: Optional[float] = None

@dataclass
class Lesson:
    """Deterministic, bounded procedural guidance derived from validated experience."""

    lesson_id: str
    kind: str
    template_version: str = "coach-v1"
    evidence_summary: dict = field(default_factory=dict)
    source_fragment_ids: list[str] = field(default_factory=list)
    rendered_hash: Optional[str] = None
    token_count: int = 0
    safety_status: str = "pending"

@dataclass
class Decision:
    """AEGIS's own decision metadata for one LLM request (per DESIGN.md §9.1)."""

    span_id: str
    trace_id: str
    cache_result: str = CACHE_MISS  # CACHE_EXACT_HIT | CACHE_SEMANTIC_HIT | CACHE_MISS
    similarity: float = 0.0
    verifier_pass: Optional[bool] = None
    route_chosen: str = ROUTE_LARGE
    policy_applied: Optional[str] = None
    shadow: bool = True
    fail_open: bool = False
    # TPE enrichment metadata
    enrichment_eligible: bool = False
    enrichment_applied: bool = False
    enrichment_policy_id: Optional[str] = None
    enrichment_lesson_id: Optional[str] = None
    enrichment_retrieval_scores: list[float] = field(default_factory=list)
    enrichment_added_tokens: int = 0
    enrichment_retrieval_latency_ms: float = 0.0
    enrichment_rejection_reason: Optional[str] = None
