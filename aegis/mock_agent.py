"""M0 — Mock ReAct-style agent.

Executes a :class:`~aegis.workload.Scenario` step-by-step, issuing every LLM call
through the M2 Gateway (so caching/routing decisions are exercised end to end)
and writing TOOL/PLAN spans + all trajectory edges itself. It also runs the
cheap, deterministic reliability detectors that the store's ``flags`` column
expects (loop, schema violation, non-termination) — the miner later reads those
flags, never the held-out ground-truth labels.

The agent depends only on the Gateway's ``chat(...) -> ChatResult`` contract
(DESIGN.md §7 M2); it uses ``result.span_id`` and the returned response's
cost/latency, nothing else, so it works against the real gateway or a fake.
"""
from __future__ import annotations

import hashlib
import json
import time

from .schema import (
    FLAG_LOOP,
    FLAG_NO_TERMINATE,
    FLAG_SCHEMA_VIOLATION,
    KIND_LLM,
    KIND_PLAN,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Edge,
    Span,
    Trace,
    new_id,
)

# per-step simulated latencies for local (non-LLM) work; cost is zero (no tokens)
_TOOL_LATENCY_MS = 50.0
_PLAN_LATENCY_MS = 5.0


def _tool_output(tool: str, args: dict) -> str:
    """Deterministic stub result so replays are byte-stable for the same args."""
    key = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return f"{tool}:{hashlib.sha1(key.encode()).hexdigest()[:8]}"


class MockAgent:
    """Deterministic agent that turns a Scenario into a stored Trace."""

    # Step budget. A run that blows past this without a terminal LLM step is a
    # non-termination failure (DESIGN.md §7 M0 injected failure modes).
    MAX_STEPS = 12

    def __init__(self, gateway, store, agent_id: str = "mock"):
        self.gateway = gateway
        self.store = store
        self.agent_id = agent_id

    def run(self, scenario, session_id: str | None = None) -> str:
        trace_id = new_id("tr_")
        session_id = session_id or new_id("sess_")
        started = time.time()
        # Copy the held-out ground-truth labels into meta (never read by M3/M4).
        trace = Trace(
            trace_id=trace_id,
            session_id=session_id,
            agent_id=self.agent_id,
            started_at=started,
            task=scenario.task,
            meta=dict(scenario.labels),
        )
        self.store.add_trace(trace)

        prev_sid: str | None = None
        prev_label: str | None = None      # node_label of the immediately prior span
        last_kind: str | None = None
        last_span: Span | None = None       # local (plan/tool) span object we may re-flag
        executed = 0
        truncated = False
        clock = started
        conversation: list[dict] = []

        for step in scenario.steps:
            if executed >= self.MAX_STEPS:
                truncated = True
                break
            clock += 1e-3  # strictly increasing ts -> stable ordering in the store
            stype = step.get("type")

            if stype == "plan":
                sid = new_id("sp_")
                span = Span(
                    span_id=sid, trace_id=trace_id, kind=KIND_PLAN,
                    parent_id=prev_sid, tool_name=step.get("name"),
                    input=step.get("name"), latency_ms=_PLAN_LATENCY_MS, ts=clock,
                )
                self.store.add_span(span)
                last_span, last_kind = span, KIND_PLAN
                label = span.node_label()

            elif stype == "tool":
                sid = new_id("sp_")
                tool = step.get("tool")
                args = step.get("args", {})
                flags: list[str] = []
                if not isinstance(args, dict):  # malformed args -> schema violation
                    flags.append(FLAG_SCHEMA_VIOLATION)
                    output = None
                else:
                    output = _tool_output(tool, args)
                span = Span(
                    span_id=sid, trace_id=trace_id, kind=KIND_TOOL,
                    parent_id=prev_sid, tool_name=tool, input=args,
                    output=output, flags=flags, latency_ms=_TOOL_LATENCY_MS, ts=clock,
                )
                label = span.node_label()
                # Loop: the same tool node repeated back-to-back is wasted work.
                if prev_label is not None and label == prev_label:
                    span.flags.append(FLAG_LOOP)
                self.store.add_span(span)
                last_span, last_kind = span, KIND_TOOL

            elif stype == "llm":
                prompt = step.get("prompt", "")
                supplied = step.get("messages")
                if isinstance(supplied, list) and supplied:
                    messages = [dict(m) for m in supplied if isinstance(m, dict)]
                else:
                    messages = list(conversation) + [{"role": "user", "content": prompt}]
                result = self.gateway.chat(
                    messages=messages,
                    trace_id=trace_id, session_id=session_id,
                    agent_id=self.agent_id, parent_id=prev_sid,
                )
                # Keep history for subsequent synthetic steps (real-trace steps
                # carry their own explicit prefix, so this is ignored there).
                assistant_msg: dict = {
                    "role": "assistant",
                    "content": getattr(result.response, "text", None),
                }
                tool_calls = getattr(result.response, "tool_calls", None)
                if tool_calls:
                    assistant_msg["tool_calls"] = list(tool_calls)
                conversation = messages + [assistant_msg]
                sid = result.span_id  # gateway already appended the llm span
                label = f"llm:{getattr(result.response, 'model', None) or 'unknown'}"
                last_span, last_kind = None, KIND_LLM

            else:
                continue  # unknown step type: skip without advancing the budget

            if prev_sid is not None:
                self.store.add_edge(Edge(trace_id, prev_sid, sid))
            prev_sid, prev_label = sid, label
            executed += 1

        # Non-termination: budget exhausted with no terminal LLM step.
        no_terminate = truncated and last_kind != KIND_LLM
        if no_terminate and last_span is not None:
            last_span.flags.append(FLAG_NO_TERMINATE)
            self.store.update_span_flags(last_span.span_id, last_span.flags)

        # Finalize: totals from the spans actually written; outcome from safety.
        spans = self.store.spans_for(trace_id)
        trace.total_cost = sum(s.cost for s in spans)
        trace.total_latency_ms = sum(s.latency_ms for s in spans)
        trace.ended_at = time.time()
        trace.outcome = OUTCOME_FAIL if no_terminate else OUTCOME_OK
        self.store.add_trace(trace)  # INSERT OR REPLACE -> finalize
        return trace_id


def run_workload(agent: MockAgent, scenarios) -> list[str]:
    """Run a batch of scenarios through one agent; returns the trace ids."""
    return [agent.run(s) for s in scenarios]
