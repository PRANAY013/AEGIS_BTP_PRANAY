"""A small real tool-calling agent loop.

It uses ``Gateway.chat`` (so AEGIS cache/routing/trace decisions apply) and a
local deterministic tool registry. This is intentionally minimal: no framework,
no background planner, just a safe max-step tool loop.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .gateway import Gateway
from .schema import (
    KIND_LLM,
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Edge,
    Span,
    Trace,
    new_id,
)
from .store import TraceStore
from .tools import ToolSpec, default_tools, execute_tool, tool_schemas

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful assistant. Use tools when they help. "
    "When you call a tool, use the tool result before answering. "
    "When you have enough information, answer clearly and briefly."
)


@dataclass
class ToolAgentResult:
    trace_id: str
    answer: str
    messages: list[dict[str, Any]]
    tool_calls_made: int
    steps: int
    outcome: str
    final_response: Any = None


class ToolLoopAgent:
    def __init__(
        self,
        gateway: Gateway,
        store: TraceStore,
        *,
        tools: Optional[list[ToolSpec]] = None,
        agent_id: str = "tool-loop",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 6,
    ):
        self.gateway = gateway
        self.store = store
        self.tools = tools or default_tools()
        self.agent_id = agent_id
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, task: str, *, session_id: Optional[str] = None,
            trace_id: Optional[str] = None, metadata: Optional[dict] = None) -> ToolAgentResult:
        trace_id = trace_id or new_id("tr_")
        session_id = session_id or new_id("sess_")
        started = time.time()
        trace = Trace(
            trace_id=trace_id,
            session_id=session_id,
            agent_id=self.agent_id,
            started_at=started,
            task=task,
            meta=dict(metadata or {}),
        )
        self.store.add_trace(trace)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        prev_span_id: Optional[str] = None
        tool_calls_made = 0
        answer = ""
        outcome = OUTCOME_FAIL
        final_response = None

        for step in range(self.max_steps):
            result = self.gateway.chat(
                messages,
                trace_id=trace_id,
                session_id=session_id,
                agent_id=self.agent_id,
                parent_id=prev_span_id,
                tools=tool_schemas(self.tools),
                tool_choice="auto",
            )
            final_response = result.response
            llm_span_id = result.span_id
            if prev_span_id is not None:
                self.store.add_edge(Edge(trace_id, prev_span_id, llm_span_id))
            prev_span_id = llm_span_id

            assistant_message = dict(result.response.raw_message or {})
            if not assistant_message:
                assistant_message = {"role": "assistant", "content": result.response.text}
            # Normalise content key for providers that omit it.
            if "content" not in assistant_message:
                assistant_message["content"] = result.response.text
            messages.append(assistant_message)

            tool_calls = list(result.response.tool_calls or [])
            if not tool_calls:
                answer = result.response.text or ""
                outcome = OUTCOME_OK
                self._finalize(trace, outcome)
                return ToolAgentResult(
                    trace_id=trace_id,
                    answer=answer,
                    messages=messages,
                    tool_calls_made=tool_calls_made,
                    steps=step + 1,
                    outcome=outcome,
                    final_response=final_response,
                )

            for tc in tool_calls:
                tool_calls_made += 1
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                name = fn.get("name") or tc.get("name") or "unknown"
                arguments = fn.get("arguments", tc.get("arguments", {}))
                tool_call_id = tc.get("id") or new_id("toolcall_")
                output = execute_tool(self.tools, name, arguments)
                tool_span_id = new_id("sp_")
                self.store.add_span(Span(
                    span_id=tool_span_id,
                    trace_id=trace_id,
                    kind=KIND_TOOL,
                    parent_id=prev_span_id,
                    tool_name=name,
                    request_params={"tool_call_id": tool_call_id},
                    input={"name": name, "arguments": arguments},
                    output=output,
                    latency_ms=0.0,
                    ts=time.time(),
                ))
                if prev_span_id is not None:
                    self.store.add_edge(Edge(trace_id, prev_span_id, tool_span_id))
                prev_span_id = tool_span_id
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": name,
                    "content": output,
                })

        # Max steps exhausted without a final answer.
        answer = final_response.text if final_response else ""
        self._finalize(trace, OUTCOME_FAIL)
        return ToolAgentResult(
            trace_id=trace_id,
            answer=answer,
            messages=messages,
            tool_calls_made=tool_calls_made,
            steps=self.max_steps,
            outcome=OUTCOME_FAIL,
            final_response=final_response,
        )

    def _finalize(self, trace: Trace, outcome: str) -> None:
        spans = self.store.spans_for(trace.trace_id)
        trace.total_cost = sum(s.cost for s in spans)
        trace.total_latency_ms = sum(s.latency_ms for s in spans)
        trace.ended_at = time.time()
        trace.outcome = outcome
        self.store.add_trace(trace)
