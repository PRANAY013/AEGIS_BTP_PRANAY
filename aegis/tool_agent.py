"""A small real tool-calling agent loop.

It uses ``Gateway.chat`` (so AEGIS cache/routing/trace decisions apply) and a
local deterministic tool registry. This is intentionally minimal: no framework,
no background planner, just a safe max-step tool loop.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Optional

from .gateway import Gateway
from .schema import (
    KIND_TOOL,
    OUTCOME_FAIL,
    OUTCOME_OK,
    Edge,
    Span,
    Trace,
    new_id,
)
from .store import TraceStore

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


# ---------------------------------------------------------------------------
# Deterministic local tool registry (dependency-free)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _eval_math(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_FUNCS and isinstance(_ALLOWED_FUNCS[node.id], (int, float)):
            return _ALLOWED_FUNCS[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_math(node.left), _eval_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_math(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _ALLOWED_FUNCS.get(node.func.id)
        if not callable(func):
            raise ValueError(f"unknown function: {node.func.id}")
        args = [_eval_math(a) for a in node.args]
        return func(*args)
    raise ValueError("unsupported expression")


def calculator(args: dict[str, Any]) -> dict[str, Any]:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        raise ValueError("expression is required")
    value = _eval_math(ast.parse(expr, mode="eval"))
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expr, "value": value}


_FACTS = {
    "capital of france": "Paris",
    "capital of india": "New Delhi",
    "capital of japan": "Tokyo",
    "author of aegis btp": "Pranay Pandey",
    "aegis": "AEGIS is a local-first agent reliability and efficiency gateway.",
}


def lookup_fact(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args.get("query", "")).strip().lower()
    if not query:
        raise ValueError("query is required")
    for key, value in _FACTS.items():
        if key in query or query in key:
            return {"query": args.get("query", ""), "found": True, "fact": value}
    return {"query": args.get("query", ""), "found": False, "fact": None}


def utc_clock(args: dict[str, Any]) -> dict[str, Any]:
    fmt = str(args.get("format", "iso"))
    now = datetime.now(timezone.utc)
    if fmt == "date":
        value = now.strftime("%Y-%m-%d")
    elif fmt == "datetime":
        value = now.strftime("%Y-%m-%d %H:%M:%S UTC")
    else:
        value = now.isoformat().replace("+00:00", "Z")
    return {"format": fmt, "utc": value}


def default_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="calculator",
            description="Evaluate a basic math expression. Supports + - * / // % **, parentheses, and sqrt/log/exp/sin/cos/tan/abs/round/min/max.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. (2 + 3) * 4"},
                },
                "required": ["expression"],
            },
            handler=calculator,
        ),
        ToolSpec(
            name="lookup_fact",
            description="Look up a small built-in fact by keyword.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Fact to look up"},
                },
                "required": ["query"],
            },
            handler=lookup_fact,
        ),
        ToolSpec(
            name="utc_clock",
            description="Return the current UTC time.",
            parameters={
                "type": "object",
                "properties": {
                    "format": {"type": "string", "enum": ["iso", "date", "datetime"]},
                },
            },
            handler=utc_clock,
        ),
    ]


def tool_schemas(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [t.schema() for t in tools]


def execute_tool(tools: list[ToolSpec], name: str, arguments: Any) -> str:
    spec = next((t for t in tools if t.name == name), None)
    if spec is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"invalid JSON arguments: {exc}"})
    elif isinstance(arguments, dict):
        args = arguments
    elif arguments is None:
        args = {}
    else:
        return json.dumps({"error": f"unsupported arguments type: {type(arguments).__name__}"})
    try:
        result = spec.handler(args)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": str(exc), "tool": name})
    return json.dumps(result, ensure_ascii=True)
