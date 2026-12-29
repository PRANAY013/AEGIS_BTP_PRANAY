"""Small deterministic local tools for the simple tool-calling agent.

These tools are intentionally dependency-free and side-effect free (except
reading the clock) so they can be used in offline tests and live smoke runs.
"""
from __future__ import annotations

import ast
import json
import math
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable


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
