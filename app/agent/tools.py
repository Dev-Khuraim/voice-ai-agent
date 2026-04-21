"""
LangGraph-compatible tools for the voice agent.

Tools are deliberately lightweight — each does one thing,
returns a plain string result that the LLM reads back to the user.
"""
import ast
import logging
import math
import operator
from datetime import datetime, timezone

import httpx
from langchain_core.tools import tool

from app.config import get_settings

logger = logging.getLogger(__name__)

# ── Calculator ────────────────────────────────────────────────────────────────

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_SAFE_NAMES = {
    "abs": abs, "round": round, "min": min, "max": max,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "pi": math.pi, "e": math.e,
}


def _safe_eval(node):
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator")
        return op(_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name not in _SAFE_NAMES:
            raise ValueError(f"Function not allowed: {func_name}")
        args = [_safe_eval(a) for a in node.args]
        return _SAFE_NAMES[func_name](*args)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]
        raise ValueError(f"Name not allowed: {node.id}")
    raise ValueError(f"Unsupported expression type: {type(node).__name__}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, sin, cos, log, pi, e."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {result}"
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


# ── Datetime ──────────────────────────────────────────────────────────────────

@tool
def get_current_datetime(timezone_name: str = "UTC") -> str:
    """Return the current date and time. Optionally specify a timezone name like 'UTC' or 'US/Eastern'."""
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(timezone_name)
        now = datetime.now(tz)
    except Exception:
        now = datetime.now(timezone.utc)
        timezone_name = "UTC"
    return now.strftime(f"%A, %B %-d %Y at %-I:%M %p {timezone_name}")


# ── Weather ───────────────────────────────────────────────────────────────────

@tool
def get_weather(location: str) -> str:
    """Get current weather for a city or location using the wttr.in free API."""
    try:
        url = f"https://wttr.in/{location}?format=3"
        resp = httpx.get(url, timeout=5, follow_redirects=True)
        if resp.status_code == 200:
            return resp.text.strip()
        return f"Could not fetch weather for '{location}'"
    except Exception as exc:
        return f"Weather lookup failed: {exc}"


# ── Web search ────────────────────────────────────────────────────────────────

@tool
def search_web(query: str) -> str:
    """Search the web for current information using Tavily. Use for recent events, facts, or anything outside training data."""
    s = get_settings()
    if not s.tavily_api_key:
        return "Web search unavailable (TAVILY_API_KEY not configured)."

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=s.tavily_api_key)
        results = client.search(query=query, max_results=3)
        snippets = []
        for r in results.get("results", []):
            snippets.append(f"• {r['title']}: {r['content'][:200]}")
        return "\n".join(snippets) if snippets else "No results found."
    except Exception as exc:
        return f"Search failed: {exc}"


def get_enabled_tools() -> list:
    s = get_settings()
    tools = [get_current_datetime, calculate]
    if s.enable_weather:
        tools.append(get_weather)
    if s.enable_web_search:
        tools.append(search_web)
    return tools
