"""Tests for agent tools — no LLM or external API calls."""
import pytest

from app.agent.tools import _safe_eval, calculate
import ast
import math


# ── _safe_eval unit tests ─────────────────────────────────────────────────────

def _eval(expr: str):
    return _safe_eval(ast.parse(expr, mode="eval").body)


def test_basic_arithmetic():
    assert _eval("2 + 3") == 5
    assert _eval("10 - 4") == 6
    assert _eval("3 * 7") == 21
    assert _eval("15 / 4") == 3.75


def test_power():
    assert _eval("2 ** 10") == 1024


def test_modulo():
    assert _eval("17 % 5") == 2


def test_floor_div():
    assert _eval("17 // 5") == 3


def test_unary_neg():
    assert _eval("-5") == -5


def test_nested_expr():
    assert _eval("(2 + 3) * 4") == 20


def test_safe_functions():
    assert _eval("sqrt(16)") == 4.0
    assert abs(_eval("sin(0)")) < 1e-10
    assert _eval("round(3.14159, 2)") == 3.14


def test_pi_constant():
    assert abs(_eval("pi") - math.pi) < 1e-10


def test_blocks_exec():
    with pytest.raises(ValueError):
        _eval("__import__('os')")


def test_blocks_unknown_name():
    with pytest.raises(ValueError, match="not allowed"):
        _eval("open('/etc/passwd')")


def test_blocks_unknown_function():
    with pytest.raises((ValueError, AttributeError)):
        _eval("eval('1+1')")


# ── calculate tool ────────────────────────────────────────────────────────────

def test_calculate_tool_returns_string():
    result = calculate.invoke({"expression": "2 + 2"})
    assert "4" in result


def test_calculate_tool_error_message():
    result = calculate.invoke({"expression": "1 / 0"})
    assert "Error" in result or "division" in result.lower()
