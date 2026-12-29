import pytest

from calculator import evaluate_expression
from tools import calculator


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("45 * 10 / 2", 225.0), ("-(2 + 3) ** 2", -25), ("sqrt(16) + max(1, 2)", 6.0), ("17 % 5", 2)],
)
def test_evaluates_arithmetic(expression, expected):
    assert evaluate_expression(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "9**9**8",  # Hung the app when the tool used eval.
        "2 ^ 3",  # Python XOR: eval returned 1 instead of 8.
        "().__class__",
        "__import__('os')",
        "(lambda: 1)()",
        "'a' * 5",
        "True + 1",
        "(-8) ** 0.5",
        "1 +",
        "1" * 501,
    ],
)
def test_rejects_unsupported_input(expression):
    with pytest.raises(ValueError):
        evaluate_expression(expression)


def test_tool_reports_errors_as_text():
    assert calculator.invoke({"expression": "1 / 0"}) == "Error calculating expression: division by zero"
