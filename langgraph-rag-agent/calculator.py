"""Safe arithmetic evaluation for the calculator tool.

The expression is parsed into a syntax tree and only whitelisted nodes are
evaluated, so model-generated input is never passed to Python's ``eval``.
"""

import ast
import math
import operator

MAX_EXPRESSION_LENGTH = 500
MAX_EXPONENT = 1000
MAX_INT_BITS = 10_000

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}


def evaluate_expression(expression: str) -> int | float:
    """Evaluate an arithmetic expression, raising ``ValueError`` if unsupported."""
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError("invalid syntax") from error
    return _evaluate(tree.body)


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp):
        return _evaluate_binary(node)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*[_evaluate(arg) for arg in node.args])
    raise ValueError("only numbers, + - * / // % **, and basic math functions are supported")


def _evaluate_binary(node: ast.BinOp) -> int | float:
    if isinstance(node.op, ast.BitXor):
        raise ValueError("use ** for powers, not ^")
    if type(node.op) not in _BINARY_OPERATORS:
        raise ValueError(f"operator {type(node.op).__name__} is not supported")

    left, right = _evaluate(node.left), _evaluate(node.right)
    # Python integers are unbounded, so 9**9**8 would hang the app without a limit.
    if isinstance(node.op, ast.Pow):
        if abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponents above {MAX_EXPONENT} are not supported")
        if isinstance(left, int) and left.bit_length() * abs(right) > MAX_INT_BITS:
            raise ValueError("the result is too large")

    result = _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(result, complex):
        raise ValueError("the result is not a real number")
    return result
