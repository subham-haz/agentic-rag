"""
Safe Arithmetic Evaluator
===========================

Provides a SECURE way to evaluate mathematical expressions without using
Python's dangerous eval() or exec() functions.

Why not just use eval()?
    eval("2 + 3") works fine, but a malicious user could inject:
        eval("__import__('os').system('rm -rf /')")
    This would execute arbitrary system commands — a critical security vulnerability!

How this module works safely:
    1. Parse the expression string into an AST (Abstract Syntax Tree) using Python's
       built-in `ast` module. The AST represents the mathematical structure.
    2. Walk the AST recursively, only allowing SAFE operations:
       - Numbers (constants like 42, 3.14)
       - Binary operators: + - * / ** % //
       - Unary operators: - (negation)
    3. If ANY unsupported node is encountered (function calls, variable access,
       imports, etc.), raise a ValueError immediately.

This approach is called "allowlisting" — we explicitly list what IS allowed,
rather than trying to block what ISN'T (which always has gaps).

Example:
    evaluate_expression("12.5 * (3 + 4)")  ->  "87.5"
    evaluate_expression("2 ** 10")         ->  "1024.0"
    evaluate_expression("__import__('os')")  ->  "Error: could not evaluate..."

This module is pure Python with zero external dependencies.
"""

from __future__ import annotations

import ast
import operator as op

# ---------------------------------------------------------------------------
# Mapping from AST node types to Python operator functions
# ---------------------------------------------------------------------------
# Each entry maps a Python AST operator to the actual function that performs it.
# For example, ast.Add (the "+" operator in the AST) maps to operator.add (the
# function that adds two numbers).
# ---------------------------------------------------------------------------
_OPS = {
    ast.Add: op.add,          # +   (addition)
    ast.Sub: op.sub,          # -   (subtraction)
    ast.Mult: op.mul,         # *   (multiplication)
    ast.Div: op.truediv,      # /   (division, returns float)
    ast.Pow: op.pow,          # **  (exponentiation)
    ast.USub: op.neg,         # -x  (unary negation)
    ast.Mod: op.mod,          # %   (modulo / remainder)
    ast.FloorDiv: op.floordiv,  # //  (integer division)
}


def safe_eval(node: ast.AST) -> float:
    """
    Recursively evaluate an AST node, only allowing safe arithmetic operations.

    This function walks the AST tree and computes the result by only allowing:
        - Numeric constants (int, float)
        - Binary operations (+, -, *, /, **, %, //)
        - Unary operations (negation)

    Any other AST node type (function calls, attribute access, imports, etc.)
    raises a ValueError, making this safe against code injection.

    Args:
        node: An AST node from Python's ast.parse() function.

    Returns:
        float: The computed result of the arithmetic expression.

    Raises:
        ValueError: If the expression contains unsupported/unsafe operations.
    """
    # Base case: a number literal like 42 or 3.14
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    # Recursive case: a binary operation like "left + right" or "left * right"
    if isinstance(node, ast.BinOp):
        # Look up the operator function (e.g., ast.Add -> operator.add)
        # Recursively evaluate both sides, then apply the operator
        return _OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))

    # Recursive case: a unary operation like "-x" (negation)
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](safe_eval(node.operand))

    # Anything else is not allowed (function calls, imports, variable access, etc.)
    raise ValueError("Unsupported expression")


def evaluate_expression(expression: str) -> str:
    """
    Safely evaluate an arithmetic expression string and return the result.

    This is the public-facing API. It:
        1. Parses the expression string into an AST
        2. Evaluates it safely using safe_eval()
        3. Returns the result as a string, or an error message if evaluation fails

    Args:
        expression: A string containing a mathematical expression (e.g., "2 + 3 * 4").

    Returns:
        str: The result as a string (e.g., "14.0"), or an error message starting
             with "Error:" if the expression is invalid or unsafe.

    Examples:
        evaluate_expression("12.5 * (3 + 4)")   -> "87.5"
        evaluate_expression("2 ** 10")           -> "1024.0"
        evaluate_expression("__import__('os')")  -> "Error: could not evaluate..."
    """
    try:
        # ast.parse with mode="eval" parses a single expression (not statements)
        # .body extracts the expression node from the Module wrapper
        return str(safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as exc:
        return f"Error: could not evaluate '{expression}' ({exc})"
