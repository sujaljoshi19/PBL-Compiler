"""
pattern_detector.py — Phase 3: Matrix-multiplication pattern detection.

Given a loop-nest tree, determines whether it matches the canonical
triple-nested matrix-multiply pattern:

    for i:
      for j:
        for k:
          C[i][j] += A[i][k] * B[k][j]
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from pycparser import c_ast

from loop_analyzer import LoopNode
from utils import (
    is_assignment, is_binary_op, is_array_ref, is_id, get_id_name,
    ast_to_source,
)


# ───────────────────────────────────────────
#  Result type
# ───────────────────────────────────────────

@dataclass
class PatternInfo:
    """Describes a detected computation pattern."""
    pattern_type: str                   # e.g. "matrix_multiplication"
    loop_vars: list[str]                # [i, j, k]
    arrays: dict[str, str]             # {"A": ..., "B": ..., "C": ...}
    outer_loops: list[LoopNode]         # [loop_i, loop_j]
    inner_loop: LoopNode                # loop_k
    root_loop: LoopNode                 # topmost loop node


# ───────────────────────────────────────────
#  Helpers for AST fragment inspection
# ───────────────────────────────────────────

def _extract_2d_index(node: c_ast.Node) -> tuple[str, str, str] | None:
    """
    If *node* is ``X[a][b]``, return ``("X", "a", "b")``.

    In the AST, ``X[a][b]`` is encoded as:
        ArrayRef(ArrayRef(ID("X"), ID("a")), ID("b"))
    i.e. the outer ArrayRef subscript is ``b`` (column) and the inner
    ArrayRef subscript is ``a`` (row).
    """
    if not is_array_ref(node):
        return None
    outer = node                       # X[a][b]
    inner = outer.name                 # X[a]
    col = outer.subscript              # b
    if not is_array_ref(inner):
        return None
    row = inner.subscript              # a
    base = inner.name                  # X

    base_name = get_id_name(base)
    row_name = get_id_name(row)
    col_name = get_id_name(col)

    if base_name and row_name and col_name:
        return (base_name, row_name, col_name)
    return None


def _match_mul_add_body(
    stmt: c_ast.Node,
    loop_vars: list[str],
) -> Optional[dict]:
    """
    Try to match *stmt* against the pattern:

        C[i][j] += A[i][k] * B[k][j]

    or the equivalent:

        C[i][j] = C[i][j] + A[i][k] * B[k][j]

    Returns a dict ``{"A": name, "B": name, "C": name}`` on success,
    or ``None`` on failure.
    """
    if not is_assignment(stmt):
        return None

    i_var, j_var, k_var = loop_vars

    # ── LHS: must be C[i][j] ──
    lhs_info = _extract_2d_index(stmt.lvalue)
    if lhs_info is None:
        return None
    c_name, li, lj = lhs_info
    if li != i_var or lj != j_var:
        return None

    # ── Handle += ──
    if stmt.op == "+=":
        rhs = stmt.rvalue
    elif stmt.op == "=":
        # C[i][j] = C[i][j] + expr  →  treat as +=
        rhs = stmt.rvalue
        if is_binary_op(rhs) and rhs.op == "+":
            # Check that one side is C[i][j]
            left_info = _extract_2d_index(rhs.left)
            if left_info and left_info == (c_name, i_var, j_var):
                rhs = rhs.right
            else:
                right_info = _extract_2d_index(rhs.right)
                if right_info and right_info == (c_name, i_var, j_var):
                    rhs = rhs.left
                else:
                    return None
        else:
            return None
    else:
        return None

    # ── RHS: must be A[i][k] * B[k][j] (in either order) ──
    if not is_binary_op(rhs) or rhs.op != "*":
        return None

    left_info = _extract_2d_index(rhs.left)
    right_info = _extract_2d_index(rhs.right)
    if left_info is None or right_info is None:
        return None

    # Try both orderings: A[i][k]*B[k][j]  or  B[k][j]*A[i][k]
    a_name: str | None = None
    b_name: str | None = None

    lname, lr, lc = left_info
    rname, rr, rc = right_info

    if lr == i_var and lc == k_var and rr == k_var and rc == j_var:
        a_name, b_name = lname, rname
    elif rr == i_var and rc == k_var and lr == k_var and lc == j_var:
        a_name, b_name = rname, lname
    else:
        return None

    return {"A": a_name, "B": b_name, "C": c_name}


# ───────────────────────────────────────────
#  Top-level detector
# ───────────────────────────────────────────

def detect_pattern(loop_tree: LoopNode) -> Optional[PatternInfo]:
    """
    Inspect a loop-nest tree and detect the matrix-multiplication pattern.

    Parameters
    ----------
    loop_tree : LoopNode
        Root of a loop-nest tree (as built by ``loop_analyzer``).

    Returns
    -------
    PatternInfo | None
        Description of the pattern if detected, otherwise ``None``.
    """
    # ── Step 1: exactly 3-deep nest ──
    if loop_tree.nest_depth() < 3:
        return None

    # Navigate down the nest: i → j → k
    loop_i = loop_tree
    if len(loop_i.children) != 1:
        return None
    loop_j = loop_i.children[0]
    if len(loop_j.children) != 1:
        return None
    loop_k = loop_j.children[0]

    loop_vars = [loop_i.variable, loop_j.variable, loop_k.variable]

    # ── Step 2: check loop_k body for mm pattern ──
    body = loop_k.body
    stmts = (body.block_items or []) if isinstance(body, c_ast.Compound) else [body]

    for stmt in stmts:
        arrays = _match_mul_add_body(stmt, loop_vars)
        if arrays is not None:
            return PatternInfo(
                pattern_type="matrix_multiplication",
                loop_vars=loop_vars,
                arrays=arrays,
                outer_loops=[loop_i, loop_j],
                inner_loop=loop_k,
                root_loop=loop_i,
            )

    return None
