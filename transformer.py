"""
transformer.py — Phase 5 & 6: Parallelisation decision + loop-to-CUDA
transformation.

Takes a detected pattern and produces the pieces needed by the CUDA
code generator: kernel body, thread-index mapping, and host-side
launch configuration.
"""

from __future__ import annotations
from dataclasses import dataclass

from pattern_detector import PatternInfo


# ───────────────────────────────────────────
#  Transformation result
# ───────────────────────────────────────────

@dataclass
class KernelInfo:
    """Everything needed to emit a CUDA kernel + host launcher."""

    kernel_name: str
    # names of the three arrays (as they appear in the C source)
    a_name: str
    b_name: str
    c_name: str
    # loop induction variables
    row_var: str       # i
    col_var: str       # j
    inner_var: str     # k
    # size variable (inferred from loop bound)
    size_var: str      # e.g. "N" or "n"


# ───────────────────────────────────────────
#  Size extraction helper
# ───────────────────────────────────────────

def _extract_size_from_loop(pattern: PatternInfo) -> str:
    """
    Attempt to extract the upper-bound variable from the outermost
    loop condition (e.g. ``i < N``  →  "N").

    Falls back to ``"N"`` if parsing is ambiguous.
    """
    from pycparser import c_ast
    cond = pattern.root_loop.cond
    if isinstance(cond, c_ast.BinaryOp) and cond.op in ("<", "<="):
        rhs = cond.right
        if isinstance(rhs, c_ast.ID):
            return rhs.name
        if isinstance(rhs, c_ast.Constant):
            return rhs.value
    return "N"


# ───────────────────────────────────────────
#  Public API
# ───────────────────────────────────────────

def transform(pattern: PatternInfo) -> KernelInfo:
    """
    Convert a recognised matrix-multiplication pattern into a
    ``KernelInfo`` suitable for CUDA code generation.

    Parameters
    ----------
    pattern : PatternInfo
        Pattern descriptor returned by ``pattern_detector.detect_pattern``.

    Returns
    -------
    KernelInfo
        All information the CUDA generator needs.
    """
    i_var, j_var, k_var = pattern.loop_vars
    size = _extract_size_from_loop(pattern)

    return KernelInfo(
        kernel_name="matmul_kernel",
        a_name=pattern.arrays["A"],
        b_name=pattern.arrays["B"],
        c_name=pattern.arrays["C"],
        row_var=i_var,
        col_var=j_var,
        inner_var=k_var,
        size_var=size,
    )
