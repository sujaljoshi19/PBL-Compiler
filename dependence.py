"""
dependence.py — Phase 4: Loop dependence analysis.

Checks whether the iterations of a loop nest can safely execute in
parallel by looking for *loop-carried dependencies* — i.e. array
writes in one iteration that feed reads (or other writes) in a
different iteration.
"""

from __future__ import annotations

from pycparser import c_ast

from loop_analyzer import LoopNode
from utils import is_for_loop, is_assignment, is_array_ref, get_id_name


# ───────────────────────────────────────────
#  Array-reference extraction
# ───────────────────────────────────────────

def _subscript_ids(node: c_ast.Node) -> list[str]:
    """Return all ID names used as subscripts in an ArrayRef chain."""
    ids: list[str] = []
    while isinstance(node, c_ast.ArrayRef):
        ids.extend(_collect_ids(node.subscript))
        node = node.name
    return ids


def _collect_ids(node: c_ast.Node) -> list[str]:
    """Recursively collect all ID names inside an expression."""
    if isinstance(node, c_ast.ID):
        return [node.name]
    ids: list[str] = []
    for _, child in node.children():
        ids.extend(_collect_ids(child))
    return ids


def _base_name(node: c_ast.Node) -> str | None:
    """Walk through nested ArrayRefs to find the base ID name."""
    while isinstance(node, c_ast.ArrayRef):
        node = node.name
    return get_id_name(node)


# ───────────────────────────────────────────
#  Reference collection
# ───────────────────────────────────────────

class _RefCollector(c_ast.NodeVisitor):
    """
    Collects *write* and *read* array references inside a loop body.

    A reference is stored as ``(base_name, [subscript_expr_strings])``.
    """

    def __init__(self) -> None:
        self.writes: list[tuple[str, list[str]]] = []
        self.reads: list[tuple[str, list[str]]] = []

    # ── Assignment nodes ──

    def visit_Assignment(self, node: c_ast.Assignment) -> None:  # noqa: N802
        # LHS is a write
        if is_array_ref(node.lvalue):
            base = _base_name(node.lvalue)
            subs = _subscript_ids(node.lvalue)
            if base:
                self.writes.append((base, subs))
        # RHS is a read
        self._collect_reads(node.rvalue)

        # For +=, the LHS is also read
        if node.op in ("+=", "-=", "*=", "/="):
            if is_array_ref(node.lvalue):
                base = _base_name(node.lvalue)
                subs = _subscript_ids(node.lvalue)
                if base:
                    self.reads.append((base, subs))

    # ── Fallback: everything else is a read ──

    def _collect_reads(self, node: c_ast.Node) -> None:
        if is_array_ref(node):
            base = _base_name(node)
            subs = _subscript_ids(node)
            if base:
                self.reads.append((base, subs))
        for _, child in node.children():
            self._collect_reads(child)


# ───────────────────────────────────────────
#  Dependence check
# ───────────────────────────────────────────

def _has_loop_carried_dep(
    writes: list[tuple[str, list[str]]],
    reads: list[tuple[str, list[str]]],
    loop_vars: list[str],
) -> bool:
    """
    Conservative check for loop-carried dependencies.

    A dependency exists if:
    * The same array is both written and read (or written twice), **and**
    * The subscripts differ by an expression involving the induction
      variable (e.g. ``A[i]`` written while ``A[i-1]`` is read).

    For the matrix-multiply pattern ``C[i][j] += A[i][k] * B[k][j]``,
    the writes to ``C`` are indexed by ``(i, j)`` which uniquely
    identifies independent iterations on the outer two loops, so this
    function returns **False** (no dependency).
    """
    outer_vars = set(loop_vars[:2])  # i, j — the parallelised axes

    for w_base, w_subs in writes:
        # Check write-write conflicts
        for w2_base, w2_subs in writes:
            if w_base == w2_base and w_subs != w2_subs:
                # Different subscripts to the same array → conflict
                return True

        # Check write-read conflicts
        for r_base, r_subs in reads:
            if w_base != r_base:
                continue
            # Same array: compare subscripts
            if w_subs == r_subs:
                # Identical subscripts ⇒ the read feeds the same element
                # written — this is a *loop-independent* dep (safe for +=)
                continue
            # Subscripts differ — is the difference only in the inner
            # loop variable (k)?  If so, it is NOT a carried dep on
            # the parallelised axes.
            diff_vars = set()
            for ws, rs in zip(w_subs, r_subs):
                if ws != rs:
                    diff_vars.add(ws)
                    diff_vars.add(rs)
            # If all differing subscripts involve only the inner loop var,
            # no loop-carried dep on the outer (parallel) axes.
            if diff_vars and diff_vars.issubset(set(loop_vars[2:])):
                continue
            # Otherwise, there IS a carried dep.
            return True

    return False


def check_parallelizable(loop_tree: LoopNode) -> bool:
    """
    Determine whether the outermost two loops of *loop_tree* can be
    safely parallelised (no loop-carried dependencies).

    Parameters
    ----------
    loop_tree : LoopNode
        Root of a loop-nest tree.

    Returns
    -------
    bool
        ``True`` if the loop iterations are independent and can be
        mapped to GPU threads.
    """
    loop_vars = loop_tree.all_variables()
    if len(loop_vars) < 2:
        return False

    # Collect the body of the innermost loop
    inner = loop_tree
    while inner.children:
        inner = inner.children[0]

    collector = _RefCollector()
    collector.visit(inner.body)

    return not _has_loop_carried_dep(
        collector.writes, collector.reads, loop_vars,
    )
