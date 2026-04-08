"""
loop_analyzer.py — Phase 2: Loop tree construction.

Traverses the AST to find all ``For`` nodes and builds a hierarchical
tree of nested loops, preserving the loop structure.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from pycparser import c_ast

from utils import ast_to_source, is_for_loop, is_compound


# ───────────────────────────────────────────
#  Data structures
# ───────────────────────────────────────────

@dataclass
class LoopNode:
    """One level of a loop nest."""

    variable: str                         # loop induction variable (e.g. "i")
    init: c_ast.Node                      # initialisation expression
    cond: c_ast.Node                      # condition expression
    next_expr: c_ast.Node                 # increment expression
    body: c_ast.Node                      # raw AST body
    ast_node: c_ast.For                   # original For node
    children: list["LoopNode"] = field(default_factory=list)
    depth: int = 0                        # nesting depth (0 = outermost)
    parent: Optional["LoopNode"] = None

    def nest_depth(self) -> int:
        """Return the maximum nesting depth rooted at this node."""
        if not self.children:
            return 1
        return 1 + max(c.nest_depth() for c in self.children)

    def all_variables(self) -> list[str]:
        """Return induction variables top-down through the nest."""
        result = [self.variable]
        for child in self.children:
            result.extend(child.all_variables())
        return result

    def __repr__(self) -> str:
        child_vars = ", ".join(c.variable for c in self.children)
        return (
            f"LoopNode(var={self.variable!r}, depth={self.depth}, "
            f"children=[{child_vars}])"
        )


# ───────────────────────────────────────────
#  Extraction helpers
# ───────────────────────────────────────────

def _extract_loop_variable(for_node: c_ast.For) -> str:
    """
    Extract the induction variable name from a ``For`` node.

    Handles patterns:
        int i = 0        (DeclList / Decl)
        i = 0            (Assignment)
    """
    init = for_node.init

    # ``for (int i = …)``
    if isinstance(init, c_ast.DeclList):
        return init.decls[0].name
    if isinstance(init, c_ast.Decl):
        return init.name

    # ``for (i = …)``
    if isinstance(init, c_ast.Assignment):
        if isinstance(init.lvalue, c_ast.ID):
            return init.lvalue.name

    return "<unknown>"


def _body_statements(body: c_ast.Node) -> list[c_ast.Node]:
    """Normalise a loop body to a flat list of statements."""
    if isinstance(body, c_ast.Compound):
        return body.block_items or []
    return [body]


# ───────────────────────────────────────────
#  Loop-tree builder
# ───────────────────────────────────────────

def _build_loop_tree(for_node: c_ast.For, depth: int = 0) -> LoopNode:
    """Recursively convert a ``For`` AST node into a ``LoopNode`` tree."""
    var = _extract_loop_variable(for_node)
    node = LoopNode(
        variable=var,
        init=for_node.init,
        cond=for_node.cond,
        next_expr=for_node.next,
        body=for_node.stmt,
        ast_node=for_node,
        depth=depth,
    )

    # Look for nested loops in the body
    for stmt in _body_statements(for_node.stmt):
        if is_for_loop(stmt):
            child = _build_loop_tree(stmt, depth + 1)
            child.parent = node
            node.children.append(child)

    return node


class LoopTreeBuilder(c_ast.NodeVisitor):
    """
    Walks the full AST and collects the *top-level* ``For`` loops
    as ``LoopNode`` trees.
    """

    def __init__(self) -> None:
        self.loop_trees: list[LoopNode] = []
        self._inside_loop = False

    def visit_For(self, node: c_ast.For) -> None:   # noqa: N802
        if self._inside_loop:
            return  # skip — handled by recursion inside _build_loop_tree
        self._inside_loop = True
        tree = _build_loop_tree(node, depth=0)
        self.loop_trees.append(tree)
        self._inside_loop = False


def build_loop_trees(ast: c_ast.FileAST) -> list[LoopNode]:
    """
    Build loop trees from the entire AST.

    Parameters
    ----------
    ast : pycparser.c_ast.FileAST
        Root of the parsed AST.

    Returns
    -------
    list[LoopNode]
        Top-level loop-nest trees found in the source.
    """
    builder = LoopTreeBuilder()
    builder.visit(ast)
    return builder.loop_trees


# ───────────────────────────────────────────
#  Pretty-printer for loop trees
# ───────────────────────────────────────────

def print_loop_tree(node: LoopNode, indent: int = 0) -> None:
    """Print a human-readable representation of the loop tree."""
    prefix = "  " * indent
    cond_str = ast_to_source(node.cond) if node.cond else "?"
    print(f"{prefix}Loop {node.variable} ({cond_str})")
    for child in node.children:
        print_loop_tree(child, indent + 1)
