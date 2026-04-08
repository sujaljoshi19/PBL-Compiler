"""
utils.py — Shared helpers for the C-to-CUDA compiler.

Provides AST pretty-printing, node-type checks, and source-text
extraction utilities used across modules.
"""

from pycparser import c_ast, c_generator


# ---------- singleton code generator ----------
_generator = c_generator.CGenerator()


def ast_to_source(node: c_ast.Node) -> str:
    """Convert an AST node back into a C source-code string."""
    return _generator.visit(node)


def pretty_print_ast(node: c_ast.Node, indent: int = 0) -> str:
    """Return a human-readable, indented dump of the AST rooted at *node*."""
    lines: list[str] = []
    _walk(node, lines, indent)
    return "\n".join(lines)


def _walk(node: c_ast.Node, lines: list[str], indent: int) -> None:
    prefix = "  " * indent
    attrs = []
    for attr_name in node.attr_names:
        attrs.append(f"{attr_name}={getattr(node, attr_name, None)}")
    attr_str = f" ({', '.join(attrs)})" if attrs else ""
    lines.append(f"{prefix}{node.__class__.__name__}{attr_str}")
    for child_name, child_node in node.children():
        lines.append(f"{prefix}  [{child_name}]")
        _walk(child_node, lines, indent + 2)


# ---------- type-check helpers ----------

def is_for_loop(node: c_ast.Node) -> bool:
    """True if *node* is a ``For`` loop."""
    return isinstance(node, c_ast.For)


def is_compound(node: c_ast.Node) -> bool:
    """True if *node* is a ``Compound`` (block) statement."""
    return isinstance(node, c_ast.Compound)


def is_assignment(node: c_ast.Node) -> bool:
    """True if *node* is an ``Assignment`` expression."""
    return isinstance(node, c_ast.Assignment)


def is_binary_op(node: c_ast.Node) -> bool:
    """True if *node* is a ``BinaryOp`` expression."""
    return isinstance(node, c_ast.BinaryOp)


def is_array_ref(node: c_ast.Node) -> bool:
    """True if *node* is an ``ArrayRef`` expression."""
    return isinstance(node, c_ast.ArrayRef)


def is_id(node: c_ast.Node) -> bool:
    """True if *node* is an ``ID`` node."""
    return isinstance(node, c_ast.ID)


def get_id_name(node: c_ast.Node) -> str | None:
    """Return the identifier name if *node* is an ``ID``, else ``None``."""
    if isinstance(node, c_ast.ID):
        return node.name
    return None
