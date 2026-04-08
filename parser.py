"""
parser.py — Phase 1: C source file parsing.

Reads a C source file, preprocesses it with pycparser's bundled
fake libc headers, and returns a complete AST.
"""

import os
import sys

from pycparser import c_parser, c_ast, parse_file

from utils import pretty_print_ast


def parse_c_file(filepath: str) -> c_ast.FileAST:
    """
    Parse a C source file and return its AST.

    Uses pycparser's ``parse_file`` with fake libc includes so that
    standard headers (``<stdio.h>``, etc.) are handled without a real
    C preprocessor.

    Parameters
    ----------
    filepath : str
        Path to the ``.c`` file.

    Returns
    -------
    pycparser.c_ast.FileAST
        Root of the parsed abstract-syntax tree.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    pycparser.plyparser.ParseError
        If the source has syntax errors that pycparser cannot handle.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Source file not found: {filepath}")

    # Locate the fake libc includes shipped with pycparser
    pycparser_dir = os.path.dirname(os.path.abspath(
        sys.modules["pycparser"].__file__
    ))
    fake_libc = os.path.join(pycparser_dir, "utils", "fake_libc_include")

    # Try using the C preprocessor; fall back to raw parsing
    try:
        ast = parse_file(
            filepath,
            use_cpp=True,
            cpp_path="gcc",
            cpp_args=[
                f"-I{fake_libc}",
                "-E",               # preprocess only
                "-D__attribute__(x)=",
            ],
        )
    except Exception:
        # If gcc is unavailable, parse directly (no preprocessing)
        with open(filepath, "r") as f:
            source = f.read()
        parser = c_parser.CParser()
        ast = parser.parse(source, filename=filepath)

    return ast


def show_ast(ast: c_ast.FileAST) -> None:
    """Print a human-readable dump of the entire AST to stdout."""
    print(pretty_print_ast(ast))


# ── quick smoke test ──────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python parser.py <source.c>")
        sys.exit(1)
    tree = parse_c_file(sys.argv[1])
    show_ast(tree)
