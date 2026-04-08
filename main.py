#!/usr/bin/env python3
"""
main.py — CLI entry-point for the C-to-CUDA mini compiler.

Pipeline:
  1. Parse C source  →  AST
  2. Build loop trees
  3. Detect patterns  (matrix multiplication)
  4. Dependence analysis
  5. Transform  →  CUDA kernel info
  6. Generate  .cu  output
"""

from __future__ import annotations

import argparse
import sys

from parser import parse_c_file, show_ast
from loop_analyzer import build_loop_trees, print_loop_tree
from pattern_detector import detect_pattern
from dependence import check_parallelizable
from transformer import transform
from cuda_generator import generate_cuda, generate_cpu_fallback


# ───────────────────────────────────────────
#  Colour helpers (ANSI 256)
# ───────────────────────────────────────────

class _C:
    HEADER  = "\033[95m"
    OK      = "\033[92m"
    WARN    = "\033[93m"
    FAIL    = "\033[91m"
    BOLD    = "\033[1m"
    END     = "\033[0m"


def _phase(num: int, title: str) -> None:
    print(f"\n{_C.BOLD}{_C.HEADER}═══ Phase {num}: {title} ═══{_C.END}")


def _ok(msg: str) -> None:
    print(f"  {_C.OK}✓{_C.END} {msg}")


def _warn(msg: str) -> None:
    print(f"  {_C.WARN}⚠{_C.END} {msg}")


def _fail(msg: str) -> None:
    print(f"  {_C.FAIL}✗{_C.END} {msg}")


# ───────────────────────────────────────────
#  Main pipeline
# ───────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="C-to-CUDA mini compiler — automatic loop parallelisation",
    )
    ap.add_argument("source", help="Path to the input .c file")
    ap.add_argument(
        "-o", "--output", default="output.cu",
        help="Path for the generated .cu file (default: output.cu)",
    )
    ap.add_argument(
        "--show-ast", action="store_true",
        help="Print the full AST after parsing",
    )
    args = ap.parse_args()

    # ── Phase 1: Parsing ──────────────────────────────────────
    _phase(1, "Parsing")
    try:
        ast = parse_c_file(args.source)
        _ok(f"Parsed {args.source}")
    except Exception as exc:
        _fail(f"Parse error: {exc}")
        sys.exit(1)

    if args.show_ast:
        print()
        show_ast(ast)

    # ── Phase 2: Loop-tree construction ───────────────────────
    _phase(2, "Loop Tree Construction")
    loop_trees = build_loop_trees(ast)
    if not loop_trees:
        _warn("No loops found in the source.")
        generate_cpu_fallback(args.source, args.output)
        _warn(f"CPU fallback written to {args.output}")
        return

    for lt in loop_trees:
        print_loop_tree(lt, indent=2)
    _ok(f"Found {len(loop_trees)} top-level loop nest(s)")

    # ── Phase 3: Pattern detection ────────────────────────────
    _phase(3, "Pattern Detection")
    matched_pattern = None
    for lt in loop_trees:
        pat = detect_pattern(lt)
        if pat is not None:
            matched_pattern = pat
            _ok(
                f"Detected: {pat.pattern_type}  "
                f"loops={pat.loop_vars}  "
                f"arrays=A:{pat.arrays['A']}, B:{pat.arrays['B']}, C:{pat.arrays['C']}"
            )
            break

    if matched_pattern is None:
        _warn("No recognisable parallelisable pattern detected.")
        generate_cpu_fallback(args.source, args.output)
        _warn(f"CPU fallback written to {args.output}")
        return

    # ── Phase 4: Dependence analysis ──────────────────────────
    _phase(4, "Dependence Analysis")
    is_parallel = check_parallelizable(matched_pattern.root_loop)
    if is_parallel:
        _ok("Loop iterations are independent — safe to parallelise")
    else:
        _fail("Loop-carried dependency detected — cannot parallelise")
        generate_cpu_fallback(args.source, args.output)
        _warn(f"CPU fallback written to {args.output}")
        return

    # ── Phase 5: Parallelisation decision ─────────────────────
    _phase(5, "Parallelisation Decision")
    _ok("Proceeding with GPU transformation")

    # ── Phase 6: Transformation ───────────────────────────────
    _phase(6, "Transformation")
    kernel_info = transform(matched_pattern)
    _ok(
        f"Kernel: {kernel_info.kernel_name}  "
        f"row={kernel_info.row_var} → blockIdx.y  "
        f"col={kernel_info.col_var} → blockIdx.x  "
        f"inner={kernel_info.inner_var} (sequential)"
    )

    # ── Phase 7: CUDA code generation ─────────────────────────
    _phase(7, "CUDA Code Generation")
    code = generate_cuda(kernel_info, args.output)
    _ok(f"Generated {args.output}  ({len(code)} chars, {code.count(chr(10))+1} lines)")
    print(f"\n{_C.BOLD}Done!{_C.END}  Output → {args.output}\n")


if __name__ == "__main__":
    main()
