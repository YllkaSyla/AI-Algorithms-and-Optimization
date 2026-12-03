"""Solve one Killer Sudoku instance with the CSP solver.

Examples:
    python solve.py data/instances/hard_00.json
    python solve.py data/instances/hard_00.json --config BT+MRV+LCV+FC --count 2
    python solve.py data/instances/easy_00.json --plot results/solutions/easy_00.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.board import InvalidPuzzleError, load_puzzle
from src.solver import CONFIGS, DEFAULT, SOLVED, solve
from src.validation import to_rows, validate
from src.visualization import plot_puzzle, render_cage_map, render_text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("puzzle")
    ap.add_argument("--config", choices=list(CONFIGS), default=DEFAULT)
    ap.add_argument("--count", type=int, default=2,
                    help="solutions to search for (2 = also decide uniqueness)")
    ap.add_argument("--node-limit", type=int, default=None)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--plot", help="save a PNG of the puzzle with its first solution")
    ap.add_argument("--out", help="save the result as JSON")
    args = ap.parse_args()

    try:
        p = load_puzzle(args.puzzle)
    except InvalidPuzzleError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"Puzzle {p.name}: {p.size}x{p.size}, {len(p.cages)} cages")
    print(render_cage_map(p))
    res = solve(p, args.config, max_solutions=args.count, node_limit=args.node_limit,
                time_limit=args.time_limit)
    st = res.stats
    print(f"\n[{res.config}] status={res.status} solutions_found={len(res.solutions)} "
          f"uniqueness={res.uniqueness if args.count >= 2 else 'not checked'}")
    print(f"nodes={st.nodes} assignments={st.assignments} backtracks={st.backtracks} "
          f"checks={st.checks} prunings={st.prunings} time={st.time_s * 1000:.1f} ms")
    valid = None
    if res.status == SOLVED:
        grid = to_rows(res.solution, p.size)
        errors = validate(p, grid)
        valid = not errors
        print("independent validation:", "OK" if valid else errors)
        print(render_text(p, grid))
        if args.plot:
            plot_puzzle(p, grid, args.plot, title=f"{p.name} - solution ({res.config})")
            print(f"plot written to {args.plot}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "puzzle": p.name, "config": res.config, "status": res.status,
            "uniqueness": res.uniqueness if args.count >= 2 else None, "valid": valid,
            "solutions": [to_rows(s, p.size) for s in res.solutions],
            "stats": st.__dict__}, indent=1) + "\n", encoding="utf-8")
        print(f"result written to {args.out}")
    return 0 if res.status == SOLVED and valid else 1


if __name__ == "__main__":
    sys.exit(main())
