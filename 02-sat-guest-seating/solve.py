"""Solve one guest seating instance with SAT.

Examples:
    python solve.py data/instances/sample_instance.json
    python solve.py data/instances/sample_instance.json --out results/solutions/sample_solution.json
    python solve.py data/instances/pigeonhole_t10_c10_s0.json --time-limit 30 --symmetry-breaking
"""
from __future__ import annotations

import argparse
import sys

from src.cnf_encoding import ENCODINGS
from src.instance import InvalidInstanceError, load_instance
from src.reporting import format_seating, format_summary, save_solution
from src.solver import DEFAULT_SOLVER, SAT, solve_instance


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance", help="path to a JSON instance")
    ap.add_argument("--encoding", choices=ENCODINGS, default="totalizer")
    ap.add_argument("--symmetry-breaking", action="store_true")
    ap.add_argument("--no-implied", action="store_true",
                    help="omit the implied global gender-count constraint")
    ap.add_argument("--solver", default=DEFAULT_SOLVER)
    ap.add_argument("--time-limit", type=float, default=None, help="seconds; TIMEOUT is not UNSAT")
    ap.add_argument("--out", help="write the result as JSON")
    args = ap.parse_args()

    try:
        inst = load_instance(args.instance)
    except InvalidInstanceError as exc:
        print(exc, file=sys.stderr)
        return 2
    res = solve_instance(inst, encoding=args.encoding, symmetry_breaking=args.symmetry_breaking,
                         implied=not args.no_implied, solver=args.solver, time_limit=args.time_limit)
    print(format_summary(inst, res))
    if res.status == SAT:
        print()
        print(format_seating(inst, res))
    if args.out:
        save_solution(inst, res, args.out)
        print(f"\nresult written to {args.out}")
    return 0 if res.status == SAT and res.valid else 1


if __name__ == "__main__":
    sys.exit(main())
