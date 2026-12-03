"""Solve one Blocked N-Queens instance with A*.

Examples:
    python solve.py data/instances/official_example.lp
    python solve.py data/instances/official_example.lp --heuristic h2
    python solve.py --random uniform --n 10 --p 0.15 --seed 3 --heuristic all
    python solve.py --random uniform --n 24 --p 0.10 --heuristic h_adm --tiebreak h3
"""
from __future__ import annotations

import argparse

from src.astar import SOLVED, astar
from src.board import format_solution, read_lp
from src.generators import DISTRIBUTIONS, generate
from src.heuristics import HEURISTICS
from src.validation import validate
from src.visualization import render_board


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance", nargs="?", help="path to an .lp instance file")
    ap.add_argument("--random", choices=DISTRIBUTIONS, help="generate a random instance instead")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heuristic", default="h_adm", choices=[*HEURISTICS, "all"])
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--tiebreak", choices=["none", "h3"], default="none",
                    help="secondary tie-breaker among nodes with equal f and g "
                         "(h3 = proposed configuration; does not change h)")
    args = ap.parse_args()
    tiebreak = HEURISTICS["h3"] if args.tiebreak == "h3" else None

    if args.random:
        inst = generate(args.random, args.n, args.p, args.seed)
    elif args.instance:
        inst = read_lp(args.instance)
    else:
        ap.error("give an instance file or --random")

    print(f"Instance {inst.name or '(unnamed)'}: N={inst.n}, blocked={len(inst.blocked)}")
    print(render_board(inst))
    names = list(HEURISTICS) if args.heuristic == "all" else [args.heuristic]
    for name in names:
        res = astar(inst, HEURISTICS[name], tiebreak=tiebreak, time_limit=args.time_limit,
                    name=name if tiebreak is None else f"{name}+tb")
        st = res.stats
        print(f"\n[{res.heuristic}] status={res.status} cost={res.cost} expanded={st.expanded} "
              f"generated={st.generated} visited={st.visited} pruned={st.pruned} "
              f"time={st.time_s * 1000:.2f} ms")
        if res.status == SOLVED:
            errors = validate(inst, res.queens)
            print("validation:", "OK" if not errors else errors)
            print(format_solution(res.queens))
            print(render_board(inst, res.queens))


if __name__ == "__main__":
    main()
