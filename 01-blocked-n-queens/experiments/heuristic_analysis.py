"""Two analyses that explain the measured behaviour of the heuristics.

(A) Cost of ONE heuristic evaluation.
    Random reachable states are sampled (random descents from the empty board)
    for several N; each heuristic is timed on the same states. Time per call is
    the median over repeated passes.  -> results/tables/heuristic_cost.csv

(B) Why h3 expands so many nodes: an f-value bottleneck argument.
    For any best-first search with evaluation f, let
        F* = min over solution paths P of  max_{n in P} f(n).
    Every node that is reachable from the root through nodes whose f-values are
    all < F* is necessarily expanded before a goal can be returned (a goal can
    only be reached after some node with f >= F* is expanded, and the frontier
    always contains a node of such a path with f < F* until all are expanded).
    We compute F* exactly from the complete reachable tree (independent
    oracle), count those nodes (a PROVEN LOWER BOUND on expansions), and compare
    with the expansions actually measured.  -> results/tables/h3_bottleneck.csv
    We also record f = k + h(s) per depth on completable states.
                                                -> results/tables/f_by_depth.csv
"""
from __future__ import annotations

import csv
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.astar import astar  # noqa: E402
from src.board import Instance  # noqa: E402
from src.generators import generate  # noqa: E402
from src.heuristics import HEURISTICS  # noqa: E402
from src.oracle import enumerate_reachable  # noqa: E402
from src.state import State  # noqa: E402

TABLES = ROOT / "results" / "tables"
ORDER = ["h1", "h2", "h3", "h_adm"]


# ---------------------------------------------------------------- (A) cost
def sample_states(inst: Instance, count: int, rng: random.Random) -> list[State]:
    """Random descents: pick a random target depth, follow random successors."""
    states = []
    while len(states) < count:
        s, target = State(), rng.randrange(inst.n)
        while s.k < target:
            kids = s.successors(inst)
            if not kids:
                break
            s = rng.choice(kids)
        states.append(s)
    return states


def heuristic_cost(sizes, samples=400, passes=5) -> list[dict]:
    rows = []
    for n in sizes:
        inst = generate("uniform", n, 0.10, seed=0)
        states = sample_states(inst, samples, random.Random(f"cost|{n}"))
        for name in ORDER:
            h = HEURISTICS[name]
            per_call = []
            for _ in range(passes):
                t0 = time.perf_counter()
                for s in states:
                    h(s, inst)
                per_call.append((time.perf_counter() - t0) / len(states))
            rows.append(dict(n=n, heuristic=name, samples=len(states), passes=passes,
                             us_per_call_median=statistics.median(per_call) * 1e6))
            print(f"cost N={n:>2} {name:<5} {rows[-1]['us_per_call_median']:8.2f} us/call")
    return rows


# ---------------------------------------------------------------- (B) bottleneck
def bottleneck(inst: Instance, name: str) -> dict:
    h = HEURISTICS[name]
    table = enumerate_reachable(inst)  # prefix -> completable
    f = {p: len(p) + h(State(p), inst) for p in table}

    children: dict[tuple, list[tuple]] = {p: [] for p in table}
    for p in table:
        if p:
            children[p[:-1]].append(p)

    # B(p) = minimal possible max-f along a path from p to a goal (inf if none).
    memo: dict[tuple, float] = {}
    for p in sorted(table, key=len, reverse=True):
        if not table[p]:
            memo[p] = math.inf
        elif len(p) == inst.n:
            memo[p] = f[p]
        else:
            memo[p] = max(f[p], min(memo[c] for c in children[p] if table[c]))
    f_star = memo[()]

    # Nodes reachable through f < F* (each such node must be expanded).
    forced, stack = 0, [()] if f[()] < f_star else []
    while stack:
        p = stack.pop()
        forced += 1
        stack.extend(c for c in children[p] if f[c] < f_star)

    measured = astar(inst, h, name=name)
    return dict(instance=inst.name or f"classic_n{inst.n}", n=inst.n, heuristic=name,
                reachable_states=len(table), f_star=f_star, forced_expansions_lower_bound=forced,
                measured_expanded=measured.stats.expanded, status=measured.status)


def f_by_depth(inst: Instance) -> list[dict]:
    table = enumerate_reachable(inst)
    rows = []
    for name in ORDER:
        h = HEURISTICS[name]
        by_k: dict[int, list[float]] = {}
        for p, ok in table.items():
            if ok:
                by_k.setdefault(len(p), []).append(len(p) + h(State(p), inst))
        for k in sorted(by_k):
            vals = by_k[k]
            rows.append(dict(instance=inst.name or f"classic_n{inst.n}", n=inst.n, heuristic=name,
                             depth=k, completable_states=len(vals), f_min=min(vals),
                             f_mean=statistics.fmean(vals), f_max=max(vals)))
    return rows


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", path)


def main() -> None:
    write(heuristic_cost([8, 12, 16, 20, 24, 28, 32]), TABLES / "heuristic_cost.csv")

    instances = [Instance(8, name="classic_n8"), Instance(10, name="classic_n10")]
    instances += [generate("uniform", 10, 0.10, s) for s in range(3)]
    instances += [generate("clustered", 10, 0.20, s) for s in range(3)]
    rows = []
    for inst in instances:
        for name in ORDER:
            r = bottleneck(inst, name)
            rows.append(r)
            print(f"bottleneck {r['instance']:<26} {name:<5} F*={r['f_star']:.3f} "
                  f"lower_bound={r['forced_expansions_lower_bound']} measured={r['measured_expanded']}")
    write(rows, TABLES / "h3_bottleneck.csv")
    write(f_by_depth(Instance(10, name="classic_n10")), TABLES / "f_by_depth.csv")


if __name__ == "__main__":
    main()
