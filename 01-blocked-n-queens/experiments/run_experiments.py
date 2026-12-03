"""Run the A* heuristic comparison on reproducible instance suites.

Every heuristic is run on exactly the same instances, with the same limits and
the same tie-breaking rule. Per run we record status, cost and all search
statistics; the run time is the median of `--repeats` executions (the search is
deterministic, which is asserted: repeated runs must give identical statistics
and the same solution). Runs that end with LIMIT are executed once, because
repeating a run that is cut off by the limit adds no information.

Ground truth: for N <= --oracle-max-n the independent exact solver (oracle.py)
decides solvability, so every A* answer is checked:
    SOLVED     -> oracle must say solvable, and the solution must validate;
    UNSOLVABLE -> oracle must say unsolvable;
    LIMIT      -> is NOT an answer; it is never counted as "unsolvable".

Usage:
    python experiments/run_experiments.py --suite smoke
    python experiments/run_experiments.py --suite main
    python experiments/run_experiments.py --suite large
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.astar import LIMIT, SOLVED, UNSOLVABLE, astar  # noqa: E402
from src.board import Instance, write_lp  # noqa: E402
from src.generators import DISTRIBUTIONS, generate  # noqa: E402
from src.heuristics import HEURISTICS  # noqa: E402
from src.oracle import is_solvable  # noqa: E402
from src.validation import validate  # noqa: E402

HEURISTIC_ORDER = ["h1", "h2", "h3", "h_adm"]

# Search configurations: name -> (heuristic, secondary tie-breaker or None).
# The four main configurations share the common tie-breaking rule (f, -g, counter).
# "h_adm+tb" is a separately labelled VARIANT (Phase 6): same h_adm values, but
# among nodes with equal f and g it prefers the smaller h3 (least-constraining
# placement). It is never part of the main comparison.
CONFIGS = {name: (HEURISTICS[name], None) for name in HEURISTIC_ORDER}
CONFIGS["h_adm+tb"] = (HEURISTICS["h_adm"], HEURISTICS["h3"])
# Control for the ablation: the same tie-breaker on top of h2.
CONFIGS["h2+tb"] = (HEURISTICS["h2"], HEURISTICS["h3"])

SUITES = {
    "smoke": dict(sizes=[6, 8], densities=[0.0, 0.1, 0.2], dists=list(DISTRIBUTIONS), seeds=range(2)),
    "main": dict(
        sizes=[6, 8, 10, 12, 14, 16],
        densities=[0.0, 0.05, 0.10, 0.20, 0.30],
        dists=list(DISTRIBUTIONS),
        seeds=range(5),
    ),
    "large": dict(sizes=[18, 20, 24], densities=[0.05, 0.10], dists=["uniform"], seeds=range(3)),
}

FIELDS = [
    "suite", "instance", "n", "density_target", "distribution", "seed", "blocked",
    "oracle_solvable", "heuristic", "status", "cost", "valid", "consistent_with_oracle",
    "expanded", "generated", "pruned", "visited", "dup_skips", "max_frontier",
    "time_median_s", "time_runs", "repeats_done",
]


def build_instances(cfg: dict) -> list[tuple[Instance, dict]]:
    """Instances of a suite. With p = 0 the three distributions and all seeds
    give the same (unblocked) board, so it is included only once per N."""
    out = []
    for n in cfg["sizes"]:
        for p in cfg["densities"]:
            if p == 0.0:
                out.append((Instance(n, name=f"classic_n{n}"), dict(n=n, p=0.0, dist="none", seed=0)))
                continue
            for dist in cfg["dists"]:
                for seed in cfg["seeds"]:
                    out.append((generate(dist, n, p, seed), dict(n=n, p=p, dist=dist, seed=seed)))
    return out


def run_one(inst: Instance, name: str, repeats: int, max_exp: int, tlimit: float) -> dict:
    h, tb = CONFIGS[name]
    first = astar(inst, h, tiebreak=tb, max_expansions=max_exp, time_limit=tlimit, name=name)
    times = [first.stats.time_s]
    if first.status != LIMIT:
        for _ in range(repeats - 1):
            again = astar(inst, h, tiebreak=tb, max_expansions=max_exp, time_limit=tlimit, name=name)
            if again.status == LIMIT:  # time limit hit only in a repeat: keep first
                break
            if (again.solution, again.stats.expanded, again.stats.generated) != (
                first.solution, first.stats.expanded, first.stats.generated
            ):
                raise RuntimeError(f"non-deterministic search on {inst.name} with {name}")
            times.append(again.stats.time_s)
    st = first.stats
    valid = "" if first.status != SOLVED else (not validate(inst, first.queens))
    return dict(
        heuristic=name, status=first.status, cost=first.cost if first.cost is not None else "",
        valid=valid, expanded=st.expanded, generated=st.generated, pruned=st.pruned,
        visited=st.visited, dup_skips=st.dup_skips, max_frontier=st.max_frontier,
        time_median_s=statistics.median(times), time_runs=";".join(f"{t:.6f}" for t in times),
        repeats_done=len(times),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=SUITES, default="smoke")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-expansions", type=int, default=100_000)
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--oracle-max-n", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--configs", default=",".join(HEURISTIC_ORDER),
                    help=f"comma-separated subset of {list(CONFIGS)}")
    args = ap.parse_args()
    names = [c.strip() for c in args.configs.split(",")]
    unknown = [c for c in names if c not in CONFIGS]
    if unknown:
        ap.error(f"unknown configs: {unknown}")

    cfg = SUITES[args.suite]
    out = args.out or ROOT / "results" / "tables" / f"runs_{args.suite}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    inst_dir = ROOT / "data" / "instances" / "generated" / args.suite
    instances = build_instances(cfg)
    print(f"suite={args.suite}: {len(instances)} instances x {len(names)} configs; "
          f"limits: {args.max_expansions} expansions, {args.time_limit}s; repeats={args.repeats}")

    t_start = time.perf_counter()
    problems = 0
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for idx, (inst, meta) in enumerate(instances, 1):
            write_lp(inst, inst_dir / f"{inst.name}.lp")
            truth = is_solvable(inst) if inst.n <= args.oracle_max_n else None
            base = dict(
                suite=args.suite, instance=inst.name, n=meta["n"], density_target=meta["p"],
                distribution=meta["dist"], seed=meta["seed"], blocked=len(inst.blocked),
                oracle_solvable="" if truth is None else truth,
            )
            line = []
            for name in names:
                row = run_one(inst, name, args.repeats, args.max_expansions, args.time_limit)
                if row["status"] == LIMIT or truth is None:
                    consistent = ""
                else:
                    consistent = (row["status"] == SOLVED) == truth and row["valid"] in ("", True)
                    if not consistent:
                        problems += 1
                writer.writerow({**base, **row, "consistent_with_oracle": consistent})
                line.append(f"{name}:{row['status'][0]}{row['expanded']}")
            fh.flush()
            print(f"[{idx}/{len(instances)} {time.perf_counter() - t_start:7.1f}s] "
                  f"{inst.name:<28} truth={truth} " + " ".join(line), flush=True)
    print(f"done in {time.perf_counter() - t_start:.1f}s -> {out}; inconsistencies: {problems}")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()


