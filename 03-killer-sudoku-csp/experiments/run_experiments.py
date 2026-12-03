"""Compare the CSP configurations on the stored instances.

Experiment 1 ("first"):  every configuration searches for ONE solution.
Experiment 2 ("unique"): FC and MAC configurations search for TWO solutions,
                          i.e. they also decide uniqueness.

Same instances, limits and machine for every configuration. Statistics are
deterministic; the time is the median of --repeats runs for finished runs
(LIMIT runs are executed once). Every solution is checked by the independent
validator, and every finished answer is compared with the status recorded in
the instance metadata. LIMIT is never counted as "no solution".

Usage: python experiments/run_experiments.py [--node-limit N] [--time-limit S]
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

from src.board import load_puzzle  # noqa: E402
from src.solver import CONFIGS, LIMIT, solve  # noqa: E402
from src.validation import to_rows, validate  # noqa: E402

DATA = ROOT / "data" / "instances"
TABLES = ROOT / "results" / "tables"
FIELDS = ["experiment", "instance", "category", "cages", "config", "max_solutions", "status",
          "solutions_found", "uniqueness", "expected", "agrees", "valid", "nodes", "assignments",
          "backtracks", "checks", "prunings", "time_s", "repeats"]


def category(name: str) -> str:
    return name.split("_")[0] if not name.startswith("nosol") else "nosol"


def run(p, cfg: str, max_solutions: int, args) -> dict:
    first = solve(p, cfg, max_solutions=max_solutions, node_limit=args.node_limit, time_limit=args.time_limit)
    times = [first.stats.time_s]
    if first.status != LIMIT and first.stats.time_s < 5:
        for _ in range(args.repeats - 1):
            again = solve(p, cfg, max_solutions=max_solutions, node_limit=args.node_limit,
                          time_limit=args.time_limit)
            assert again.stats.nodes == first.stats.nodes, "search must be deterministic"
            times.append(again.stats.time_s)
    expected = p.metadata.get("uniqueness", "")
    if first.status == LIMIT:
        agrees = ""
    elif max_solutions >= 2:
        agrees = first.uniqueness == expected
    else:
        agrees = (first.status == "SOLVED") == (expected in ("unique", "multiple"))
    valid = all(not validate(p, to_rows(s, p.size)) for s in first.solutions) if first.solutions else ""
    st = first.stats
    return dict(instance=p.name, category=category(p.name), cages=len(p.cages), config=cfg,
                max_solutions=max_solutions, status=first.status, solutions_found=len(first.solutions),
                uniqueness=first.uniqueness if max_solutions >= 2 else "", expected=expected,
                agrees=agrees, valid=valid, nodes=st.nodes, assignments=st.assignments,
                backtracks=st.backtracks, checks=st.checks, prunings=st.prunings,
                time_s=statistics.median(times), repeats=len(times))


def rerun_anomalies(args) -> None:
    """Re-execute runs whose wall-clock time exceeds 1.5 x the time limit.

    The limit is checked every 256 nodes, so a real run overshoots it by
    milliseconds. A much larger time means the process was not running (for
    example the computer was suspended), and the measurement is invalid."""
    out = TABLES / "runs.csv"
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    puzzles = {p.name: p for p in (load_puzzle(f) for f in DATA.glob("*.json"))}
    for row in rows:
        if float(row["time_s"]) > 1.5 * args.time_limit:
            old = float(row["time_s"])
            new = run(puzzles[row["instance"]], row["config"], int(row["max_solutions"]), args)
            row.update({k: v for k, v in new.items()})
            print(f"re-ran {row['experiment']} {row['instance']} {row['config']}: "
                  f"{old:.1f}s -> {row['status']} in {float(row['time_s']):.2f}s, nodes={row['nodes']}")
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-limit", type=int, default=1_000_000)
    ap.add_argument("--time-limit", type=float, default=20.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rerun-anomalies", action="store_true",
                    help="only re-execute runs in runs.csv that took > 1.5 x the time limit")
    args = ap.parse_args()
    if args.rerun_anomalies:
        rerun_anomalies(args)
        return
    puzzles = [load_puzzle(f) for f in sorted(DATA.glob("*.json"))]
    order = {"easy": 0, "medium": 1, "hard": 2, "multiple": 3, "nosol": 4}
    puzzles.sort(key=lambda p: (order[category(p.name)], p.name))
    jobs = [("first", p, cfg, 1) for p in puzzles for cfg in CONFIGS]
    jobs += [("unique", p, cfg, 2) for p in puzzles for cfg in ("BT+MRV+LCV+FC", "BT+MRV+LCV+MAC")]

    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / "runs.csv"
    problems = 0
    t0 = time.perf_counter()
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for k, (exp, p, cfg, ms) in enumerate(jobs, 1):
            row = {"experiment": exp, **run(p, cfg, ms, args)}
            w.writerow(row)
            fh.flush()
            bad = row["agrees"] is False or row["valid"] is False
            problems += bad
            print(f"[{k}/{len(jobs)} {time.perf_counter() - t0:7.1f}s] {exp:<6} {p.name:<22} {cfg:<16} "
                  f"{row['status']:<11} nodes={row['nodes']:<8} time={row['time_s']:.3f}s"
                  + ("  <-- PROBLEM" if bad else ""), flush=True)
    print(f"done -> {out}; problems: {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
