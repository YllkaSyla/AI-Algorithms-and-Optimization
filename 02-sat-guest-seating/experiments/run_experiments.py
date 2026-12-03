"""Run the SAT experiments and store every run in CSV files.

Suites (all instances are synthetic and seeded; see src/generators.py):
  main       100 guests / 10 tables: planted SAT instances with a varying number
             of incompatible pairs and together-groups, the sample instance, and
             the constructed UNSAT families. Default configuration.
  scaling    10, 20, 30, 40 tables of 10 seats (100 .. 400 guests).
  encodings  totalizer vs. PySAT sequential counter vs. PySAT sorting network
             (implied constraint off for all three, so only the encoding differs).
  implied    effect of the implied global gender-count constraint.
  symmetry   effect of symmetry breaking, incl. pigeonhole instances.

Each run records formula size, build time, solve time (median of --repeats for
finished runs; TIMEOUT runs are executed once), status, independent validation,
and agreement with the status known by construction. TIMEOUT is never counted
as UNSAT.

Usage:  python experiments/run_experiments.py [--suites main,scaling,...]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import generators as gen  # noqa: E402
from src.instance import Instance, load_instance  # noqa: E402
from src.solver import SAT, TIMEOUT, solve_instance  # noqa: E402

TABLES_DIR = ROOT / "results" / "tables"
UNSAT_FAMILIES = [gen.too_many_men, gen.too_few_men, gen.oversized_group, gen.conflicting_group]

FIELDS = ["suite", "instance", "generator", "expected", "guests", "tables", "capacity",
          "incompatible", "together_groups", "encoding", "implied", "symmetry_breaking", "solver",
          "variables", "clauses", "build_time_s", "solve_time_s", "status", "valid",
          "agrees_with_expected", "repeats", "clauses_by_kind"]


def main_instances() -> list[Instance]:
    out = [load_instance(ROOT / "data" / "instances" / "sample_instance.json")]
    for inc in (0, 100, 200, 400, 800):
        for groups in (0, 10, 20):
            for seed in range(3):
                out.append(gen.planted(10, 10, n_incompatible=inc, n_groups=groups, seed=seed))
    out += [f(seed=s) for f in UNSAT_FAMILIES for s in range(3)]
    return out


def sat_subset() -> list[Instance]:
    return [gen.planted(10, 10, n_incompatible=inc, n_groups=10, seed=s)
            for inc in (0, 200, 800) for s in range(3)]


SUITES = {
    "main": lambda: [(i, {}) for i in main_instances()],
    "scaling": lambda: [(gen.planted(t, 10, n_incompatible=t * 10, n_groups=t, seed=s), {})
                        for t in (10, 20, 30, 40) for s in range(3)],
    "encodings": lambda: [(i, {"encoding": e, "implied": False})
                          for i in sat_subset() + [gen.planted(30, 10, 300, 30, seed=s) for s in range(3)]
                          for e in ("totalizer", "seqcounter", "sortnetwrk")],
    "implied": lambda: [(i, {"implied": imp})
                        for i in sat_subset() + [f(seed=s) for f in (gen.too_many_men, gen.too_few_men)
                                                 for s in range(3)]
                        for imp in (True, False)],
    "symmetry": lambda: [(i, {"symmetry_breaking": sb})
                         for i in sat_subset() + [gen.pigeonhole(t, 10) for t in (4, 5, 6, 7, 8, 9, 10)]
                         for sb in (False, True)],
}


def run(inst: Instance, opts: dict, repeats: int, time_limit: float, suite: str) -> dict:
    first = solve_instance(inst, time_limit=time_limit, **opts)
    builds, solves = [first.build_time_s], [first.solve_time_s]
    if first.status != TIMEOUT:
        for _ in range(repeats - 1):
            again = solve_instance(inst, time_limit=time_limit, **opts)
            if again.status != first.status:
                break  # e.g. a repeat hit the time limit: keep the finished runs only
            builds.append(again.build_time_s)
            solves.append(again.solve_time_s)
    expected = inst.metadata.get("expected", "")
    agrees = "" if first.status == TIMEOUT or not expected else first.status == expected
    return {
        "suite": suite, "instance": inst.name, "generator": inst.metadata.get("generator", ""),
        "expected": expected, "guests": inst.n_guests, "tables": inst.tables,
        "capacity": inst.capacity, "incompatible": len(inst.incompatible),
        "together_groups": len(inst.together), "encoding": first.encoding, "implied": first.implied,
        "symmetry_breaking": first.symmetry_breaking, "solver": first.solver,
        "variables": first.num_vars, "clauses": first.num_clauses,
        "build_time_s": statistics.median(builds), "solve_time_s": statistics.median(solves),
        "status": first.status, "valid": first.valid if first.status == SAT else "",
        "agrees_with_expected": agrees, "repeats": len(solves),
        "clauses_by_kind": json.dumps(first.clauses_by_kind, sort_keys=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--time-limit", type=float, default=20.0)
    args = ap.parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    problems = 0
    for suite in args.suites.split(","):
        jobs = SUITES[suite]()
        path = TABLES_DIR / f"runs_{suite}.csv"
        t0 = time.perf_counter()
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for k, (inst, opts) in enumerate(jobs, 1):
                row = run(inst, opts, args.repeats, args.time_limit, suite)
                w.writerow(row)
                fh.flush()
                bad = row["agrees_with_expected"] is False or row["valid"] is False
                problems += bad
                print(f"[{suite} {k}/{len(jobs)} {time.perf_counter() - t0:6.1f}s] {inst.name:<40} "
                      f"{json.dumps(opts):<45} {row['status']:<7} vars={row['variables']} "
                      f"clauses={row['clauses']} solve={row['solve_time_s']:.3f}s"
                      + ("  <-- PROBLEM" if bad else ""), flush=True)
        print(f"suite {suite} done -> {path}")
    print(f"problems (wrong status or invalid seating): {problems}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
