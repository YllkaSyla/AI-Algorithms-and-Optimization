"""Run the metaheuristics on the official SpOC-3 instances.

Suites
  main    easy (budget 3000, seeds 0-4), medium (1000, seeds 0-4),
          hard (200, seeds 0-2); algorithms MD-sampling, HC, RRHC, SA, NSGA-II
  params  easy, budget 3000, seeds 0-2: SA p0, RRHC patience, NSGA-II
          population size, and an operator ablation for SA

Equal conditions: every algorithm gets the same number of OBJECTIVE
EVALUATIONS (one evaluation = one run of the official elimination process),
the same initial-solution heuristic (randomised min-degree order) and the same
shared archive. Runs execute in parallel worker processes (--workers), so the
reported seconds include contention; the evaluation counts are exact.

For every run:
  * the final archive (non-dominated (width, t) points) is computed;
  * the best subset of <= 20 points (official submission limit) is selected
    by exact DP and its decision vectors are re-validated by the independent
    validator (src/validation.py);
  * metrics go to results/tables/runs.csv, convergence to history.csv, and the
    front with decision vectors to results/pareto_fronts/<instance>/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.genetic_algorithm import nsga2  # noqa: E402
from src.graph import load_gr  # noqa: E402
from src.initialization import min_degree_order  # noqa: E402
from src.local_search import heuristic_sampling, hill_climbing  # noqa: E402
from src.multiobjective import best_subset, hypervolume  # noqa: E402
from src.simulated_annealing import simulated_annealing  # noqa: E402
from src.validation import validate_front  # noqa: E402

DATA = ROOT / "data" / "instances"
TABLES = ROOT / "results" / "tables"
FRONTS = ROOT / "results" / "pareto_fronts"
BUDGET = {"easy": 3000, "medium": 1000, "hard": 200}
SEEDS = {"easy": range(5), "medium": range(5), "hard": range(3)}
PROBLEM_ID = {"easy": "small-graph", "medium": "medium-graph", "hard": "large-graph"}
NO_BOTTLENECK = {"swap": 1.0, "insert": 1.0, "reverse": 1.0, "bottleneck": 0.0}
ONLY_BOTTLENECK = {"swap": 0.0, "insert": 0.0, "reverse": 0.0, "bottleneck": 1.0}
LOCAL_MOVES = {"swap": 0.0, "insert": 0.0, "local_insert": 1.0, "reverse": 1.0, "bottleneck": 1.0}

ALGORITHMS = {
    "MD-sampling": lambda g, s, b, **k: heuristic_sampling(g, min_degree_order, s, b),
    "HC": lambda g, s, b, **k: hill_climbing(g, min_degree_order, s, b, patience=k.get("patience", 300)),
    "RRHC": lambda g, s, b, **k: hill_climbing(g, min_degree_order, s, b, patience=k.get("patience", 150),
                                               restarts=True),
    "SA": lambda g, s, b, **k: simulated_annealing(g, min_degree_order, s, b, p0=k.get("p0", 0.5),
                                                   weights=k.get("weights")),
    "NSGA-II": lambda g, s, b, **k: nsga2(g, min_degree_order, s, b, pop_size=k.get("pop_size", 30)),
}


def jobs_for(suite: str) -> list[dict]:
    jobs = []
    if suite == "main":
        for inst in ("easy", "medium", "hard"):
            for alg in ALGORITHMS:
                for seed in SEEDS[inst]:
                    jobs.append(dict(suite="main", instance=inst, algorithm=alg, label=alg, seed=seed,
                                     budget=BUDGET[inst], kwargs={}))
    elif suite == "params":
        variants = [("SA", f"SA p0={p}", {"p0": p}) for p in (0.1, 0.5, 0.9)]
        variants += [("RRHC", f"RRHC patience={p}", {"patience": p}) for p in (50, 150, 600)]
        variants += [("NSGA-II", f"NSGA-II pop={p}", {"pop_size": p}) for p in (16, 30, 60)]
        variants += [("SA", "SA without bottleneck move", {"weights": NO_BOTTLENECK}),
                     ("SA", "SA only bottleneck move", {"weights": ONLY_BOTTLENECK}),
                     ("SA", "SA local moves", {"weights": LOCAL_MOVES})]
        for alg, label, kw in variants:
            for seed in range(3):
                jobs.append(dict(suite="params", instance="easy", algorithm=alg, label=label, seed=seed,
                                 budget=3000, kwargs=kw))
    return jobs


_GRAPHS: dict = {}


def run_job(job: dict) -> dict:
    g = _GRAPHS.get(job["instance"])
    if g is None:
        g = _GRAPHS[job["instance"]] = load_gr(DATA / f"{job['instance']}.gr")
    res = ALGORITHMS[job["algorithm"]](g, job["seed"], job["budget"], **job["kwargs"])
    ref = (g.n, g.n)
    pts = res.archive.points()
    sub = best_subset(pts, 20, ref)
    vectors = res.archive.solutions(sub)
    errors = validate_front(g, vectors, sub)
    width_t0 = min((w for w, t in pts if t == 0), default=None)
    run_id = f"{job['suite']}|{job['instance']}|{job['label']}|{job['seed']}"
    front_file = FRONTS / job["instance"] / f"{job['suite']}_{job['label'].replace(' ', '_').replace('=', '')}_s{job['seed']}.json"
    front_file.parent.mkdir(parents=True, exist_ok=True)
    front_file.write_text(json.dumps({
        "instance": job["instance"], "algorithm": job["label"], "seed": job["seed"],
        "n": g.n, "front": [{"width": w, "t": t, "torso_size": g.n - t} for w, t in pts],
        "hypervolume_full_front": res.hv,
        "submission_points": [{"width": w, "t": t, "torso_size": g.n - t} for w, t in sub],
        "submission_hypervolume": hypervolume(sub, ref),
        "official_score": -hypervolume(sub, ref),
        "decision_vectors_file": front_file.with_suffix(".vectors.json.gz").name,
    }) + "\n", encoding="utf-8")
    # decision vectors (n + 1 integers each) are large: store them compressed
    with gzip.open(front_file.with_suffix(".vectors.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump(vectors, fh)
    params = {k: v for k, v in res.params.items() if k not in ("weights",)}
    if "weights" in job["kwargs"]:
        params["weights"] = job["kwargs"]["weights"]
    return {
        "row": {
            "suite": job["suite"], "instance": job["instance"], "n": g.n, "algorithm": job["algorithm"],
            "label": job["label"], "seed": job["seed"], "budget": job["budget"],
            "evaluations": res.evaluations, "valid_evaluations": res.valid_evaluations,
            "iterations": res.iterations, "accepted": res.accepted, "rejected": res.rejected,
            "restarts": res.restarts, "population": res.population or "", "seconds": round(res.seconds, 3),
            "initial_hv": res.initial_hv, "final_hv": res.hv, "hv_improvement": res.hv - res.initial_hv,
            "front_size": len(pts), "width_t0": width_t0, "submission_size": len(sub),
            "submission_hv": hypervolume(sub, ref), "official_score": -hypervolume(sub, ref),
            "validated": not errors, "validation_errors": "; ".join(errors[:3]),
            "stopped_by": res.stopped_by, "params": json.dumps(params, sort_keys=True),
        },
        "history": [(run_id, e, round(s, 3), hv) for e, s, hv in res.history],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="main,params")
    ap.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    jobs = [j for s in args.suites.split(",") for j in jobs_for(s)]
    # long jobs first for better load balancing
    jobs.sort(key=lambda j: {"hard": 0, "medium": 1, "easy": 2}[j["instance"]])
    TABLES.mkdir(parents=True, exist_ok=True)
    rows, hist = [], []
    t0 = time.perf_counter()
    print(f"{len(jobs)} runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            out = fut.result()
            r = out["row"]
            rows.append(r)
            hist += out["history"]
            print(f"[{k}/{len(jobs)} {time.perf_counter() - t0:7.1f}s] {r['instance']:<6} {r['label']:<28} "
                  f"s{r['seed']} hv={r['final_hv']:.0f} front={r['front_size']} w(t=0)={r['width_t0']} "
                  f"valid={r['validated']} {r['seconds']:.1f}s", flush=True)
    order = {"main": 0, "params": 1}
    rows.sort(key=lambda r: (order[r["suite"]], r["instance"], r["label"], r["seed"]))
    suffix = "" if args.suites == "main,params" else "_" + args.suites.replace(",", "_")
    with (TABLES / f"runs{suffix}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (TABLES / f"history{suffix}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "evaluations", "seconds", "archive_hv"])
        w.writerows(hist)
    bad = sum(not r["validated"] for r in rows)
    print(f"done in {time.perf_counter() - t0:.0f}s; runs with validation errors: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
