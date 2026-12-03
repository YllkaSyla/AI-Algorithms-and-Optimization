"""Hill climbing and random-restart hill climbing on permutations.

Acceptance: the normalised hypervolume of the permutation's own front
(Evaluator.score). The neighbourhood has ~n^2 members, so it is SAMPLED
(stochastic first-improvement): a random neighbour is evaluated and accepted if
its score is not worse (sideways moves allowed, which lets the search drift
across the large plateaus of equal width). A climb stops when `patience`
consecutive evaluations bring no STRICT improvement (a sampled local optimum),
or when the budget is exhausted.

Random-restart HC starts a new climb from a fresh initial permutation after
every stop, until the budget is used. All evaluated permutations feed the
shared archive, which forms the final Pareto front.
"""
from __future__ import annotations

import random
import time
from typing import Callable, Optional, Sequence

from .graph import Graph
from .neighborhood import random_neighbor
from .objective import BudgetExhausted, Evaluator, RunResult

Init = Callable[[Graph, random.Random], list[int]]


def _climb(ev: Evaluator, start: Sequence[int], rng: random.Random, patience: int,
           weights: Optional[dict[str, float]], counters: dict) -> None:
    cur = list(start)
    prof = ev.evaluate(cur)
    if counters.get("initial_hv") is None:
        counters["initial_hv"] = ev.archive.hypervolume()
    score = ev.score(prof)
    stale = 0
    while stale < patience:
        cand, _ = random_neighbor(cur, rng, prof, weights)
        cprof = ev.evaluate(cand)
        cscore = ev.score(cprof)
        counters["iterations"] += 1
        if cscore >= score:
            stale = 0 if cscore > score else stale + 1
            cur, prof, score = cand, cprof, cscore
            counters["accepted"] += 1
        else:
            stale += 1
            counters["rejected"] += 1


def heuristic_sampling(graph: Graph, init: Init, seed: int, budget: int, name: str = "MD-sampling") -> RunResult:
    """Baseline without local moves: evaluate fresh initial permutations (e.g.
    min-degree orders with random tie-breaking) until the budget is used."""
    rng = random.Random(seed)
    ev = Evaluator(graph, budget)
    t0 = time.perf_counter()
    initial_hv = None
    try:
        while True:
            ev.evaluate(init(graph, rng))
            if initial_hv is None:
                initial_hv = ev.archive.hypervolume()
    except BudgetExhausted:
        pass
    return RunResult(algorithm=name, seed=seed, evaluations=ev.evaluations, valid_evaluations=ev.valid_evaluations,
                     iterations=ev.evaluations, accepted=0, rejected=0, restarts=ev.evaluations - 1,
                     seconds=time.perf_counter() - t0, initial_hv=initial_hv or 0.0, archive=ev.archive,
                     history=ev.history, stopped_by="budget", params={"init": init.__name__})


def hill_climbing(graph: Graph, init: Init, seed: int, budget: int, patience: int = 300,
                  restarts: bool = False, weights: Optional[dict[str, float]] = None,
                  name: Optional[str] = None) -> RunResult:
    rng = random.Random(seed)
    ev = Evaluator(graph, budget)
    t0 = time.perf_counter()
    counters = {"iterations": 0, "accepted": 0, "rejected": 0, "initial_hv": None}
    n_restarts, stopped_by = 0, "patience"
    try:
        while True:
            _climb(ev, init(graph, rng), rng, patience, weights, counters)
            if not restarts:
                break
            n_restarts += 1
    except BudgetExhausted:
        stopped_by = "budget"
    initial_hv = counters["initial_hv"]
    return RunResult(
        algorithm=name or ("RRHC" if restarts else "HC"), seed=seed, evaluations=ev.evaluations,
        valid_evaluations=ev.valid_evaluations, iterations=counters["iterations"],
        accepted=counters["accepted"], rejected=counters["rejected"], restarts=n_restarts,
        seconds=time.perf_counter() - t0, initial_hv=initial_hv or 0.0, archive=ev.archive,
        history=ev.history, stopped_by=stopped_by,
        params={"patience": patience, "restarts": restarts, "init": init.__name__})
