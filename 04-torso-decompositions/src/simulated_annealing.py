"""Simulated annealing on permutations.

Energy: the normalised hypervolume of the current permutation's own front
(maximised). A neighbour with delta = score(new) - score(cur) >= 0 is always
accepted; a worse one with probability exp(delta / T).

Temperature: T0 is calibrated from the start, so that a median worsening move
is accepted with probability `p0` (default 0.5): T0 = -median(|delta|) / ln p0,
using `calibration` sampled neighbours (they count toward the budget).
Geometric cooling T_k = T0 * alpha^k, with alpha chosen so that T reaches
T0 * final_ratio exactly when the evaluation budget is used up. Stop criterion:
the budget (the temperature schedule is tied to it).
"""
from __future__ import annotations

import math
import random
import statistics
import time
from typing import Callable, Optional

from .graph import Graph
from .neighborhood import random_neighbor
from .objective import BudgetExhausted, Evaluator, RunResult

Init = Callable[[Graph, random.Random], list[int]]


def simulated_annealing(graph: Graph, init: Init, seed: int, budget: int, p0: float = 0.5,
                        final_ratio: float = 1e-3, calibration: int = 30,
                        weights: Optional[dict[str, float]] = None, name: str = "SA") -> RunResult:
    rng = random.Random(seed)
    ev = Evaluator(graph, budget)
    t0 = time.perf_counter()
    iterations = accepted = rejected = 0
    stopped_by = "budget"
    cur = init(graph, rng)
    prof = ev.evaluate(cur)
    score = ev.score(prof)
    initial_hv = ev.archive.hypervolume()
    T0 = T = None
    try:
        worse = []
        for _ in range(calibration):
            cand, _ = random_neighbor(cur, rng, prof, weights)
            d = ev.score(ev.evaluate(cand)) - score
            if d < 0:
                worse.append(-d)
        median = statistics.median(worse) if worse else 1e-6
        T0 = T = -median / math.log(p0)
        steps = max(1, ev.remaining)
        alpha = final_ratio ** (1.0 / steps)
        while True:
            cand, _ = random_neighbor(cur, rng, prof, weights)
            cprof = ev.evaluate(cand)
            cscore = ev.score(cprof)
            iterations += 1
            delta = cscore - score
            if delta >= 0 or rng.random() < math.exp(delta / T):
                cur, prof, score = cand, cprof, cscore
                accepted += 1
            else:
                rejected += 1
            T *= alpha
    except BudgetExhausted:
        pass
    return RunResult(
        algorithm=name, seed=seed, evaluations=ev.evaluations, valid_evaluations=ev.valid_evaluations,
        iterations=iterations, accepted=accepted, rejected=rejected, restarts=0,
        seconds=time.perf_counter() - t0, initial_hv=initial_hv, archive=ev.archive,
        history=ev.history, stopped_by=stopped_by,
        params={"p0": p0, "final_ratio": final_ratio, "T0": T0, "T_end": T, "init": init.__name__})
