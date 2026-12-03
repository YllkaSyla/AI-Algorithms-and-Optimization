"""NSGA-II (Deb et al., 2002) on the official chromosome x = (perm, t).

Unlike the single-solution methods, NSGA-II works directly with the official
objective vector f(x) = (width(perm, t), t) of each individual, without using
the fact that one evaluation determines every t. Each offspring costs one
evaluation; its full profile is still recorded in the shared archive (the
information is computed anyway), so all methods are compared on equal terms.

  population  `pop_size` individuals; initial permutations from `init`
              (randomised ties), initial t uniform in 0..n-1
  selection   binary tournament on (non-domination rank, crowding distance)
  crossover   order crossover OX1 on the permutation (keeps it a permutation),
              t taken from one parent at random; probability `p_cross`
  mutation    one neighbourhood move on the permutation (probability
              `p_mut`) and mutate_t on t (probability `p_mut_t`)
  survival    (mu + lambda): non-dominated sorting of parents + offspring,
              last front truncated by crowding distance (keeps diversity)
  stop        evaluation budget
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .graph import Graph
from .neighborhood import mutate_t, random_neighbor
from .objective import BudgetExhausted, Evaluator, RunResult

Init = Callable[[Graph, random.Random], list[int]]


@dataclass
class Individual:
    perm: list[int]
    t: int
    f: tuple[int, int] = (0, 0)
    rank: int = 0
    crowd: float = 0.0


def order_crossover(a: Sequence[int], b: Sequence[int], rng: random.Random) -> list[int]:
    """OX1: copy a[i:j] from parent a, fill the remaining positions with the
    missing vertices in the order in which they appear in parent b."""
    n = len(a)
    i, j = sorted(rng.sample(range(n + 1), 2))
    child: list[Optional[int]] = [None] * n
    child[i:j] = a[i:j]
    taken = set(a[i:j])
    fill = (v for v in b if v not in taken)
    for k in range(n):
        if child[k] is None:
            child[k] = next(fill)
    return child  # type: ignore[return-value]


def fast_non_dominated_sort(pop: list[Individual]) -> list[list[Individual]]:
    fronts: list[list[Individual]] = [[]]
    dominated_by: dict[int, list[int]] = {i: [] for i in range(len(pop))}
    count = [0] * len(pop)
    for i, p in enumerate(pop):
        for j, q in enumerate(pop):
            if i == j:
                continue
            if p.f[0] <= q.f[0] and p.f[1] <= q.f[1] and p.f != q.f:
                dominated_by[i].append(j)
            elif q.f[0] <= p.f[0] and q.f[1] <= p.f[1] and p.f != q.f:
                count[i] += 1
        if count[i] == 0:
            p.rank = 0
            fronts[0].append(p)
    idx = {id(p): i for i, p in enumerate(pop)}
    k = 0
    while fronts[k]:
        nxt = []
        for p in fronts[k]:
            for j in dominated_by[idx[id(p)]]:
                count[j] -= 1
                if count[j] == 0:
                    pop[j].rank = k + 1
                    nxt.append(pop[j])
        k += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(front: list[Individual]) -> None:
    for p in front:
        p.crowd = 0.0
    for m in range(2):
        front.sort(key=lambda p: p.f[m])
        lo, hi = front[0].f[m], front[-1].f[m]
        front[0].crowd = front[-1].crowd = float("inf")
        if hi == lo:
            continue
        for k in range(1, len(front) - 1):
            front[k].crowd += (front[k + 1].f[m] - front[k - 1].f[m]) / (hi - lo)


def _tournament(pop: list[Individual], rng: random.Random) -> Individual:
    a, b = rng.sample(pop, 2)
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    return a if a.crowd >= b.crowd else b


def nsga2(graph: Graph, init: Init, seed: int, budget: int, pop_size: int = 40,
          p_cross: float = 0.9, p_mut: float = 1.0, p_mut_t: float = 0.5,
          weights: Optional[dict[str, float]] = None, name: str = "NSGA-II") -> RunResult:
    rng = random.Random(seed)
    ev = Evaluator(graph, budget)
    n = graph.n
    t0 = time.perf_counter()
    generations = 0
    pop: list[Individual] = []
    initial_hv = 0.0

    def evaluate(ind: Individual) -> None:
        prof = ev.evaluate(ind.perm)
        ind.f = (prof.width(ind.t), ind.t)

    try:
        for _ in range(pop_size):
            ind = Individual(init(graph, rng), rng.randrange(n))
            evaluate(ind)
            pop.append(ind)
        initial_hv = ev.archive.hypervolume()
        for front in fast_non_dominated_sort(pop):
            crowding_distance(front)
        while True:
            offspring = []
            while len(offspring) < pop_size:
                a, b = _tournament(pop, rng), _tournament(pop, rng)
                if rng.random() < p_cross:
                    perm = order_crossover(a.perm, b.perm, rng)
                    t = rng.choice((a.t, b.t))
                else:
                    perm, t = list(a.perm), a.t
                if rng.random() < p_mut:
                    perm, _ = random_neighbor(perm, rng, None, weights)
                if rng.random() < p_mut_t:
                    t = mutate_t(t, n, rng)
                child = Individual(perm, t)
                evaluate(child)
                offspring.append(child)
            union = pop + offspring
            survivors: list[Individual] = []
            for front in fast_non_dominated_sort(union):
                crowding_distance(front)
                if len(survivors) + len(front) <= pop_size:
                    survivors += front
                else:
                    front.sort(key=lambda p: -p.crowd)
                    survivors += front[: pop_size - len(survivors)]
                    break
            pop = survivors
            generations += 1
    except BudgetExhausted:
        pass
    return RunResult(
        algorithm=name, seed=seed, evaluations=ev.evaluations, valid_evaluations=ev.valid_evaluations,
        iterations=generations, accepted=0, rejected=0, restarts=0, seconds=time.perf_counter() - t0,
        initial_hv=initial_hv, archive=ev.archive, history=ev.history, stopped_by="budget",
        params={"pop_size": pop_size, "p_cross": p_cross, "p_mut": p_mut, "p_mut_t": p_mut_t,
                "init": init.__name__}, population=pop_size)
