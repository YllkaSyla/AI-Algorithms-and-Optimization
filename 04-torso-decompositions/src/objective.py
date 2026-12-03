"""Counted objective function shared by all algorithms.

One EVALUATION = one run of the official elimination process for one
permutation (torso_evaluator.eliminate). It returns the profile, i.e. the
official objective vector (width(perm, t), t) for every t at once. Every
evaluated permutation feeds the same external archive, so all algorithms are
compared under the same budget and the same bookkeeping.

Scalar guidance for single-solution methods: the hypervolume of the
permutation's own front (reference (n, n)), divided by n^2. Hypervolume is a
Pareto-compliant indicator: if the profile of A dominates that of B, A's value
is at least B's. It is not a weighted sum - both objectives stay separate in
the archive and in all reports.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .graph import Graph
from .multiobjective import Archive, hypervolume
from .torso_evaluator import MAX_TW, Profile, eliminate


class BudgetExhausted(Exception):
    pass


@dataclass
class Evaluator:
    graph: Graph
    budget: int
    max_tw: int = MAX_TW
    history_every: int = 0          # 0 = automatic (about 100 points per run)
    evaluations: int = 0
    valid_evaluations: int = 0      # profiles that did not abort (width <= 500 somewhere)
    archive: Archive = field(init=False)
    history: list[tuple[int, float, float]] = field(default_factory=list)  # (evals, seconds, archive HV)
    _t0: float = field(default_factory=time.perf_counter)

    def __post_init__(self) -> None:
        self.archive = Archive(self.graph.n)
        if self.history_every <= 0:
            self.history_every = max(1, self.budget // 100)

    @property
    def ref(self) -> tuple[int, int]:
        return (self.graph.n, self.graph.n)

    @property
    def remaining(self) -> int:
        return self.budget - self.evaluations

    def evaluate(self, perm: Sequence[int]) -> Profile:
        if self.evaluations >= self.budget:
            raise BudgetExhausted
        prof = eliminate(self.graph, perm, self.max_tw)
        self.evaluations += 1
        if not prof.aborted:
            self.valid_evaluations += 1
            self.archive.add_front(prof.front(), perm)
        if self.evaluations % self.history_every == 0 or self.evaluations == self.budget:
            self.history.append((self.evaluations, time.perf_counter() - self._t0, self.archive.hypervolume()))
        return prof

    def score(self, prof: Profile) -> float:
        """Normalised HV of one profile (0 when the profile aborted)."""
        if prof.aborted:
            return 0.0
        n = self.graph.n
        return hypervolume(prof.front(), self.ref) / (n * n)


@dataclass
class RunResult:
    algorithm: str
    seed: int
    evaluations: int
    valid_evaluations: int
    iterations: int
    accepted: int
    rejected: int
    restarts: int
    seconds: float
    initial_hv: float
    archive: Archive
    history: list[tuple[int, float, float]]
    stopped_by: str               # "budget" | "patience" | ...
    params: dict = field(default_factory=dict)
    population: Optional[int] = None

    @property
    def hv(self) -> float:
        return self.archive.hypervolume()
