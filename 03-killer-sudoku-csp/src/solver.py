"""Backtracking search for the Killer Sudoku CSP with configurable strategies.

Configuration = variable ordering x value ordering x inference:
  var_order  "static" (row-major) | "mrv" (+ Degree tie-break)
  value_order "natural" | "lcv"
  inference  "none" - check each value against the current assignment only
             "fc"   - forward checking after every assignment
             "mac"  - forward checking + propagation to a fixpoint: arc
                      consistency for X != Y and generalized arc consistency for
                      every cage (maintaining arc consistency, MAC)

Statistics
  nodes        search nodes (calls of the recursive search, incl. the root)
  assignments  variable assignments made
  backtracks   assignments that were undone (their subtree held no solution,
               or inference detected a dead end)
  checks       elementary constraint tests (see constraints.py)
  prunings     domain values removed by inference
Search stops at the requested number of solutions, or when the node or time
limit is reached (status LIMIT - never interpreted as "no solution").
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from . import heuristics as H
from .board import Puzzle
from .constraints import bit, popcount, values
from .csp import KillerCSP

SOLVED, NO_SOLUTION, LIMIT = "SOLVED", "NO_SOLUTION", "LIMIT"


@dataclass(frozen=True)
class Config:
    name: str
    var_order: str = "static"
    use_degree: bool = False
    value_order: str = "natural"
    inference: str = "none"


CONFIGS: dict[str, Config] = {c.name: c for c in [
    Config("BT"),
    Config("BT+MRV", "mrv", True),
    Config("BT+MRV+LCV", "mrv", True, "lcv"),
    Config("BT+MRV+FC", "mrv", True, "natural", "fc"),
    Config("BT+MRV+LCV+FC", "mrv", True, "lcv", "fc"),
    Config("BT+MRV+LCV+MAC", "mrv", True, "lcv", "mac"),
]}
DEFAULT = "BT+MRV+LCV+MAC"


@dataclass
class Stats:
    nodes: int = 0
    assignments: int = 0
    backtracks: int = 0
    checks: int = 0
    prunings: int = 0
    time_s: float = 0.0


@dataclass
class SolveResult:
    status: str
    solutions: list[tuple[int, ...]]
    stats: Stats
    config: str
    exhausted: bool             # the whole search space was explored
    max_solutions: int

    @property
    def solution(self) -> Optional[tuple[int, ...]]:
        return self.solutions[0] if self.solutions else None

    @property
    def uniqueness(self) -> str:
        """'none' | 'unique' | 'multiple' | 'unknown' (only meaningful when at
        least two solutions were requested)."""
        if len(self.solutions) >= 2:
            return "multiple"
        if not self.exhausted:
            return "unknown"
        return "none" if not self.solutions else "unique"


class _Stop(Exception):
    pass


class Solver:
    def __init__(self, puzzle: Puzzle, config: Config | str = DEFAULT):
        self.csp = KillerCSP(puzzle)
        self.config = CONFIGS[config] if isinstance(config, str) else config

    # ------------------------------------------------------------ consistency
    def _consistent(self, x: int, v: int, assignment: list[int], stats: Stats) -> bool:
        """Test x = v against every constraint that involves x (no inference)."""
        for y in self.csp.peers[x]:
            if assignment[y]:
                stats.checks += 1
                if assignment[y] == v:
                    return False
        return self.csp.cages[self.csp.cage_of[x]].consistent_value(x, v, assignment, stats)

    def _legal(self, x: int, domains: list[int], assignment: list[int], stats: Stats) -> int:
        return sum(bit(v) for v in values(domains[x]) if self._consistent(x, v, assignment, stats))

    # ------------------------------------------------------------ inference
    def _forward_check(self, x: int, v: int, domains: list[int], assignment: list[int],
                       stats: Stats) -> Optional[list[int]]:
        """Remove v from unassigned peers, then filter x's cage. Returns the list
        of cells whose domain changed, or None on a wipe-out."""
        b = bit(v)
        changed = []
        for y in self.csp.peers[x]:
            if not assignment[y]:
                stats.checks += 1
                if domains[y] & b:
                    domains[y] &= ~b
                    stats.prunings += 1
                    if not domains[y]:
                        return None
                    changed.append(y)
        cage_changed = self.csp.cages[self.csp.cage_of[x]].forward_check(domains, assignment, stats)
        if cage_changed is None:
            return None
        return changed + cage_changed

    def _propagate(self, dirty: list[int], domains: list[int], assignment: list[int],
                   stats: Stats) -> bool:
        """Fixpoint of (a) AC on X != Y: a singleton domain {a} removes a from all
        unassigned peers, and (b) GAC on every cage that contains a changed cell.
        Cells and cages are queued separately, so a cage is revised once per
        wave instead of once per changed cell."""
        cage_of = self.csp.cage_of
        cells: deque[int] = deque()
        cages: deque[int] = deque()
        in_cells: set[int] = set()
        in_cages: set[int] = set()

        def note(y: int) -> None:
            if not assignment[y] and popcount(domains[y]) == 1 and y not in in_cells:
                in_cells.add(y)
                cells.append(y)
            if cage_of[y] not in in_cages:
                in_cages.add(cage_of[y])
                cages.append(cage_of[y])

        for y in dirty:
            note(y)
        while cells or cages:
            if cells:
                x = cells.popleft()
                in_cells.discard(x)
                if assignment[x] or popcount(domains[x]) != 1:
                    continue
                b = domains[x]
                for y in self.csp.peers[x]:
                    if not assignment[y]:
                        stats.checks += 1
                        if domains[y] & b:
                            domains[y] &= ~b
                            stats.prunings += 1
                            if not domains[y]:
                                return False
                            note(y)
            else:
                k = cages.popleft()
                in_cages.discard(k)
                res = self.csp.cages[k].gac(domains, assignment, stats)
                if res is None:
                    return False
                for y in res:
                    note(y)
        return True

    def _root_domains(self, stats: Stats) -> Optional[list[int]]:
        d = self.csp.initial_domains()
        empty = [0] * self.csp.num_vars
        if self.config.inference == "fc":
            for cage in self.csp.cages:  # initial cage filtering (no assignment yet)
                if cage.forward_check(d, empty, stats) is None:
                    return None
        elif self.config.inference == "mac":
            if not self._propagate(list(range(self.csp.num_vars)), d, empty, stats):
                return None
        return d

    # ------------------------------------------------------------ search
    def solve(self, max_solutions: int = 1, node_limit: Optional[int] = None,
              time_limit: Optional[float] = None) -> SolveResult:
        cfg, csp = self.config, self.csp
        stats = Stats()
        solutions: list[tuple[int, ...]] = []
        t0 = time.perf_counter()
        assignment = [0] * csp.num_vars
        deadline = None if time_limit is None else t0 + time_limit

        def search(domains: list[int]) -> None:
            stats.nodes += 1
            if node_limit is not None and stats.nodes > node_limit:
                raise _Stop
            if deadline is not None and stats.nodes % 256 == 0 and time.perf_counter() > deadline:
                raise _Stop
            unassigned = [x for x in range(csp.num_vars) if not assignment[x]]
            if not unassigned:
                solutions.append(tuple(assignment))
                if len(solutions) >= max_solutions:
                    raise _Found
                return

            if cfg.inference == "none" and (cfg.var_order == "mrv" or cfg.value_order == "lcv"):
                options = list(domains)
                for x in unassigned:
                    options[x] = self._legal(x, domains, assignment, stats)
            else:
                options = domains

            if cfg.var_order == "mrv":
                x = H.select_mrv(csp, unassigned, options, assignment, cfg.use_degree)
            else:
                x = H.select_static(csp, unassigned, options)
            order = H.order_lcv if cfg.value_order == "lcv" else H.order_natural
            for v in order(csp, x, options, assignment):
                if cfg.inference == "none" and options is domains and not self._consistent(x, v, assignment, stats):
                    continue
                assignment[x] = v
                stats.assignments += 1
                if cfg.inference == "none":
                    search(domains)
                else:
                    child = list(domains)
                    child[x] = bit(v)
                    changed = self._forward_check(x, v, child, assignment, stats)
                    ok = changed is not None
                    if ok and cfg.inference == "mac":
                        ok = self._propagate(changed + [x], child, assignment, stats)
                    if ok:
                        search(child)
                assignment[x] = 0
                stats.backtracks += 1

        exhausted = False
        status = LIMIT
        try:
            root = self._root_domains(stats)
            if root is not None:
                search(root)
            exhausted = True
        except _Found:
            pass
        except _Stop:
            pass
        stats.time_s = time.perf_counter() - t0
        if solutions:
            status = SOLVED
        elif exhausted:
            status = NO_SOLUTION
        return SolveResult(status, solutions, stats, cfg.name, exhausted, max_solutions)


class _Found(Exception):
    pass


def solve(puzzle: Puzzle, config: Config | str = DEFAULT, **kw) -> SolveResult:
    return Solver(puzzle, config).solve(**kw)
