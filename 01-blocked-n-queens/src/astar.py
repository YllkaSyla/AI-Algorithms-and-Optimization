"""A* search for Blocked N-Queens (incremental, row-by-row formulation).

Priority key of a frontier entry:  (f, -g, tb, counter)
  * f = g + h  is the primary key (A*);
  * -g         prefers deeper nodes among equal f  (same rule for ALL heuristics);
  * tb         optional secondary tie-breaker; 0 unless a `tiebreak` function is
               passed explicitly (used only for a separately labelled variant);
  * counter    insertion order, makes the search fully deterministic.

Nodes whose heuristic value is +inf are provably dead (no admissible heuristic
in this project returns +inf otherwise) and are not inserted into the frontier;
they are counted as `pruned`.  The goal test is applied when a node is removed
from the frontier (classic A*), not when it is generated.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

from .board import Cell, Instance
from .heuristics import Heuristic
from .state import State

SOLVED = "SOLVED"
UNSOLVABLE = "UNSOLVABLE"  # frontier exhausted: proven that no solution exists
LIMIT = "LIMIT"            # stopped by the expansion or time limit


@dataclass
class SearchStats:
    generated: int = 0     # consistent successors created
    pruned: int = 0        # generated successors with h = +inf (discarded)
    visited: int = 0       # distinct states discovered (incl. the initial state)
    expanded: int = 0      # nodes removed from the frontier and expanded
    dup_skips: int = 0     # duplicates detected (0 expected: the space is a tree)
    max_frontier: int = 0  # peak size of the priority queue
    time_s: float = 0.0


@dataclass
class SearchResult:
    status: str
    solution: Optional[tuple[int, ...]]
    stats: SearchStats = field(default_factory=SearchStats)
    heuristic: str = ""

    @property
    def cost(self) -> Optional[int]:
        """g of the goal state = number of placed queens (= N when solved)."""
        return None if self.solution is None else len(self.solution)

    @property
    def queens(self) -> list[Cell]:
        return [] if self.solution is None else list(enumerate(self.solution))

    def path(self) -> list[Cell]:
        """Sequence of actions place(row, col) from the empty board to the goal.
        In this formulation every prefix of the goal is an ancestor state, so
        the path is recovered directly from the goal state."""
        return self.queens

    def to_row(self) -> dict:
        row = {"heuristic": self.heuristic, "status": self.status, "cost": self.cost}
        row.update(asdict(self.stats))
        return row


def astar(
    inst: Instance,
    h: Heuristic,
    *,
    tiebreak: Optional[Callable[[State, Instance], float]] = None,
    max_expansions: Optional[int] = None,
    time_limit: Optional[float] = None,
    name: str = "",
) -> SearchResult:
    stats = SearchStats()
    t0 = time.perf_counter()
    counter = itertools.count()

    def finish(status: str, solution: Optional[tuple[int, ...]]) -> SearchResult:
        stats.visited = len(best_g)
        stats.time_s = time.perf_counter() - t0
        return SearchResult(status, solution, stats, name or getattr(h, "__name__", ""))

    start = State()
    best_g: dict[State, int] = {start: 0}
    h0 = h(start, inst)
    if h0 == math.inf:
        return finish(UNSOLVABLE, None)

    tb0 = tiebreak(start, inst) if tiebreak else 0
    open_heap: list[tuple[float, int, float, int, State]] = [(h0, 0, tb0, next(counter), start)]
    closed: set[State] = set()
    stats.max_frontier = 1

    while open_heap:
        _f, neg_g, _tb, _c, s = heapq.heappop(open_heap)
        g = -neg_g
        if s in closed:  # stale entry
            stats.dup_skips += 1
            continue
        if s.is_goal(inst.n):
            return finish(SOLVED, s.cols)

        # Limits bound the number of EXPANSIONS, so they are checked only when a
        # node is about to be expanded: a goal already at the top of the
        # frontier is still returned even if the budget is exactly used up.
        if max_expansions is not None and stats.expanded >= max_expansions:
            return finish(LIMIT, None)
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            return finish(LIMIT, None)

        closed.add(s)
        stats.expanded += 1
        for child in s.successors(inst):
            stats.generated += 1
            g2 = g + 1
            if child in closed or g2 >= best_g.get(child, math.inf):
                stats.dup_skips += 1
                continue
            hv = h(child, inst)
            if hv == math.inf:
                stats.pruned += 1
                continue
            best_g[child] = g2
            tb = tiebreak(child, inst) if tiebreak else 0
            heapq.heappush(open_heap, (g2 + hv, -g2, tb, next(counter), child))
        if len(open_heap) > stats.max_frontier:
            stats.max_frontier = len(open_heap)

    return finish(UNSOLVABLE, None)
