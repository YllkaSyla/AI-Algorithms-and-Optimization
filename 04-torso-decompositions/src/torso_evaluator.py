"""Independent, fast re-implementation of the official SpOC-3 torso evaluation.

Official procedure (`graph_torso_udp._perm2fitness`), reproduced exactly:
  for step, v in enumerate(perm):
      d_step = number of edges of v in the current working graph
      if step >= t:  width = max(width, d_step)
      if d_step > max_tw (500): width = max_tw + 1 and STOP (any step, even < t)
      connect all current neighbours of v pairwise (fill-in)
      delete v (and its edges) from the working graph
  fitness = [width, t]; a permutation with repeated entries gets [501, n].

Key observation used by the search: the degree sequence d_0..d_{n-1} does not
depend on t. One elimination therefore yields the width for EVERY threshold:
  width(perm, t) = max_{step >= t} d_step        (suffix maximum),
or max_tw + 1 for all t if the process stopped. This "profile" costs exactly
one official evaluation and is what the metaheuristics optimise.

Implementation: adjacency as integer bitmasks; eliminating v with neighbour
mask N updates each neighbour u with  adj[u] = (adj[u] | N) minus {u, v}.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .graph import Graph

MAX_TW = 500


@dataclass(frozen=True)
class Profile:
    """Result of eliminating one permutation."""

    degrees: tuple[int, ...]   # d_step for every step reached (all n unless aborted)
    aborted: bool = False      # True if some d_step exceeded max_tw
    max_tw: int = MAX_TW
    n: int = -1                # number of vertices (defaults to len(degrees))

    def __post_init__(self) -> None:
        if self.n < 0:
            object.__setattr__(self, "n", len(self.degrees))

    def width(self, t: int) -> int:
        """Official first objective for threshold t."""
        if self.aborted:
            return self.max_tw + 1
        return max(self.degrees[t:])

    def widths(self) -> list[int]:
        """width(t) for t = 0..n-1 (non-increasing in t)."""
        n = self.n
        if self.aborted:
            return [self.max_tw + 1] * n
        out, run = [0] * n, 0
        for i in range(n - 1, -1, -1):
            run = max(run, self.degrees[i])
            out[i] = run
        return out

    def front(self) -> list[tuple[int, int]]:
        """Non-dominated (width, t) points of this permutation: for every
        width value, the smallest threshold that achieves it."""
        ws = self.widths()
        pts, best_w = [], None
        for t, w in enumerate(ws):
            if best_w is None or w < best_w:
                pts.append((w, t))
                best_w = w
        return pts


def eliminate(graph: Graph, perm: Sequence[int], max_tw: int = MAX_TW) -> Profile:
    """Run the official elimination process once and record all degrees."""
    adj = list(graph.masks)
    degrees: list[int] = []
    for v in perm:
        nb = adj[v]
        d = nb.bit_count()
        degrees.append(d)
        if d > max_tw:
            return Profile(tuple(degrees), True, max_tw, graph.n)
        keep_out = ~((1 << v))
        rest = nb
        while rest:
            low = rest & -rest
            u = low.bit_length() - 1
            adj[u] = (adj[u] | nb) & keep_out & ~low
            rest ^= low
        adj[v] = 0
    return Profile(tuple(degrees), False, max_tw, graph.n)


def fitness(graph: Graph, x: Sequence[int], max_tw: int = MAX_TW) -> list[int]:
    """Same result as the official `fitness(x)` for every decision vector whose
    entries are vertex ids in range (the official code does not define the
    behaviour for out-of-range ids, so they raise here)."""
    x = [int(v) for v in x]
    perm, t = x[:-1], x[-1]
    if len(set(perm)) != len(perm):
        return [max_tw + 1, graph.n]
    if any(not 0 <= v < graph.n for v in perm):
        raise ValueError("vertex id out of range")
    prof = eliminate(graph, perm, max_tw)
    if prof.aborted:
        return [max_tw + 1, t]
    tail = prof.degrees[t:] if t >= 0 else prof.degrees
    return [max(tail, default=0), t]
