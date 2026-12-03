"""Pareto dominance, non-dominated archive and hypervolume for the two
minimised objectives f = (width, t).

Hypervolume follows the official convention: reference point (n, n), and the
leaderboard score is  -HV  of the submitted points (lower = better). Here HV is
reported as a positive number (higher = better) and the official score as -HV.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

Point = tuple[int, int]  # (width, t), both minimised


def dominates(a: Point, b: Point) -> bool:
    """a dominates b: no worse in both objectives and better in at least one."""
    return a[0] <= b[0] and a[1] <= b[1] and a != b


def nondominated(points: Iterable[Point]) -> list[Point]:
    """Non-dominated subset (duplicates removed), sorted by width ascending."""
    best: list[Point] = []
    for p in sorted(set(points)):           # width asc, then t asc
        if not best or p[1] < best[-1][1]:  # strictly smaller t than every narrower point
            best.append(p)
    return best


def hypervolume(points: Iterable[Point], ref: Point) -> float:
    """Exact 2-D hypervolume of the region dominated by `points` and bounded by
    `ref`. Points that do not strictly dominate the reference contribute 0
    (pygmo would refuse such points; they never occur here because width <= 501
    < n and t <= n - 1 < n for the official instances)."""
    front = [p for p in nondominated(points) if p[0] < ref[0] and p[1] < ref[1]]
    hv = 0.0
    for i, (w, t) in enumerate(front):
        w_next = front[i + 1][0] if i + 1 < len(front) else ref[0]
        hv += (w_next - w) * (ref[1] - t)
    return hv


def best_subset(points: Sequence[Point], k: int, ref: Point) -> list[Point]:
    """Subset of at most k points with maximum hypervolume (exact dynamic
    programming over the sorted front, O(k m^2)). The official submission
    accepts at most 20 decision vectors."""
    front = [p for p in nondominated(points) if p[0] < ref[0] and p[1] < ref[1]]
    m = len(front)
    if m <= k:
        return front
    # f[j][i]: best HV using j points of which the first (narrowest) is front[i]
    neg = float("-inf")
    f = [[neg] * m for _ in range(k + 1)]
    nxt = [[-1] * m for _ in range(k + 1)]
    for i in range(m):
        f[1][i] = (ref[0] - front[i][0]) * (ref[1] - front[i][1])
    for j in range(2, k + 1):
        for i in range(m):
            w, t = front[i]
            for l in range(i + 1, m):
                if f[j - 1][l] == neg:
                    continue
                val = (front[l][0] - w) * (ref[1] - t) + f[j - 1][l]
                if val > f[j][i]:
                    f[j][i], nxt[j][i] = val, l
    i = max(range(m), key=lambda i: f[k][i])
    chosen, j = [], k
    while i != -1 and j >= 1:
        chosen.append(front[i])
        i, j = nxt[j][i], j - 1
    return chosen


@dataclass
class Archive:
    """External archive of non-dominated (width, t) points, each with one
    permutation that achieves it. Integer widths -> at most max_tw + 2 points."""

    n: int
    entries: dict[int, tuple[int, tuple[int, ...]]] = field(default_factory=dict)  # width -> (t, perm)

    def add(self, point: Point, perm: Sequence[int]) -> bool:
        w, t = point
        if any(w2 <= w and t2 <= t for w2, (t2, _) in self.entries.items()):
            return False
        for w2 in [w2 for w2, (t2, _) in self.entries.items() if w <= w2 and t <= t2]:
            del self.entries[w2]
        self.entries[w] = (t, tuple(perm))
        return True

    def add_front(self, front: Iterable[Point], perm: Sequence[int]) -> int:
        return sum(self.add(p, perm) for p in front)

    def points(self) -> list[Point]:
        return sorted((w, t) for w, (t, _) in self.entries.items())

    def hypervolume(self) -> float:
        return hypervolume(self.points(), (self.n, self.n))

    def solutions(self, points: Optional[Iterable[Point]] = None) -> list[list[int]]:
        """Decision vectors [p_1..p_n, t] for the given points (default: all)."""
        pts = self.points() if points is None else list(points)
        return [[*self.entries[w][1], t] for w, t in pts]
