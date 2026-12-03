"""Independent validation of reported solutions.

This module shares no code with torso_evaluator.py or the search. It computes
the width the way the official README *describes* it - orient every edge by
the permutation, add fill edges, take the maximum out-degree inside the torso -
but with a different algorithm: symbolic elimination with parent propagation
(Rose, Tarjan & Lueker 1976). Processing vertices in permutation order, the
out-set of u is passed, without its earliest member p, to that member p. This
yields exactly the filled graph of the "connect all out-neighbours" rule,
while touching every fill edge only once.

The 500-cap of the official evaluator is applied as well: if any vertex (in
the torso or not) has out-degree > 500, the width is 501.
"""
from __future__ import annotations

from typing import Iterable, Sequence

from .graph import Graph
from .multiobjective import hypervolume, nondominated
from .solution import chromosome_errors


def out_degrees(graph: Graph, perm: Sequence[int]) -> list[int]:
    """Out-degree of every vertex (in permutation order) in the filled graph."""
    pos = {v: i for i, v in enumerate(perm)}
    out: dict[int, set[int]] = {v: {u for u in graph.adjacency[v] if pos[u] > pos[v]} for v in perm}
    degrees = []
    for v in perm:
        o = out[v]
        degrees.append(len(o))
        if o:
            parent = min(o, key=pos.__getitem__)
            out[parent].update(o - {parent})
    return degrees


def width(graph: Graph, perm: Sequence[int], t: int, max_tw: int = 500) -> int:
    d = out_degrees(graph, perm)
    if max(d) > max_tw:
        return max_tw + 1
    return max(d[t:])


def validate_solution(graph: Graph, x: Sequence[int], claimed: tuple[int, int] | None = None) -> list[str]:
    """Hard-constraint check + recomputation of the objective vector."""
    errors = chromosome_errors(list(x), graph.n)
    if errors:
        return errors
    perm, t = list(x[:-1]), x[-1]
    f = (width(graph, perm, t), t)
    if f[0] > 500:
        errors.append("some vertex exceeds the official width cap of 500 (scored as 501)")
    if claimed is not None and tuple(claimed) != f:
        errors.append(f"claimed objectives {tuple(claimed)} but recomputed {f}")
    return errors


def validate_front(graph: Graph, vectors: Iterable[Sequence[int]], claimed: Iterable[tuple[int, int]]) -> list[str]:
    """Every vector valid, objectives as claimed, and the set mutually non-dominated."""
    errors: list[str] = []
    pts = []
    for k, (x, c) in enumerate(zip(vectors, claimed)):
        errs = validate_solution(graph, x, c)
        errors += [f"solution {k}: {e}" for e in errs]
        pts.append(tuple(c))
    if len(nondominated(pts)) != len(set(pts)):
        errors.append("the reported set contains dominated points")
    return errors


def official_score(points: Iterable[tuple[int, int]], n: int) -> float:
    """Leaderboard convention: -hypervolume with reference point (n, n)."""
    return -hypervolume(points, (n, n))
