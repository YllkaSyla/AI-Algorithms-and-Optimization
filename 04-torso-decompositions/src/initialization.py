"""Initial permutations.

  random_permutation   uniform shuffle. On `medium` and `hard` a random order
                       makes some vertex reach degree > 500 during the
                       elimination, so the whole vector is scored 501 (measured).
  min_degree_order     greedy minimum-degree elimination ordering: repeatedly
                       eliminate a vertex of smallest CURRENT degree in the
                       working (filled) graph, ties broken at random. A classic
                       heuristic for elimination orderings of small width, so it
                       gives valid starting points on all three instances.
  min_fill_order       greedy minimum-fill: eliminate the vertex whose
                       elimination adds the fewest new edges (ties: degree, then
                       random). Slower, usually narrower orderings.
"""
from __future__ import annotations

import heapq
import random

from .graph import Graph


def random_permutation(graph: Graph, rng: random.Random) -> list[int]:
    perm = list(range(graph.n))
    rng.shuffle(perm)
    return perm


def _eliminate_vertex(adj: list[int], v: int) -> int:
    nb = adj[v]
    rest = nb
    while rest:
        low = rest & -rest
        u = low.bit_length() - 1
        adj[u] = (adj[u] | nb) & ~low & ~(1 << v)
        rest ^= low
    adj[v] = 0
    return nb


def min_degree_order(graph: Graph, rng: random.Random) -> list[int]:
    """Lazy-deletion heap keyed by (current degree, random tie-breaker)."""
    adj = list(graph.masks)
    alive = [True] * graph.n
    deg = [a.bit_count() for a in adj]
    tie = [rng.random() for _ in range(graph.n)]
    heap = [(deg[v], tie[v], v) for v in range(graph.n)]
    heapq.heapify(heap)
    order = []
    while heap:
        d, _, v = heapq.heappop(heap)
        if not alive[v] or d != deg[v]:
            continue  # stale entry
        nb = _eliminate_vertex(adj, v)
        alive[v] = False
        order.append(v)
        rest = nb
        while rest:
            low = rest & -rest
            u = low.bit_length() - 1
            deg[u] = adj[u].bit_count()
            heapq.heappush(heap, (deg[u], tie[u], u))
            rest ^= low
    return order


def _fill(adj: list[int], v: int) -> int:
    """Number of edges eliminating v would add."""
    nb, missing, rest = adj[v], 0, adj[v]
    while rest:
        low = rest & -rest
        u = low.bit_length() - 1
        missing += (nb & ~adj[u] & ~low).bit_count()
        rest ^= low
    return missing // 2


def min_fill_order(graph: Graph, rng: random.Random) -> list[int]:
    adj = list(graph.masks)
    alive = set(range(graph.n))
    fill = {v: _fill(adj, v) for v in alive}
    tie = {v: rng.random() for v in alive}
    order = []
    while alive:
        v = min(alive, key=lambda x: (fill[x], adj[x].bit_count(), tie[x]))
        nb = _eliminate_vertex(adj, v)
        alive.discard(v)
        order.append(v)
        # fill values change for the neighbours and their neighbours
        touched = nb
        rest = nb
        while rest:
            low = rest & -rest
            touched |= adj[low.bit_length() - 1]
            rest ^= low
        rest = touched & ~(1 << v)
        while rest:
            low = rest & -rest
            u = low.bit_length() - 1
            if u in alive:
                fill[u] = _fill(adj, u)
            rest ^= low
    return order


INITIALIZERS = {"random": random_permutation, "min_degree": min_degree_order, "min_fill": min_fill_order}
