"""Neighbourhood operators. Every operator returns a NEW list that is again a
permutation of the same vertices (only positions change), so feasibility of
the permutation part is preserved by construction.

  swap        exchange the vertices at positions i and j
  insert      remove the vertex at i and re-insert it at j
  reverse     reverse the segment p[i..j] (length <= max_segment)
  bottleneck  problem-specific: pick a vertex whose elimination degree defines
              the width for some threshold (a "step" of the profile) and move
              it to a random EARLIER position. Width(t) is a suffix maximum, so
              such a vertex is the bottleneck for every t up to its position;
              moving it out of those torsos is the only way to lower them.

The threshold t needs no operator in the profile-based methods (every t is
evaluated at once); the genetic algorithm mutates t with `mutate_t`.
"""
from __future__ import annotations

import random
from typing import Callable, Optional, Sequence

from .torso_evaluator import Profile

Perm = list[int]


def swap(p: Sequence[int], rng: random.Random, i: Optional[int] = None, j: Optional[int] = None) -> Perm:
    q = list(p)
    n = len(q)
    i = rng.randrange(n) if i is None else i
    j = rng.randrange(n) if j is None else j
    q[i], q[j] = q[j], q[i]
    return q


def insert(p: Sequence[int], rng: random.Random, i: Optional[int] = None, j: Optional[int] = None) -> Perm:
    q = list(p)
    n = len(q)
    i = rng.randrange(n) if i is None else i
    j = rng.randrange(n) if j is None else j
    v = q.pop(i)
    q.insert(j, v)
    return q


def local_insert(p: Sequence[int], rng: random.Random, window: int = 10) -> Perm:
    """Move one vertex by at most `window` positions (small, local change of
    the elimination order)."""
    n = len(p)
    i = rng.randrange(n)
    j = min(n - 1, max(0, i + rng.randint(-window, window)))
    return insert(p, rng, i, j)


def reverse(p: Sequence[int], rng: random.Random, max_segment: int = 50) -> Perm:
    q = list(p)
    n = len(q)
    length = rng.randint(2, max(2, min(max_segment, n)))
    i = rng.randrange(0, n - length + 1)
    q[i:i + length] = q[i:i + length][::-1]
    return q


def bottleneck_positions(prof: Profile) -> list[int]:
    """Positions s whose degree is the width for threshold s and is strictly
    larger than the width for s + 1 (the steps of the profile)."""
    ws = prof.widths()
    n = len(ws)
    return [s for s in range(n) if prof.degrees[s] == ws[s] and (s == n - 1 or ws[s] > ws[s + 1]) and ws[s] > 0]


def bottleneck(p: Sequence[int], rng: random.Random, prof: Optional[Profile] = None) -> Perm:
    if prof is None or prof.aborted:
        return insert(p, rng)
    cands = bottleneck_positions(prof)
    if not cands:
        return insert(p, rng)
    s = rng.choice(cands)
    return insert(p, rng, s, rng.randrange(0, s + 1))


OPERATORS: dict[str, Callable[..., Perm]] = {"swap": swap, "insert": insert, "local_insert": local_insert,
                                              "reverse": reverse, "bottleneck": bottleneck}
DEFAULT_WEIGHTS = {"swap": 1.0, "insert": 1.0, "local_insert": 0.0, "reverse": 1.0, "bottleneck": 1.0}


def random_neighbor(p: Sequence[int], rng: random.Random, prof: Optional[Profile] = None,
                    weights: Optional[dict[str, float]] = None) -> tuple[Perm, str]:
    weights = weights or DEFAULT_WEIGHTS
    names = [k for k, w in weights.items() if w > 0]
    name = rng.choices(names, weights=[weights[k] for k in names])[0]
    if name == "bottleneck":
        return bottleneck(p, rng, prof), name
    return OPERATORS[name](p, rng), name


def mutate_t(t: int, n: int, rng: random.Random, sigma: float = 0.05) -> int:
    """Gaussian step on t (std = sigma * n) with probability 0.8, otherwise a
    uniform reset; the result is clipped to 0..n-1."""
    if rng.random() < 0.8:
        t = int(round(t + rng.gauss(0, sigma * n)))
    else:
        t = rng.randrange(n)
    return min(n - 1, max(0, t))
