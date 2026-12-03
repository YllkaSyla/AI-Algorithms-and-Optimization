"""Seeded generators of Blocked N-Queens instances.

The number of blocked squares is exactly m = round(p * N^2), so instances with
the same (N, p) differ only in WHERE the blocks are, not how many there are.
Seeds are strings, which Python's `random.Random` hashes deterministically, so
every instance can be regenerated exactly.
"""
from __future__ import annotations

import random

from .board import Cell, Instance

DISTRIBUTIONS = ("uniform", "clustered", "diagonal")


def _rng(dist: str, n: int, p: float, seed: int) -> random.Random:
    return random.Random(f"{dist}|{n}|{p}|{seed}")


def _count(n: int, p: float) -> int:
    if not 0.0 <= p <= 1.0:
        raise ValueError("density p must be in [0, 1]")
    return round(p * n * n)


def uniform(n: int, p: float, seed: int = 0) -> Instance:
    """m squares chosen uniformly at random."""
    rng = _rng("uniform", n, p, seed)
    cells = [(r, c) for r in range(n) for c in range(n)]
    blocked = rng.sample(cells, _count(n, p))
    return Instance(n, frozenset(blocked), name=f"uniform_n{n}_p{p:.2f}_s{seed}")


def clustered(n: int, p: float, seed: int = 0) -> Instance:
    """Blocks grown as a few contiguous blobs: start from random centres, then
    repeatedly block a random free neighbour (8-neighbourhood) of a blocked square."""
    rng = _rng("clustered", n, p, seed)
    m = _count(n, p)
    blocked: list[Cell] = []
    chosen: set[Cell] = set()
    centres = max(1, round(m ** 0.5 / 2)) if m else 0
    while len(blocked) < min(centres, m):
        cell = (rng.randrange(n), rng.randrange(n))
        if cell not in chosen:
            chosen.add(cell)
            blocked.append(cell)
    while len(blocked) < m:
        r, c = rng.choice(blocked)
        nbrs = [
            (r + dr, c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr or dc) and 0 <= r + dr < n and 0 <= c + dc < n and (r + dr, c + dc) not in chosen
        ]
        if nbrs:
            cell = rng.choice(nbrs)
        else:  # blob is enclosed: start a new one
            free = [(i, j) for i in range(n) for j in range(n) if (i, j) not in chosen]
            cell = rng.choice(free)
        chosen.add(cell)
        blocked.append(cell)
    return Instance(n, frozenset(blocked), name=f"clustered_n{n}_p{p:.2f}_s{seed}")


def diagonal(n: int, p: float, seed: int = 0) -> Instance:
    """Blocks concentrated on the two main diagonal bands (|r-c| <= 1 or
    |r+c-(N-1)| <= 1); if the bands are full the rest is placed uniformly."""
    rng = _rng("diagonal", n, p, seed)
    m = _count(n, p)
    band = [(r, c) for r in range(n) for c in range(n) if abs(r - c) <= 1 or abs(r + c - (n - 1)) <= 1]
    rest = [(r, c) for r in range(n) for c in range(n) if (r, c) not in set(band)]
    if m <= len(band):
        blocked = rng.sample(band, m)
    else:
        blocked = band + rng.sample(rest, m - len(band))
    return Instance(n, frozenset(blocked), name=f"diagonal_n{n}_p{p:.2f}_s{seed}")


GENERATORS = {"uniform": uniform, "clustered": clustered, "diagonal": diagonal}


def generate(dist: str, n: int, p: float, seed: int = 0) -> Instance:
    return GENERATORS[dist](n, p, seed)


def blocked_row(n: int, row: int = 0) -> Instance:
    """Unsolvable by construction: one whole row is blocked."""
    return Instance(n, frozenset((row, c) for c in range(n)), name=f"blocked_row_n{n}")


def blocked_column(n: int, col: int = 0) -> Instance:
    """Unsolvable by construction: one whole column is blocked."""
    return Instance(n, frozenset((r, col) for r in range(n)), name=f"blocked_col_n{n}")
