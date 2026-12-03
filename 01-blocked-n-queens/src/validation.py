"""Independent validation of a candidate solution.

Each of the five validity conditions is checked separately and reported with a
human-readable message, so a test can tell exactly which condition failed.
The checks are deliberately naive (pairwise) and share no code with the search.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from .board import Cell, Instance


def validate(inst: Instance, queens: Iterable[Cell]) -> list[str]:
    """Return the list of violated conditions (empty list <=> valid solution)."""
    qs = [tuple(q) for q in queens]
    n = inst.n
    errors: list[str] = []

    if len(qs) != n:
        errors.append(f"expected {n} queens, found {len(qs)}")
    if len(set(qs)) != len(qs):
        errors.append("two queens occupy the same square")

    outside = [q for q in qs if not (0 <= q[0] < n and 0 <= q[1] < n)]
    if outside:
        errors.append(f"queens outside the board: {outside}")

    rows = Counter(r for r, _ in qs)
    bad_rows = sorted(r for r in range(n) if rows.get(r, 0) != 1)
    if bad_rows:
        errors.append(f"rows without exactly one queen: {bad_rows}")

    cols = Counter(c for _, c in qs)
    bad_cols = sorted(c for c in range(n) if cols.get(c, 0) != 1)
    if bad_cols:
        errors.append(f"columns without exactly one queen: {bad_cols}")

    diag = [
        (a, b)
        for i, a in enumerate(qs)
        for b in qs[i + 1:]
        if a != b and abs(a[0] - b[0]) == abs(a[1] - b[1])
    ]
    if diag:
        errors.append(f"diagonal attacks: {diag}")

    on_block = sorted(q for q in qs if q in inst.blocked)
    if on_block:
        errors.append(f"queens on blocked squares: {on_block}")

    return errors


def is_valid(inst: Instance, queens: Iterable[Cell]) -> bool:
    return not validate(inst, queens)
