"""Exact reference solver, used ONLY for verification.

This module is intentionally independent of the search code: it does not use
`State`, bitmasks or any heuristic. Constraint checks are written from scratch
with plain integer comparisons, so a bug in `state.py` cannot hide itself by
also appearing in the verifier.

Definitions (incremental formulation, rows filled in order 0..N-1):
  * a *prefix* is a tuple (c_0, ..., c_{k-1}) of columns for rows 0..k-1;
  * a prefix is *consistent* if it violates no constraint;
  * a prefix is *completable* if it extends to a full solution;
  * h*(prefix) = N - k if completable, +inf otherwise (unit cost per queen).
"""
from __future__ import annotations

import math
from typing import Optional

from .board import Instance


def _can_place(inst: Instance, prefix: tuple[int, ...], col: int) -> bool:
    """Can a queen go to (len(prefix), col) given the queens in `prefix`?"""
    row = len(prefix)
    if (row, col) in inst.blocked:
        return False
    for r, c in enumerate(prefix):
        if c == col or abs(c - col) == row - r:
            return False
    return True


def extensions(inst: Instance, prefix: tuple[int, ...]) -> list[int]:
    """Columns in which the next row can receive a queen."""
    return [c for c in range(inst.n) if _can_place(inst, prefix, c)]


def is_consistent(inst: Instance, prefix: tuple[int, ...]) -> bool:
    return all(_can_place(inst, prefix[:i], prefix[i]) for i in range(len(prefix)))


def solve_exact(inst: Instance) -> Optional[tuple[int, ...]]:
    """First solution in lexicographic order (plain backtracking), or None."""

    def rec(prefix: tuple[int, ...]) -> Optional[tuple[int, ...]]:
        if len(prefix) == inst.n:
            return prefix
        for c in extensions(inst, prefix):
            found = rec(prefix + (c,))
            if found is not None:
                return found
        return None

    return rec(())


def count_solutions(inst: Instance) -> int:
    def rec(prefix: tuple[int, ...]) -> int:
        if len(prefix) == inst.n:
            return 1
        return sum(rec(prefix + (c,)) for c in extensions(inst, prefix))

    return rec(())


def is_solvable(inst: Instance) -> bool:
    return solve_exact(inst) is not None


def enumerate_reachable(inst: Instance) -> dict[tuple[int, ...], bool]:
    """Map every consistent prefix (= every state A* can generate) to its
    completability. Computed bottom-up: a prefix is completable iff it is full
    or at least one child is completable. Exponential - small N only."""
    table: dict[tuple[int, ...], bool] = {}

    def rec(prefix: tuple[int, ...]) -> bool:
        if len(prefix) == inst.n:
            ok = True
        else:
            # Evaluate every child (no short-circuit) so all states are recorded.
            ok = False
            for c in extensions(inst, prefix):
                ok = rec(prefix + (c,)) or ok
        table[prefix] = ok
        return ok

    rec(())
    return table


def completable(inst: Instance, prefix: tuple[int, ...]) -> bool:
    if not is_consistent(inst, prefix):
        return False

    def rec(p: tuple[int, ...]) -> bool:
        return len(p) == inst.n or any(rec(p + (c,)) for c in extensions(inst, p))

    return rec(tuple(prefix))


def h_star(inst: Instance, prefix: tuple[int, ...]) -> float:
    """Exact optimal remaining cost."""
    return inst.n - len(prefix) if completable(inst, prefix) else math.inf
