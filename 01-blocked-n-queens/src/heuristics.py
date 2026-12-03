"""Heuristic functions h(s) for the incremental Blocked N-Queens formulation.

Notation: s = (c_0, ..., c_{k-1}), U = {k, ..., N-1} (unassigned rows),
D_r(s) = non-blocked columns of row r not attacked by any placed queen.

Exact remaining cost (unit cost per queen):
    h*(s) = N - k   if s can be completed to a solution
    h*(s) = +inf    otherwise
Hence an admissible h must satisfy h(s) <= N - k on every completable state and
may return +inf only on states that provably cannot be completed.

Every heuristic has the signature  h(state, instance) -> float  (math.inf allowed).
"""
from __future__ import annotations

import math
from typing import Callable

from .board import Instance
from .state import State, iter_bits

INF = math.inf
Heuristic = Callable[[State, Instance], float]


def h1_remaining_queens(state: State, inst: Instance) -> float:
    """h1(s) = N - k.  Admissible and consistent; uninformed (f is constant)."""
    return inst.n - state.k


def h2_forward_checking(state: State, inst: Instance) -> float:
    """h2(s) = +inf if some unassigned row has an empty domain, else N - k.

    Admissible: domains only shrink along a path, so an empty D_r can never be
    filled again -> h*(s) = +inf.  Consistent: D_r(s') is a subset of D_r(s).
    """
    for r in range(state.k, inst.n):
        if state.domain_mask(r, inst) == 0:
            return INF
    return inst.n - state.k


def h3_domain_tightness(state: State, inst: Instance) -> float:
    """h3(s) = sum_{r in U} N / |D_r(s)|  (+inf if some |D_r| = 0).

    Each term is >= 1 because |D_r| <= N, so h3 >= N - k, with equality only
    when every remaining domain is full. NOT admissible (see README for a
    counterexample); it rewards states that leave the remaining rows many options.
    """
    n = inst.n
    total = 0.0
    for r in range(state.k, n):
        size = state.domain_mask(r, inst).bit_count()
        if size == 0:
            return INF
        total += n / size
    return total


def max_bipartite_matching(domains: list[int]) -> int:
    """Size of a maximum matching between rows (list positions) and columns
    (bits of each domain mask). Kuhn's augmenting-path algorithm, O(V * E)."""
    match_of_col: dict[int, int] = {}

    def try_augment(row: int, seen: set[int]) -> bool:
        for col in iter_bits(domains[row]):
            if col in seen:
                continue
            seen.add(col)
            if col not in match_of_col or try_augment(match_of_col[col], seen):
                match_of_col[col] = row
                return True
        return False

    return sum(1 for row in range(len(domains)) if try_augment(row, set()))


def h_adm_matching(state: State, inst: Instance) -> float:
    """h_adm(s) = +inf if the rows U cannot be matched to distinct columns using
    only cells of their domains (diagonal constraints among unassigned rows are
    relaxed), else N - k.

    Admissible: every completion of s is a perfect matching of this relaxation,
    so "no perfect matching" implies "not completable" (h* = +inf).
    Dominates h2: an empty domain makes a perfect matching impossible.
    """
    domains = state.remaining_domains(inst)
    if any(d == 0 for d in domains):
        return INF
    if max_bipartite_matching(domains) < len(domains):
        return INF
    return inst.n - state.k


HEURISTICS: dict[str, Heuristic] = {
    "h1": h1_remaining_queens,
    "h2": h2_forward_checking,
    "h3": h3_domain_tightness,
    "h_adm": h_adm_matching,
}

ADMISSIBLE_BY_THEORY = {"h1": True, "h2": True, "h3": False, "h_adm": True}
