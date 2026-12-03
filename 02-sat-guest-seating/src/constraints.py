"""Logical definition of the constraints (independent of any CNF encoding).

Every constraint is a small immutable object that states WHAT must hold, in
terms of guest and table indices. cnf_encoding.py decides HOW it becomes
clauses.

    ExactlyOneTable(i)            sum_t x(i,t) = 1
    TableSize(t, k)               sum_i x(i,t) = k
    NotTogether(a, b)             for all t: not (x(a,t) and x(b,t))
    SameTable(members)            for all t: x(m1,t) <-> x(m2,t) <-> ...
    GenderBalance(t, men, lo, hi) lo <= sum_{i in men} x(i,t) <= hi
    SymmetryBreak(order)          optional: the k-th guest of `order` sits at a
                                  table with index <= k (sound, see below)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .instance import Instance


@dataclass(frozen=True)
class ExactlyOneTable:
    guest: int


@dataclass(frozen=True)
class TableSize:
    table: int
    size: int


@dataclass(frozen=True)
class NotTogether:
    a: int
    b: int


@dataclass(frozen=True)
class SameTable:
    members: tuple[int, ...]


@dataclass(frozen=True)
class GenderBalance:
    table: int
    men: tuple[int, ...]
    lo: int
    hi: int


@dataclass(frozen=True)
class GlobalGenderCount:
    """IMPLIED constraint: sum over tables of the men per table = total men.

    Every man sits at exactly one table, so this holds in every solution and
    adding it changes no answer. It is added because CDCL solvers cannot sum
    the ten per-table bounds by resolution: an instance with 61 men and at most
    6 per table is UNSAT for a counting reason that the plain formula hides
    (measured: TIMEOUT after 15 s without it). Encoded on the outputs of the
    per-table gender totalizers (totalizer encoding only)."""

    total_men: int


@dataclass(frozen=True)
class SymmetryBreak:
    """Tables are interchangeable. Take any solution and renumber its tables in
    the order in which they first appear along `order`; the result is again a
    solution, and in it the k-th guest of `order` sits at a table with index
    <= k (at most k+1 distinct tables can appear among the first k+1 guests).
    Hence adding "x(order[k], t) = false for t > k" never removes the last
    solution: SAT stays SAT and UNSAT stays UNSAT."""

    order: tuple[int, ...]


Constraint = Union[ExactlyOneTable, TableSize, NotTogether, SameTable, GenderBalance,
                   GlobalGenderCount, SymmetryBreak]


def merge_groups(inst: Instance) -> list[tuple[int, ...]]:
    """Transitive closure of the 'together' relation (union-find).

    If (A, B) and (B, C) must sit together, then {A, B, C} is one group."""
    idx = inst.index
    parent = list(range(inst.n_guests))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for grp in inst.together:
        first = find(idx[grp[0]])
        for gid in grp[1:]:
            other = find(idx[gid])
            if other != first:
                parent[other] = first
    classes: dict[int, list[int]] = {}
    for i in range(inst.n_guests):
        classes.setdefault(find(i), []).append(i)
    return sorted(tuple(c) for c in classes.values() if len(c) > 1)


def symmetry_order(inst: Instance) -> tuple[int, ...]:
    """Guests ordered by decreasing number of incompatibilities (ties: index).
    Constrained guests first, so the breaking acts where conflicts are dense
    (e.g. on the members of a pigeonhole clique)."""
    degree = [0] * inst.n_guests
    idx = inst.index
    for a, b in inst.incompatible:
        degree[idx[a]] += 1
        degree[idx[b]] += 1
    return tuple(sorted(range(inst.n_guests), key=lambda i: (-degree[i], i)))


def build_constraints(inst: Instance, symmetry_breaking: bool = False,
                      implied: bool = True) -> list[Constraint]:
    idx = inst.index
    lo, hi = inst.gender_bounds()
    men = tuple(inst.males())
    cons: list[Constraint] = [ExactlyOneTable(i) for i in range(inst.n_guests)]
    cons += [TableSize(t, inst.capacity) for t in range(inst.tables)]
    cons += [NotTogether(idx[a], idx[b]) for a, b in inst.incompatible]
    cons += [SameTable(g) for g in merge_groups(inst)]
    cons += [GenderBalance(t, men, lo, hi) for t in range(inst.tables)]
    if implied:
        cons.append(GlobalGenderCount(len(men)))
    if symmetry_breaking:
        cons.append(SymmetryBreak(symmetry_order(inst)))
    return cons


def obvious_conflicts(inst: Instance) -> list[str]:
    """Human-readable reasons that make an instance trivially UNSAT.

    Used only to EXPLAIN an UNSAT answer; satisfiability is always decided by
    the SAT solver, and an empty list does not mean the instance is SAT."""
    reasons = []
    lo, hi = inst.gender_bounds()
    n_men = len(inst.males())
    if lo > hi:
        reasons.append(f"no gender split of {inst.capacity} seats satisfies "
                       f"|M - F| <= {inst.max_gender_difference}")
    if not inst.tables * lo <= n_men <= inst.tables * hi:
        reasons.append(f"{n_men} men cannot be spread over {inst.tables} tables with "
                       f"{lo}..{hi} men each (total must be in {inst.tables * lo}..{inst.tables * hi})")
    n_women = inst.n_guests - n_men
    w_lo, w_hi = inst.capacity - hi, inst.capacity - lo
    if not inst.tables * w_lo <= n_women <= inst.tables * w_hi:
        reasons.append(f"{n_women} women cannot be spread over {inst.tables} tables with "
                       f"{w_lo}..{w_hi} women each")
    pairs = {frozenset(p) for p in inst.incompatible}
    idx_to_id = [g.id for g in inst.guests]
    for grp in merge_groups(inst):
        ids = [idx_to_id[i] for i in grp]
        if len(grp) > inst.capacity:
            reasons.append(f"together-group of {len(grp)} guests exceeds table capacity "
                           f"{inst.capacity}: {ids}")
        bad = [sorted(p) for p in pairs if p <= set(ids)]
        if bad:
            reasons.append(f"incompatible pair(s) {bad} must also sit together")
        g_men = sum(inst.guests[i].gender == "M" for i in grp)
        if g_men > hi or len(grp) - g_men > inst.capacity - lo:
            reasons.append(f"together-group {ids} alone violates the gender bounds")
    return reasons
