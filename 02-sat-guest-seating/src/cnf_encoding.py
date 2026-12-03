"""Translation of the logical constraints into CNF clauses.

Fixed (encoding-independent) parts
    ExactlyOneTable  : at-least-one clause  (x(i,1) v ... v x(i,T))
                       + pairwise at-most-one (-x(i,t) v -x(i,t')), t < t'
                       (T = 10 -> 45 binary clauses, no auxiliary variables)
    NotTogether      : (-x(a,t) v -x(b,t)) for every table t
    SameTable        : r = first member; for every other member m and table t
                       (-x(r,t) v x(m,t)) and (-x(m,t) v x(r,t))
    SymmetryBreak    : unit clauses (-x(order[k], t)) for t > k

Cardinality constraints (TableSize, GenderBalance) use the selected encoding:
    "totalizer"  (default, own implementation, see `totalizer`)
    "seqcounter" (PySAT's sequential counter, Sinz 2005) - comparison only
    "sortnetwrk" (PySAT's sorting network)                - comparison only
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable

from pysat.card import CardEnc, EncType

from .constraints import (
    Constraint, ExactlyOneTable, GenderBalance, GlobalGenderCount, NotTogether, SameTable,
    SymmetryBreak, TableSize,
)
from .variables import Variables

ENCODINGS = ("totalizer", "seqcounter", "sortnetwrk")
_PYSAT_ENC = {"seqcounter": EncType.seqcounter, "sortnetwrk": EncType.sortnetwrk}


@dataclass
class EncodedFormula:
    clauses: list[list[int]]
    variables: Variables
    encoding: str
    clauses_by_kind: Counter = field(default_factory=Counter)
    aux_by_kind: Counter = field(default_factory=Counter)

    @property
    def num_vars(self) -> int:
        return self.variables.top

    @property
    def num_clauses(self) -> int:
        return len(self.clauses)


# ---------------------------------------------------------------- totalizer
def totalizer(lits: list[int], limit: int, new_var: Callable[[], int]) -> tuple[list[int], list[list[int]]]:
    """Totalizer (Bailleux & Boufkhad, 2003) with output truncation.

    Returns (out, clauses) with  out[j-1] <-> (number of true lits >= j)  for
    j = 1 .. min(len(lits), limit).  The inputs are split into a binary tree;
    every inner node merges the unary counts a (left) and b (right) into r:
        upward   (count >= i+j  =>  r):  -a_i v -b_j v r_{min(i+j, m)}
        downward (r  =>  count >= ...):   a_{i+1} v b_{j+1} v -r_{i+j+1}
    with a_0 = b_0 = true and a_{p+1} = b_{q+1} = false. Both directions are
    encoded, so one structure supports lower AND upper bounds. Outputs above
    `limit` are merged into out[limit-1] ("at least limit"), which keeps the
    size O(n * limit) instead of O(n^2).
    """
    if not lits:
        return [], []
    if len(lits) == 1:
        return [lits[0]], []
    mid = len(lits) // 2
    left, cl_left = totalizer(lits[:mid], limit, new_var)
    right, cl_right = totalizer(lits[mid:], limit, new_var)
    clauses = cl_left + cl_right
    p, q = len(left), len(right)
    m = min(p + q, limit)
    out = [new_var() for _ in range(m)]
    for i in range(p + 1):
        for j in range(q + 1):
            if i + j >= 1:  # upward
                clause = ([-left[i - 1]] if i else []) + ([-right[j - 1]] if j else [])
                clauses.append(clause + [out[min(i + j, m) - 1]])
            if i + j + 1 <= m:  # downward
                clause = ([left[i]] if i < p else []) + ([right[j]] if j < q else [])
                clauses.append(clause + [-out[i + j]])
    return out, clauses


def totalizer_range(lits: list[int], lo: int, hi: int, new_var: Callable[[], int],
                    outputs: list | None = None) -> list[list[int]]:
    """Clauses enforcing  lo <= sum(lits) <= hi  with a single totalizer.

    If `outputs` is a list, the unary count literals out[0..hi-1]
    (out[j-1] <-> sum >= j) are appended to it, together with monotonicity
    clauses out[j] -> out[j-1]; they are used by the implied global constraint."""
    n = len(lits)
    lo, hi = max(lo, 0), min(hi, n)
    if lo > hi:  # infeasible bound: add a contradiction
        v = new_var()
        return [[v], [-v]]
    if lo == 0 and hi == n and outputs is None:
        return []
    limit = min(n, max(lo, hi + 1))
    out, clauses = totalizer(lits, limit, new_var)
    if lo >= 1:
        clauses.append([out[lo - 1]])
    if hi < n:
        clauses.append([-out[hi]])
    if outputs is not None:
        kept = out[:hi]
        clauses += [[-kept[j], kept[j - 1]] for j in range(1, len(kept))]
        outputs.extend(kept)
    return clauses


def _pysat_range(lits: list[int], lo: int, hi: int, encoding: str, var: Variables) -> list[list[int]]:
    n = len(lits)
    lo, hi = max(lo, 0), min(hi, n)
    if lo > hi:
        v = var.new_aux()
        return [[v], [-v]]
    clauses: list[list[int]] = []
    enc = _PYSAT_ENC[encoding]
    if lo == hi:
        clauses += CardEnc.equals(lits, lo, vpool=var.pool, encoding=enc).clauses
    else:
        if lo >= 1:
            clauses += CardEnc.atleast(lits, lo, vpool=var.pool, encoding=enc).clauses
        if hi < n:
            clauses += CardEnc.atmost(lits, hi, vpool=var.pool, encoding=enc).clauses
    return clauses


# ---------------------------------------------------------------- encoder
def encode(constraints: list[Constraint], n_guests: int, n_tables: int,
           encoding: str = "totalizer") -> EncodedFormula:
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; choose from {ENCODINGS}")
    var = Variables(n_guests, n_tables)
    f = EncodedFormula([], var, encoding)

    def add(kind: str, clauses: list[list[int]], aux_before: int) -> None:
        f.clauses.extend(clauses)
        f.clauses_by_kind[kind] += len(clauses)
        f.aux_by_kind[kind] += var.top - aux_before

    def card(lits: list[int], lo: int, hi: int, outputs: list | None = None) -> list[list[int]]:
        if encoding == "totalizer":
            return totalizer_range(lits, lo, hi, var.new_aux, outputs)
        return _pysat_range(lits, lo, hi, encoding, var)

    implied = encoding == "totalizer" and any(isinstance(c, GlobalGenderCount) for c in constraints)
    men_count_outputs: list[int] = []  # unary men counts of all tables

    for c in constraints:
        before = var.top
        if isinstance(c, ExactlyOneTable):
            xs = var.guest_vars(c.guest)
            add("guest_exactly_one", [xs] + [[-a, -b] for a, b in combinations(xs, 2)], before)
        elif isinstance(c, TableSize):
            add("table_size", card(var.table_vars(c.table), c.size, c.size), before)
        elif isinstance(c, NotTogether):
            add("incompatible", [[-var.x(c.a, t), -var.x(c.b, t)] for t in range(n_tables)], before)
        elif isinstance(c, SameTable):
            r = c.members[0]
            cls = []
            for m in c.members[1:]:
                for t in range(n_tables):
                    cls += [[-var.x(r, t), var.x(m, t)], [-var.x(m, t), var.x(r, t)]]
            add("together", cls, before)
        elif isinstance(c, GenderBalance):
            outs = men_count_outputs if implied else None
            add("gender", card(var.table_vars(c.table, list(c.men)), c.lo, c.hi, outs), before)
        elif isinstance(c, GlobalGenderCount):
            if not implied:
                continue  # only available with the totalizer encoding
            # sum over tables of (unary men count) = total men. Each table's
            # count is at most hi, so its first hi outputs represent it exactly.
            add("implied_gender_total",
                totalizer_range(men_count_outputs, c.total_men, c.total_men, var.new_aux), before)
        elif isinstance(c, SymmetryBreak):
            cls = [[-var.x(g, t)] for k, g in enumerate(c.order[: n_tables - 1])
                   for t in range(k + 1, n_tables)]
            add("symmetry", cls, before)
        else:  # pragma: no cover
            raise TypeError(f"unknown constraint {c!r}")
    return f
