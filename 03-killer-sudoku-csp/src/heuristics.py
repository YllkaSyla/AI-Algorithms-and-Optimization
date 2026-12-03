"""Variable and value ordering heuristics.

All functions receive `options[x]`: the bitmask of values still possible for
variable x. With forward checking or MAC this is the current (filtered) domain.
Without inference the domains never shrink, so the solver passes the LEGAL
values instead - the values consistent with the current assignment - which is
how MRV is defined in Russell & Norvig. Without that, MRV would have no effect.
"""
from __future__ import annotations

from .constraints import bit, popcount, values
from .csp import KillerCSP


def select_static(csp: KillerCSP, unassigned: list[int], options: list[int]) -> int:
    """First unassigned variable in row-major order."""
    return min(unassigned)


def degree(csp: KillerCSP, x: int, assignment: list[int]) -> int:
    """Number of unassigned variables that share a constraint with x."""
    return sum(1 for y in csp.neighbors[x] if not assignment[y])


def select_mrv(csp: KillerCSP, unassigned: list[int], options: list[int],
               assignment: list[int], use_degree: bool = True) -> int:
    """Minimum Remaining Values; ties broken by the Degree heuristic (largest
    number of unassigned neighbours), then by the lowest index."""
    best = min(popcount(options[x]) for x in unassigned)
    tied = [x for x in unassigned if popcount(options[x]) == best]
    if len(tied) == 1 or not use_degree:
        return min(tied)
    return max(tied, key=lambda x: (degree(csp, x, assignment), -x))


def order_natural(csp: KillerCSP, x: int, options: list[int], assignment: list[int]) -> list[int]:
    return list(values(options[x]))


def lcv_score(csp: KillerCSP, x: int, v: int, options: list[int], assignment: list[int]) -> int:
    """How many options would v remove from unassigned neighbours of x."""
    b = bit(v)
    return sum(1 for y in csp.neighbors[x] if not assignment[y] and options[y] & b)


def order_lcv(csp: KillerCSP, x: int, options: list[int], assignment: list[int]) -> list[int]:
    """Least Constraining Value: values that rule out the fewest options of the
    neighbours come first (ties: smaller value)."""
    return sorted(values(options[x]), key=lambda v: (lcv_score(csp, x, v, options, assignment), v))
