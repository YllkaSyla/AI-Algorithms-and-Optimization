"""Constraints of the Killer Sudoku CSP.

Domains are bitmasks: bit v (1 << v) is set when digit v is still possible.

  * AllDifferent over every row, column and box. It is used as the equivalent
    set of binary constraints  X != Y  between "peers" (cells sharing a unit).
  * CageConstraint: the values of the cage cells are pairwise different and add
    up to the target. It is n-ary and is checked on PARTIAL assignments with a
    sum-bound test, so violations are detected during search, not only when the
    cage is full.

Counting: every elementary test increments `stats.checks` (one comparison with
an assigned peer, one cage bound test for a candidate value, or one node of the
GAC support search). The number is a cost measure, comparable between
configurations.
"""
from __future__ import annotations

from typing import Iterator, Protocol


class Counter(Protocol):
    checks: int
    prunings: int


def bit(v: int) -> int:
    return 1 << v


def values(mask: int) -> Iterator[int]:
    """Digits contained in a domain mask, in increasing order."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def popcount(mask: int) -> int:
    return mask.bit_count()


def _bounds_ok(available: int, k: int, rem: int) -> bool:
    """Can k distinct digits taken from `available` add up to `rem`?
    Necessary condition used for pruning: min_k <= rem <= max_k, where min_k
    (max_k) is the sum of the k smallest (largest) available digits."""
    if k == 0:
        return rem == 0
    digits = list(values(available))
    if len(digits) < k:
        return False
    return sum(digits[:k]) <= rem <= sum(digits[-k:])


_COMBO_CACHE: dict[tuple[int, int, int], list[int]] = {}


def _combos(full: int, k: int, s: int) -> list[int]:
    """All sets (as masks) of k distinct digits from `full` with sum s."""
    key = (full, k, s)
    if key not in _COMBO_CACHE:
        digits = list(values(full))
        from itertools import combinations
        _COMBO_CACHE[key] = [sum(bit(v) for v in c) for c in combinations(digits, k) if sum(c) == s]
    return _COMBO_CACHE[key]


def _perfect_matching(options: list[int]) -> bool:
    """Can every entry (a cell's allowed digits) get a different digit?
    Kuhn's augmenting paths; the lists here have at most 8 entries."""
    match: dict[int, int] = {}

    def augment(i: int, seen: int) -> tuple[bool, int]:
        for w in values(options[i] & ~seen):
            seen |= bit(w)
            if w not in match:
                match[w] = i
                return True, seen
            ok, seen = augment(match[w], seen)
            if ok:
                match[w] = i
                return True, seen
        return False, seen

    for i in sorted(range(len(options)), key=lambda i: popcount(options[i])):
        if not options[i]:
            return False
        ok, _ = augment(i, 0)
        if not ok:
            return False
    return True


class CageConstraint:
    def __init__(self, cid: int, total: int, cells: tuple[int, ...], n: int):
        self.cid = cid
        self.total = total
        self.cells = cells
        self.full = sum(bit(v) for v in range(1, n + 1))

    def _state(self, assignment: list[int]) -> tuple[int, int, list[int]]:
        """(mask of assigned digits, remaining sum, unassigned cells)."""
        used, s, free = 0, 0, []
        for c in self.cells:
            v = assignment[c]
            if v:
                used |= bit(v)
                s += v
            else:
                free.append(c)
        return used, self.total - s, free

    # ----------------------------------------------------- plain backtracking
    def consistent_value(self, var: int, v: int, assignment: list[int], stats: Counter) -> bool:
        """Would var = v keep the cage satisfiable (distinct digits, sum bounds)?"""
        stats.checks += 1
        used, rem, free = self._state(assignment)
        if used & bit(v):
            return False
        return _bounds_ok(self.full & ~used & ~bit(v), len(free) - 1, rem - v)

    def satisfied(self, assignment: list[int]) -> bool:
        vals = [assignment[c] for c in self.cells]
        return all(vals) and len(set(vals)) == len(vals) and sum(vals) == self.total

    # ----------------------------------------------------- forward checking
    def forward_check(self, domains: list[int], assignment: list[int], stats: Counter) -> list[int] | None:
        """Remove from every unassigned cage cell the digits that are already used
        in the cage or that make the sum bounds infeasible. Returns the changed
        cells, or None on a domain wipe-out."""
        used, rem, free = self._state(assignment)
        changed = []
        k = len(free)
        for u in free:
            keep = 0
            for w in values(domains[u] & ~used):
                stats.checks += 1
                if _bounds_ok(self.full & ~used & ~bit(w), k - 1, rem - w):
                    keep |= bit(w)
            if keep != domains[u]:
                stats.prunings += popcount(domains[u] & ~keep)
                domains[u] = keep
                if not keep:
                    return None
                changed.append(u)
        return changed

    # ----------------------------------------------------- generalized arc consistency
    def gac(self, domains: list[int], assignment: list[int], stats: Counter) -> list[int] | None:
        """Keep exactly the digits that occur in at least one complete, valid
        filling of the cage's unassigned cells (distinct, from their domains,
        not used yet, reaching the remaining sum). Returns changed cells or None.

        Method: enumerate the digit SETS of the right size and sum (few), and for
        each set find, by bipartite matching, which digit can go to which cell in
        some complete assignment of the set to the cells."""
        used, rem, free = self._state(assignment)
        if not free:
            return []
        k = len(free)
        target = [domains[u] & ~used for u in free]
        union = 0
        for t in target:
            union |= t
        support = [0] * k
        for combo in _combos(self.full, k, rem):
            stats.checks += 1
            if combo & used or combo & ~union:
                continue
            for j in range(k):
                for w in values(target[j] & combo & ~support[j]):
                    stats.checks += 1
                    others = [target[i] & combo & ~bit(w) for i in range(k) if i != j]
                    if _perfect_matching(others):
                        support[j] |= bit(w)
            if all(support[j] == target[j] for j in range(k)):
                break
        changed = []
        for j, u in enumerate(free):
            if support[j] != domains[u]:
                stats.prunings += popcount(domains[u] & ~support[j])
                domains[u] = support[j]
                if not support[j]:
                    return None
                changed.append(u)
        return changed
