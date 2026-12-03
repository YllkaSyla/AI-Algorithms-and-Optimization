"""Search state for the incremental (row-by-row) formulation.

A state is the tuple (c_0, ..., c_{k-1}): the queen of row i stands in column
c_i. Rows are filled strictly in order 0, 1, ..., N-1, so:
  * every state has exactly one parent (its prefix) -> the search space is a tree;
  * g(state) = k = number of placed queens (unit cost per placement);
  * successors only contain consistent placements, so every reachable state is
    a partial assignment that violates no constraint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .board import Cell, Instance


def iter_bits(mask: int) -> Iterator[int]:
    """Yield the indices of the set bits of `mask`, lowest first."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


@dataclass(frozen=True, slots=True)
class State:
    cols: tuple[int, ...] = ()

    @property
    def k(self) -> int:
        """Number of placed queens (= next row to fill = g)."""
        return len(self.cols)

    def is_goal(self, n: int) -> bool:
        return len(self.cols) == n

    def queens(self) -> list[Cell]:
        return list(enumerate(self.cols))

    def attacked_mask(self, row: int, n: int) -> int:
        """Columns of `row` (row >= k) attacked by an already placed queen.

        A queen at (i, c_i) attacks, in a later row r, column c_i (vertical)
        and columns c_i +/- (r - i) (the two diagonals).
        """
        mask = 0
        for i, ci in enumerate(self.cols):
            d = row - i
            mask |= 1 << ci
            if ci + d < n:
                mask |= 1 << (ci + d)
            if ci - d >= 0:
                mask |= 1 << (ci - d)
        return mask

    def domain_mask(self, row: int, inst: Instance) -> int:
        """D_row(s): non-blocked columns of `row` not attacked by placed queens."""
        return inst.free_mask(row) & ~self.attacked_mask(row, inst.n)

    def domain(self, row: int, inst: Instance) -> list[int]:
        return list(iter_bits(self.domain_mask(row, inst)))

    def remaining_domains(self, inst: Instance) -> list[int]:
        """Domain bitmasks of all unassigned rows k..N-1."""
        return [self.domain_mask(r, inst) for r in range(self.k, inst.n)]

    def successors(self, inst: Instance) -> list["State"]:
        """All consistent placements of a queen in row k."""
        if self.k >= inst.n:
            return []
        return [State(self.cols + (c,)) for c in iter_bits(self.domain_mask(self.k, inst))]
