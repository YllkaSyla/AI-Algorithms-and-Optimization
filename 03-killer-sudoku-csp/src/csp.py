"""Formal CSP built from a puzzle: variables, domains, constraints, neighbours.

  Variables   X_0 .. X_{n^2-1}, one per cell (index = row * n + col)
  Domains     {1..n}; unary constraints (givens, single-cell cages) are applied
              once at the start (node consistency), for every configuration
  Constraints AllDifferent(row), AllDifferent(column), AllDifferent(box) as
              binary X != Y constraints between peers, and one CageConstraint
              (sum + all-different) per cage
"""
from __future__ import annotations

from .board import Puzzle
from .constraints import CageConstraint, bit


class KillerCSP:
    def __init__(self, puzzle: Puzzle):
        self.puzzle = puzzle
        self.n = n = puzzle.size
        self.num_vars = n * n
        self.full = sum(bit(v) for v in range(1, n + 1))

        peers: list[set[int]] = [set() for _ in range(self.num_vars)]
        for _, cells in puzzle.units():
            for a in cells:
                peers[a].update(x for x in cells if x != a)
        self.peers: list[tuple[int, ...]] = [tuple(sorted(p)) for p in peers]

        self.cages: list[CageConstraint] = []
        self.cage_of = [0] * self.num_vars
        for k, cage in enumerate(puzzle.cages):
            cells = tuple(puzzle.index(r, c) for r, c in cage.cells)
            self.cages.append(CageConstraint(k, cage.total, cells, n))
            for x in cells:
                self.cage_of[x] = k

        # all variables that share at least one constraint with X (degree, LCV)
        self.neighbors: list[tuple[int, ...]] = [
            tuple(sorted(set(self.peers[x]) | (set(self.cages[self.cage_of[x]].cells) - {x})))
            for x in range(self.num_vars)
        ]

    def initial_domains(self) -> list[int]:
        """Full domains, restricted by the unary constraints (node consistency)."""
        d = [self.full] * self.num_vars
        for cage in self.cages:
            if len(cage.cells) == 1:
                d[cage.cells[0]] &= bit(cage.total)
        for r, c, v in self.puzzle.givens:
            d[self.puzzle.index(r, c)] &= bit(v)
        return d
