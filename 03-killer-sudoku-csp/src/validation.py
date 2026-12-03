"""Independent validation of a filled grid.

Works only with the puzzle definition and plain Python lists. It does not use
the CSP model, the domains or any code of the solver, so a solver bug cannot
make an invalid grid pass.
"""
from __future__ import annotations

from typing import Sequence

from .board import Puzzle


def to_rows(flat: Sequence[int], n: int) -> list[list[int]]:
    return [list(flat[r * n:(r + 1) * n]) for r in range(n)]


def validate(puzzle: Puzzle, grid: Sequence[Sequence[int]]) -> list[str]:
    """Return the violated rules (empty list <=> grid is a solution)."""
    n = puzzle.size
    b = int(n ** 0.5)
    errors: list[str] = []
    if len(grid) != n or any(len(row) != n for row in grid):
        return [f"grid must be {n}x{n}"]
    digits = set(range(1, n + 1))
    bad = [(r, c, grid[r][c]) for r in range(n) for c in range(n)
           if not isinstance(grid[r][c], int) or grid[r][c] not in digits]
    if bad:
        return [f"cells without a digit 1..{n}: {bad[:5]}"]

    for r in range(n):
        if set(grid[r]) != digits:
            errors.append(f"row {r + 1} does not contain 1..{n} exactly once: {grid[r]}")
    for c in range(n):
        col = [grid[r][c] for r in range(n)]
        if set(col) != digits:
            errors.append(f"column {c + 1} does not contain 1..{n} exactly once: {col}")
    for br in range(0, n, b):
        for bc in range(0, n, b):
            box = [grid[r][c] for r in range(br, br + b) for c in range(bc, bc + b)]
            if set(box) != digits:
                errors.append(f"box at row {br + 1}, column {bc + 1} repeats a digit: {box}")

    for k, cage in enumerate(puzzle.cages):
        vals = [grid[r][c] for r, c in cage.cells]
        if len(set(vals)) != len(vals):
            errors.append(f"cage #{k} repeats a digit: {vals}")
        if sum(vals) != cage.total:
            errors.append(f"cage #{k} sums to {sum(vals)}, expected {cage.total}")

    for r, c, v in puzzle.givens:
        if grid[r][c] != v:
            errors.append(f"given ({r}, {c}) = {v} was changed to {grid[r][c]}")
    return errors


def is_solution(puzzle: Puzzle, grid: Sequence[Sequence[int]]) -> bool:
    return not validate(puzzle, grid)
