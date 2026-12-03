"""Seeded generators of SYNTHETIC Killer Sudoku instances.

No official instances were provided. Every puzzle here is generated, marked as
synthetic in its metadata, and reproducible from its seed:

1. a complete valid Sudoku grid is drawn by randomized backtracking;
2. the grid is partitioned into orthogonally connected cages that never repeat
   a digit of that grid (so the grid is a solution, and every sum is feasible);
3. the sums are read from the grid.

Difficulty is controlled by the cage sizes (larger cages = less information).
`unique=True` retries new partitions until the CSP solver proves that the
solution is unique. Unsolvable variants are derived from valid puzzles.
"""
from __future__ import annotations

import random
from dataclasses import replace

from .board import Cage, Puzzle

DIFFICULTY = {"easy": (1, 3), "medium": (2, 4), "hard": (3, 5), "expert": (4, 6)}


def random_grid(n: int, rng: random.Random) -> list[list[int]]:
    b = int(n ** 0.5)
    grid = [[0] * n for _ in range(n)]

    def ok(r: int, c: int, v: int) -> bool:
        if v in grid[r] or any(grid[i][c] == v for i in range(n)):
            return False
        br, bc = r - r % b, c - c % b
        return all(grid[i][j] != v for i in range(br, br + b) for j in range(bc, bc + b))

    def fill(pos: int) -> bool:
        if pos == n * n:
            return True
        r, c = divmod(pos, n)
        digits = list(range(1, n + 1))
        rng.shuffle(digits)
        for v in digits:
            if ok(r, c, v):
                grid[r][c] = v
                if fill(pos + 1):
                    return True
                grid[r][c] = 0
        return False

    fill(0)
    return grid


def partition_cages(grid: list[list[int]], sizes: tuple[int, int], rng: random.Random) -> list[Cage]:
    n = len(grid)
    owner: dict[tuple[int, int], int] = {}
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    cages: list[list[tuple[int, int]]] = []
    for start in cells:
        if start in owner:
            continue
        target = rng.randint(*sizes)
        cage = [start]
        owner[start] = len(cages)
        used = {grid[start[0]][start[1]]}
        while len(cage) < target:
            frontier = [(r + dr, c + dc) for r, c in cage for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            frontier = [x for x in frontier if 0 <= x[0] < n and 0 <= x[1] < n
                        and x not in owner and grid[x[0]][x[1]] not in used]
            if not frontier:
                break
            nxt = rng.choice(sorted(set(frontier)))
            owner[nxt] = len(cages)
            used.add(grid[nxt[0]][nxt[1]])
            cage.append(nxt)
        cages.append(cage)
    return [Cage(sum(grid[r][c] for r, c in cg), tuple(sorted(cg))) for cg in cages]


def generate(difficulty: str, seed: int, n: int = 9, unique: bool = True,
             max_attempts: int = 200) -> Puzzle:
    from .solver import solve  # local import: generator -> solver only for uniqueness

    sizes = DIFFICULTY[difficulty]
    for attempt in range(max_attempts):
        rng = random.Random(f"killer|{n}|{difficulty}|{seed}|{attempt}")
        grid = random_grid(n, rng)
        cages = partition_cages(grid, sizes, rng)
        p = Puzzle(n, tuple(cages), name=f"{difficulty}_{seed:02d}" if n == 9 else f"{difficulty}_n{n}_{seed:02d}",
                   metadata={"synthetic": True, "difficulty": difficulty, "seed": seed,
                             "attempt": attempt, "cage_sizes": list(sizes),
                             "generating_grid": [row[:] for row in grid],
                             "note": "Synthetic instance generated for testing; not an official puzzle."})
        if not unique:
            return p
        res = solve(p, max_solutions=2, time_limit=5)
        if res.uniqueness == "unique":
            p.metadata["uniqueness"] = "unique"
            return p
    raise RuntimeError(f"no unique {difficulty} puzzle found in {max_attempts} attempts")


def multiple_solutions(seed: int, difficulty: str = "expert", n: int = 9) -> Puzzle:
    """A puzzle (from the same generator) that has at least two solutions."""
    from .solver import solve

    for attempt in range(200):
        p = generate(difficulty, seed * 1000 + attempt, n=n, unique=False)
        if solve(p, max_solutions=2, time_limit=5).uniqueness == "multiple":
            return replace(p, name=f"multiple_{seed:02d}",
                           metadata={**p.metadata, "uniqueness": "multiple"})
    raise RuntimeError("no multiple-solution puzzle found")


def total_mismatch(base: Puzzle) -> Puzzle:
    """No solution BY CONSTRUCTION: every grid sums to n*n*(n+1)/2, but one cage
    sum is changed by 1, so the cage sums can no longer add up to that total."""
    cages = list(base.cages)
    for k, cg in enumerate(cages):
        from .board import sum_range
        lo, hi = sum_range(len(cg.cells), base.size)
        new = cg.total + 1 if cg.total + 1 <= hi else cg.total - 1
        if lo <= new <= hi:
            cages[k] = Cage(new, cg.cells)
            break
    return replace(base, cages=tuple(cages), name=f"nosol_total_{base.name}",
                   metadata={**base.metadata, "uniqueness": "none", "unsat_reason": "cage sums do not add up to the grid total",
                             "generating_grid": None})


def swapped_sums(base: Puzzle) -> Puzzle:
    """Move 1 from one cage sum to an adjacent cage (the total stays correct)
    and keep the first variant that the exhaustive search proves unsolvable."""
    from .board import sum_range
    from .solver import solve

    cages = list(base.cages)
    owner = {cell: k for k, cg in enumerate(cages) for cell in cg.cells}
    for a, cg in enumerate(cages):
        for r, c in cg.cells:
            for nb in ((r + 1, c), (r, c + 1)):
                b = owner.get(nb)
                if b is None or b == a:
                    continue
                new = list(cages)
                new[a] = Cage(cages[a].total + 1, cages[a].cells)
                new[b] = Cage(cages[b].total - 1, cages[b].cells)
                if not all(sum_range(len(x.cells), base.size)[0] <= x.total <= sum_range(len(x.cells), base.size)[1]
                           for x in (new[a], new[b])):
                    continue
                p = replace(base, cages=tuple(new), name=f"nosol_swap_{base.name}")
                res = solve(p, max_solutions=1, node_limit=500_000)
                if res.status == "NO_SOLUTION":
                    return replace(p, metadata={**base.metadata, "uniqueness": "none", "generating_grid": None,
                                                "unsat_reason": "proved by exhaustive search (MAC)"})
    raise RuntimeError("no unsolvable swap found")

