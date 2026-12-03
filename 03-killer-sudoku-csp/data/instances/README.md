# Instances

> **All instances are synthetic.** No official puzzles were provided with the
> assignment. Every file here was produced by
> [`experiments/generate_instances.py`](../../experiments/generate_instances.py)
> with fixed seeds. These are not official or published puzzles.

## Format

JSON with 0-based coordinates `[row, col]`:

```json
{
 "name": "easy_00",
 "size": 9,
 "cages": [{"sum": 12, "cells": [[0, 0], [0, 1], [1, 0]]}, ...],
 "givens": [[4, 4, 5]],
 "metadata": {"synthetic": true, "difficulty": "easy", "seed": 0, "attempt": 0,
              "cage_sizes": [1, 3], "uniqueness": "unique",
              "generating_grid": [[...9 digits...], ...]}
}
```

- `size`: 9, or 4 for the 2×2-box variant used in the tests.
- `cages`: they must cover every cell exactly once and be orthogonally
  connected, and each sum must be reachable with distinct digits.
- `givens` (optional): pre-filled cells.
- `metadata.generating_grid`: the grid the puzzle was built from. For a unique
  puzzle it is the solution; for the others it is one possible solution, or
  `null` when no solution exists.

Malformed files are rejected with explanatory messages (see `src/board.py`).

## The set (21 puzzles)

| Files | Cage sizes | Status | How the status is known |
|---|---|---|---|
| `easy_00`–`easy_04` | 1–3 | unique | exhaustive search for 2 solutions |
| `medium_00`–`medium_04` | 2–4 | unique | exhaustive search for 2 solutions |
| `hard_00`–`hard_04` | 3–5 | unique | exhaustive search for 2 solutions |
| `multiple_00`, `multiple_01` | 4–6 | at least 2 solutions | two different valid solutions found |
| `nosol_total_easy_00`, `nosol_total_medium_00` | – | no solution | by construction: the cage sums no longer add up to 405 |
| `nosol_swap_easy_01`, `nosol_swap_medium_01` | – | no solution | 1 moved between two adjacent cage sums (total unchanged); proved by exhaustive MAC search |

**Construction.** A complete Sudoku grid is drawn by randomized backtracking.
It is then partitioned into connected cages that never repeat a digit of that
grid, and the sums are read from the grid. For the unique puzzles, the
generator retries new partitions until the solver proves uniqueness:
`metadata.attempt` records the attempt that succeeded. The test suite
re-checks the recorded status of every file.
