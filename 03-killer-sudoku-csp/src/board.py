"""Killer Sudoku puzzle: data model, JSON format and input validation.

JSON format (coordinates are 0-based [row, col]):
{
  "name": "easy_01",
  "size": 9,                                    # 9 (classic) or 4 (2x2 boxes, used in tests)
  "cages": [{"sum": 15, "cells": [[0, 0], [0, 1], [1, 0]]}, ...],
  "givens": [[4, 4, 5]],                        # optional pre-filled cells [row, col, value]
  "metadata": {...}                             # optional, free form
}

Rejected as INVALID INPUT (InvalidPuzzleError, before any search):
  wrong size, cells outside the grid, overlapping cages, uncovered cells, empty
  cages, cages that are not orthogonally connected, a cage with more cells than
  distinct digits, a sum that no set of distinct digits of that cage size can
  reach, malformed givens.
A well-formed puzzle whose constraints contradict each other (e.g. cage sums
that do not add up to the grid total) is NOT invalid: it has no solution, and
the CSP search decides that.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

Cell = tuple[int, int]


class InvalidPuzzleError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid puzzle:\n  - " + "\n  - ".join(errors))


@dataclass(frozen=True)
class Cage:
    total: int
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class Puzzle:
    size: int
    cages: tuple[Cage, ...]
    givens: tuple[tuple[int, int, int], ...] = ()
    name: str = ""
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def box(self) -> int:
        return math.isqrt(self.size)

    @property
    def num_cells(self) -> int:
        return self.size * self.size

    def index(self, r: int, c: int) -> int:
        return r * self.size + c

    def units(self) -> list[tuple[str, list[int]]]:
        """The 3n AllDifferent units (rows, columns, boxes) as lists of cell indices."""
        n, b = self.size, self.box
        units = [(f"row {r + 1}", [self.index(r, c) for c in range(n)]) for r in range(n)]
        units += [(f"column {c + 1}", [self.index(r, c) for r in range(n)]) for c in range(n)]
        for br in range(0, n, b):
            for bc in range(0, n, b):
                cells = [self.index(r, c) for r in range(br, br + b) for c in range(bc, bc + b)]
                units.append((f"box {br // b * b + bc // b + 1}", cells))
        return units

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name, "size": self.size,
            "cages": [{"sum": c.total, "cells": [list(x) for x in c.cells]} for c in self.cages],
        }
        if self.givens:
            out["givens"] = [list(g) for g in self.givens]
        if self.metadata:
            out["metadata"] = self.metadata
        return out


def sum_range(k: int, n: int) -> tuple[int, int]:
    """Smallest and largest sum of k distinct digits from 1..n."""
    return k * (k + 1) // 2, sum(range(n - k + 1, n + 1))


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _connected(cells: list[Cell]) -> bool:
    todo, seen = [cells[0]], {cells[0]}
    cellset = set(cells)
    while todo:
        r, c = todo.pop()
        for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if nb in cellset and nb not in seen:
                seen.add(nb)
                todo.append(nb)
    return len(seen) == len(cells)


def from_dict(data: Any) -> Puzzle:
    errors: list[str] = []
    if not isinstance(data, dict):
        raise InvalidPuzzleError(["top-level JSON value must be an object"])
    n = data.get("size", 9)
    if not _is_int(n) or n not in (4, 9):
        raise InvalidPuzzleError([f"'size' must be 9 (or 4 for 2x2-box puzzles), got {n!r}"])
    raw_cages = data.get("cages")
    if not isinstance(raw_cages, list) or not raw_cages:
        raise InvalidPuzzleError(["'cages' must be a non-empty list"])

    owner: dict[Cell, int] = {}
    cages: list[Cage] = []
    for k, cg in enumerate(raw_cages):
        if not isinstance(cg, dict) or "sum" not in cg or "cells" not in cg:
            errors.append(f"cage #{k} must be an object with 'sum' and 'cells'")
            continue
        total, raw_cells = cg["sum"], cg["cells"]
        if not _is_int(total):
            errors.append(f"cage #{k}: sum must be an integer, got {total!r}")
            continue
        if not isinstance(raw_cells, list) or not raw_cells:
            errors.append(f"cage #{k}: 'cells' must be a non-empty list")
            continue
        cells: list[Cell] = []
        ok = True
        for x in raw_cells:
            if not (isinstance(x, list) and len(x) == 2 and all(_is_int(v) for v in x)):
                errors.append(f"cage #{k}: cell {x!r} must be [row, col]")
                ok = False
                continue
            r, c = x
            if not (0 <= r < n and 0 <= c < n):
                errors.append(f"cage #{k}: cell {[r, c]} is outside the {n}x{n} grid")
                ok = False
                continue
            if (r, c) in owner:
                errors.append(f"cell {[r, c]} belongs to cage #{owner[(r, c)]} and cage #{k}")
                ok = False
            owner.setdefault((r, c), k)
            cells.append((r, c))
        if not ok:
            continue
        if len(set(cells)) != len(cells):
            errors.append(f"cage #{k} lists a cell twice")
            continue
        if len(cells) > n:
            errors.append(f"cage #{k} has {len(cells)} cells but only {n} distinct digits exist")
            continue
        lo, hi = sum_range(len(cells), n)
        if not lo <= total <= hi:
            errors.append(f"cage #{k}: sum {total} is impossible for {len(cells)} distinct digits "
                          f"(possible: {lo}..{hi})")
        if not _connected(cells):
            errors.append(f"cage #{k} is not orthogonally connected: {[list(x) for x in cells]}")
        cages.append(Cage(total, tuple(cells)))

    missing = [[r, c] for r in range(n) for c in range(n) if (r, c) not in owner]
    if missing:
        errors.append(f"{len(missing)} cell(s) are not covered by any cage, e.g. {missing[:5]}")

    givens: list[tuple[int, int, int]] = []
    raw_givens = data.get("givens", [])
    if not isinstance(raw_givens, list):
        errors.append("'givens' must be a list of [row, col, value]")
        raw_givens = []
    seen_given: set[Cell] = set()
    for g in raw_givens:
        if not (isinstance(g, list) and len(g) == 3 and all(_is_int(v) for v in g)):
            errors.append(f"given {g!r} must be [row, col, value]")
            continue
        r, c, v = g
        if not (0 <= r < n and 0 <= c < n and 1 <= v <= n):
            errors.append(f"given {g} is outside the grid or the digit range 1..{n}")
            continue
        if (r, c) in seen_given:
            errors.append(f"cell {[r, c]} is given twice")
            continue
        seen_given.add((r, c))
        givens.append((r, c, v))

    if errors:
        raise InvalidPuzzleError(errors)
    meta = data.get("metadata", {})
    return Puzzle(n, tuple(cages), tuple(givens), str(data.get("name", "")),
                  meta if isinstance(meta, dict) else {})


def load_puzzle(path: str | Path) -> Puzzle:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidPuzzleError([f"{path.name} is not valid JSON: {exc}"]) from exc
    p = from_dict(data)
    return p if p.name else replace(p, name=path.stem)


def save_puzzle(p: Puzzle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(p.to_dict(), indent=1) + "\n", encoding="utf-8")
