"""Problem instance representation and the official ASP (.lp) instance format.

Official format (ASP Competition, "Blocked N-Queens"):
    num(1). num(2). ... num(N).     -- board size / number of queens
    block(i,j).                     -- square in row i, column j is blocked
Indices in files are 1-based. Internally every index is 0-based.
A solution is printed as a set of atoms queen(i,j) (1-based).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

Cell = tuple[int, int]

_NUM_RE = re.compile(r"^num\(\s*(\d+)\s*\)$")
_BLOCK_RE = re.compile(r"^block\(\s*(\d+)\s*,\s*(\d+)\s*\)$")


@dataclass(frozen=True)
class Instance:
    """An N x N board with a set of blocked squares (0-based coordinates)."""

    n: int
    blocked: frozenset[Cell] = frozenset()
    name: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 1:
            raise ValueError(f"board size must be a positive integer, got {self.n!r}")
        blocked = frozenset((int(r), int(c)) for r, c in self.blocked)
        for r, c in blocked:
            if not (0 <= r < self.n and 0 <= c < self.n):
                raise ValueError(f"blocked square {(r, c)} lies outside a {self.n}x{self.n} board")
        object.__setattr__(self, "blocked", blocked)
        # Per-row bitmask of blocked columns: bit c set <=> (row, c) is blocked.
        masks = [0] * self.n
        for r, c in blocked:
            masks[r] |= 1 << c
        object.__setattr__(self, "_blocked_masks", tuple(masks))
        object.__setattr__(self, "_full_mask", (1 << self.n) - 1)

    # ------------------------------------------------------------------ queries
    def is_blocked(self, row: int, col: int) -> bool:
        return (row, col) in self.blocked

    def blocked_mask(self, row: int) -> int:
        """Bitmask of blocked columns in `row`."""
        return self._blocked_masks[row]  # type: ignore[attr-defined]

    def free_mask(self, row: int) -> int:
        """Bitmask of non-blocked columns in `row`."""
        return self._full_mask & ~self._blocked_masks[row]  # type: ignore[attr-defined]

    @property
    def density(self) -> float:
        """Fraction of blocked squares."""
        return len(self.blocked) / (self.n * self.n)

    # ------------------------------------------------------------------ I/O
    def to_lp(self) -> str:
        """Serialise in the official ASP format (1-based)."""
        lines = []
        if self.name:
            lines.append(f"% instance: {self.name}")
        lines.append(" ".join(f"num({i})." for i in range(1, self.n + 1)))
        lines.extend(f"block({r + 1},{c + 1})." for r, c in sorted(self.blocked))
        return "\n".join(lines) + "\n"


def parse_lp(text: str, name: str = "") -> Instance:
    """Parse an instance in the official ASP format.

    Raises ValueError on malformed input (unknown facts, non-contiguous num/1,
    blocks outside the board).
    """
    nums: set[int] = set()
    blocks: set[Cell] = set()
    # Strip '%' comments, then split into statements terminated by '.'.
    body = "\n".join(line.split("%", 1)[0] for line in text.splitlines())
    for raw in body.split("."):
        stmt = raw.strip()
        if not stmt:
            continue
        if m := _NUM_RE.match(stmt):
            nums.add(int(m.group(1)))
        elif m := _BLOCK_RE.match(stmt):
            blocks.add((int(m.group(1)), int(m.group(2))))
        else:
            raise ValueError(f"unrecognised fact: {stmt!r}")
    if not nums:
        raise ValueError("instance defines no num/1 facts")
    n = max(nums)
    if nums != set(range(1, n + 1)):
        raise ValueError("num/1 facts must be exactly 1..N")
    for r, c in blocks:
        if not (1 <= r <= n and 1 <= c <= n):
            raise ValueError(f"block({r},{c}) lies outside a {n}x{n} board")
    return Instance(n, frozenset((r - 1, c - 1) for r, c in blocks), name=name)


def read_lp(path: str | Path) -> Instance:
    path = Path(path)
    return parse_lp(path.read_text(encoding="utf-8"), name=path.stem)


def write_lp(instance: Instance, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(instance.to_lp(), encoding="utf-8")


def format_solution(queens: Iterable[Cell]) -> str:
    """Format a solution as official queen(i,j) atoms (1-based)."""
    return " ".join(f"queen({r + 1},{c + 1})." for r, c in sorted(queens))
