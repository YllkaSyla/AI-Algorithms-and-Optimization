"""Text rendering of boards. Plotting helpers live in experiments/."""
from __future__ import annotations

from typing import Iterable

from .board import Cell, Instance


def render_board(inst: Instance, queens: Iterable[Cell] = ()) -> str:
    """ASCII board:  Q = queen, X = blocked square, . = free square.
    Row 1 is printed first; labels are 1-based like the official format."""
    qs = set(queens)
    width = len(str(inst.n))
    header = " " * (width + 1) + " ".join(str(c + 1).rjust(width) for c in range(inst.n))
    lines = [header]
    for r in range(inst.n):
        cells = []
        for c in range(inst.n):
            ch = "Q" if (r, c) in qs else "X" if (r, c) in inst.blocked else "."
            cells.append(ch.rjust(width))
        lines.append(str(r + 1).rjust(width) + " " + " ".join(cells))
    return "\n".join(lines)
