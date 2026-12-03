"""Text and image rendering of puzzles and solutions."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from .board import Puzzle


def render_text(puzzle: Puzzle, grid: Optional[Sequence[Sequence[int]]] = None) -> str:
    """Digits (or '.') with box separators, followed by the cage list."""
    n, b = puzzle.size, puzzle.box
    lines = []
    for r in range(n):
        if r and r % b == 0:
            lines.append("-+-".join(["-" * (2 * b - 1)] * b))
        cells = [str(grid[r][c]) if grid else "." for c in range(n)]
        lines.append(" | ".join(" ".join(cells[i:i + b]) for i in range(0, n, b)))
    return "\n".join(lines)


def render_cage_map(puzzle: Puzzle) -> str:
    """Each cell shows the id of its cage (base-36), so the cage shapes are visible."""
    n = puzzle.size
    owner = {}
    for k, cage in enumerate(puzzle.cages):
        for cell in cage.cells:
            owner[cell] = k
    sym = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    rows = [" ".join(sym[owner[(r, c)] % len(sym)] for c in range(n)) for r in range(n)]
    return "\n".join(rows)


def plot_puzzle(puzzle: Puzzle, grid: Optional[Sequence[Sequence[int]]], path: str | Path,
                title: str = "") -> None:
    """PNG with box lines, dashed cage outlines, cage sums and (optionally) digits."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n, b = puzzle.size, puzzle.box
    owner = {cell: k for k, cage in enumerate(puzzle.cages) for cell in cage.cells}
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(n + 1):
        box_line = i % b == 0
        color, lw = ("#191919", 2.2) if box_line else ("#d0d0d0", 0.6)
        ax.plot([0, n], [i, i], color=color, lw=lw, zorder=1 if not box_line else 3)
        ax.plot([i, i], [0, n], color=color, lw=lw, zorder=1 if not box_line else 3)
    inset = 0.08
    for (r, c), k in owner.items():
        # dashed cage border on every side that touches another cage
        for dr, dc, seg in ((-1, 0, ((c, r), (c + 1, r))), (1, 0, ((c, r + 1), (c + 1, r + 1))),
                            (0, -1, ((c, r), (c, r + 1))), (0, 1, ((c + 1, r), (c + 1, r + 1)))):
            if owner.get((r + dr, c + dc)) != k:
                (x0, y0), (x1, y1) = seg
                sx = inset if dc == 0 else (inset if dc == -1 else -inset)
                sy = inset if dr == 0 else (inset if dr == -1 else -inset)
                if dc == 0:
                    x0, x1 = x0 + inset, x1 - inset
                    y0 = y1 = y0 + sy
                else:
                    y0, y1 = y0 + inset, y1 - inset
                    x0 = x1 = x0 + sx
                ax.plot([x0, x1], [y0, y1], color="#191919", lw=1.1, ls=(0, (3, 2)), zorder=2)
    for cage in puzzle.cages:
        r, c = min(cage.cells)
        ax.text(c + 0.12, r + 0.3, str(cage.total), fontsize=7, color="#191919")
    if grid:
        for r in range(n):
            for c in range(n):
                ax.text(c + 0.5, r + 0.62, str(grid[r][c]), ha="center", va="center",
                        fontsize=15, color="#257de0")
    if title:
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
