"""Plots of Pareto fronts and convergence (matplotlib, PNG)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# categorical slots of the validated reference palette, fixed order per algorithm
COLORS = {"MD-sampling": "#666666", "HC": "#257de0", "RRHC": "#f47230", "SA": "#00b894",
          "NSGA-II": "#6a4ce2"}
MARKERS = {"MD-sampling": "x", "HC": "o", "RRHC": "s", "SA": "^", "NSGA-II": "D"}

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "axes.axisbelow": True, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
                     "legend.frameon": False})


def color(name: str) -> str:
    return COLORS.get(name.split(" ")[0], "#191919")


def plot_fronts(fronts: dict[str, Sequence[tuple[int, int]]], n: int, title: str, path: str | Path) -> None:
    """Staircase plots of non-dominated (width, t) sets; x = torso size n - t."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for name, pts in fronts.items():
        pts = sorted(pts, key=lambda p: n - p[1])
        xs = [n - t for _, t in pts]
        ys = [w for w, _ in pts]
        ax.step(xs, ys, where="post", color=color(name), lw=1.6, label=name)
        ax.scatter(xs, ys, color=color(name), s=12, marker=MARKERS.get(name.split(" ")[0], "o"))
    ax.set_xscale("log")
    ax.set_xlabel("torso size n - t  (maximise, log scale)")
    ax.set_ylabel("torso width  (minimise)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_convergence(curves: dict[str, list[tuple[float, float, float]]], title: str, path: str | Path,
                     ylabel: str = "archive hypervolume (mean over seeds)") -> None:
    """curves[name] = list of (evaluations, mean, std)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for name, pts in curves.items():
        xs = [p[0] for p in pts]
        mean = [p[1] for p in pts]
        lo = [p[1] - p[2] for p in pts]
        hi = [p[1] + p[2] for p in pts]
        ax.plot(xs, mean, color=color(name), lw=2, label=name)
        ax.fill_between(xs, lo, hi, color=color(name), alpha=0.12, lw=0)
    ax.set_xlabel("objective function evaluations")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
