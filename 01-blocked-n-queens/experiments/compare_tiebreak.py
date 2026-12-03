"""Phase 6: effect of the h3 secondary tie-breaker (ablation).

Configurations (all with the common primary key (f, -g)):
    h2, h2+tb        - run together in one session
    h_adm, h_adm+tb  - run together in one session
"+tb" = among nodes with equal f AND equal g, the smaller h3 is expanded first.
The h values (hence admissibility) are unchanged; only the order of equal nodes.

Expansion counts are deterministic and comparable across all four; run times
are compared only within a pair (same session). Medians use instances finished
by all four; LIMIT runs are counted separately and never treated as unsolvable.
Output: results/tables/tiebreak.md, results/plots/tiebreak_expanded.png
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_heuristics import (  # noqa: E402
    DONE, INK2, PLOTS, TABLES, by_instance, fmt, load, md_table, med, plt,
)

NAMES = ["h2", "h2+tb", "h_adm", "h_adm+tb"]
COLOR = {"h2": "#f47230", "h2+tb": "#ec4647", "h_adm": "#f2a600", "h_adm+tb": "#6a4ce2"}
MARKER = {"h2": "s", "h2+tb": "X", "h_adm": "D", "h_adm+tb": "P"}
STYLE = {"h2": "--", "h2+tb": "-", "h_adm": "--", "h_adm+tb": "-"}
FILES = ["runs_main_tb_h2.csv", "runs_large_time_tb_h2.csv", "runs_main_tb.csv", "runs_large_time_tb.csv"]


def head(groups, a, b):
    both = [g for g in groups if g[a]["status"] in DONE and g[b]["status"] in DONE]
    fewer = sum(g[b]["expanded"] < g[a]["expanded"] for g in both)
    equal = sum(g[b]["expanded"] == g[a]["expanded"] for g in both)
    faster = sum(g[b]["time_median_s"] < g[a]["time_median_s"] for g in both)
    unsolv = [g for g in both if g[a]["status"] == "UNSOLVABLE"]
    same = sum(g[a]["expanded"] == g[b]["expanded"] for g in unsolv)
    pct = lambda x: f"{x} ({100 * x / len(both):.0f}%)"  # noqa: E731
    return [f"{b} vs {a}", len(both), pct(fewer), pct(equal), pct(len(both) - fewer - equal),
            pct(faster), f"{same} / {len(unsolv)}"]


def main() -> None:
    rows = [r for f in FILES for r in load(TABLES / f)]
    if not rows:
        sys.exit("run the tie-break experiments first")
    groups = [g for g in by_instance(rows).values() if all(h in g for h in NAMES)]

    status, per_n = {}, {}
    for g in groups:
        n = g["h2"]["n"]
        for h in NAMES:
            status.setdefault((n, h), {"SOLVED": 0, "UNSOLVABLE": 0, "LIMIT": 0})[g[h]["status"]] += 1
        if all(g[h]["status"] in DONE for h in NAMES):
            per_n.setdefault(n, []).append(g)

    body, series = [], {h: {} for h in NAMES}
    for n in sorted({g["h2"]["n"] for g in groups}):
        gs = per_n.get(n, [])
        line = [n, len(gs)]
        for h in NAMES:
            s = status[(n, h)]
            e = med([g[h]["expanded"] for g in gs]) if gs else None
            if e is not None:
                series[h][n] = e
            line.append(f"{fmt(e)} ({s['SOLVED']}/{s['UNSOLVABLE']}/{s['LIMIT']})")
        body.append(line)

    out = [
        "# Phase 6 - tie-breaker ablation", "",
        "Cells: median expanded on instances finished by all four (S/U/L counts over all instances).", "",
        md_table(["N", "instances"] + NAMES, body), "",
        "## Pairwise (instances where both finished)", "",
        md_table(["pair", "instances", "tb expands fewer", "equal", "tb expands more", "tb is faster",
                  "identical on unsolvable"],
                 [head(groups, "h2", "h2+tb"), head(groups, "h_adm", "h_adm+tb"),
                  head(groups, "h2+tb", "h_adm+tb")]), "",
        "Median run time [ms] within each pair (same session):", "",
        md_table(["N", "h2", "h2+tb", "h_adm", "h_adm+tb"],
                 [[n] + [fmt(med([g[h]["time_median_s"] for g in per_n[n]]) * 1000, 2) for h in NAMES]
                  for n in sorted(per_n)]),
    ]
    (TABLES / "tiebreak.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for h in NAMES:
        xs = sorted(series[h])
        ys = [series[h][x] for x in xs]
        ax.plot(xs, ys, color=COLOR[h], marker=MARKER[h], ls=STYLE[h], lw=2, ms=7, label=h,
                markeredgecolor="white")
    ax.set_yscale("log")
    ax.set_xticks(sorted(series["h2"]))
    ax.set_xlabel("board size N")
    ax.set_ylabel("median expanded nodes (log)")
    ax.set_title("Effect of the h3 tie-breaker (dashed = common rule)", loc="left")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS / "tiebreak_expanded.png")
    print("->", PLOTS / "tiebreak_expanded.png")


if __name__ == "__main__":
    main()
