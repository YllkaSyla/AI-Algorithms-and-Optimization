"""Aggregate the experiment CSVs into Markdown tables and plots.

Fairness rule: a metric is compared only on the instances on which EVERY
heuristic of the comparison finished (SOLVED or UNSOLVABLE). LIMIT runs have
truncated statistics, so they are never mixed into medians; they are counted
separately. LIMIT is never interpreted as "unsolvable".

Inputs : results/tables/runs_main.csv, runs_large.csv (optional),
         heuristic_cost.csv, h3_bottleneck.csv, f_by_depth.csv (optional)
Outputs: results/tables/summary.md, results/plots/*.png
"""
from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
PLOTS = ROOT / "results" / "plots"

ORDER = ["h1", "h2", "h3", "h_adm"]
ADM = ["h1", "h2", "h_adm"]
# Categorical slots 1-4 of the validated reference palette (fixed order) plus a
# distinct marker per heuristic, so identity never depends on colour alone.
COLOR = {"h1": "#257de0", "h2": "#f47230", "h3": "#00b894", "h_adm": "#f2a600"}
MARKER = {"h1": "o", "h2": "s", "h3": "^", "h_adm": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DONE = ("SOLVED", "UNSOLVABLE")

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 11, "legend.frameon": False, "figure.dpi": 130,
})


# ------------------------------------------------------------------ loading
def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    for r in rows:
        for k in ("n", "seed", "blocked", "expanded", "generated", "pruned", "visited",
                  "dup_skips", "max_frontier"):
            r[k] = int(r[k])
        r["density_target"] = float(r["density_target"])
        r["time_median_s"] = float(r["time_median_s"])
    return rows


def by_instance(rows: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        out[r["instance"]][r["heuristic"]] = r
    return out


def completed_by(group: dict[str, dict], names: list[str]) -> bool:
    return all(group[h]["status"] in DONE for h in names)


med = statistics.median


def fmt(x: float, digits: int = 0) -> str:
    if x is None:
        return "-"
    if digits == 0:
        return f"{x:,.0f}"
    return f"{x:,.{digits}f}"


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ------------------------------------------------------------------ tables
def status_table(rows: list[dict]) -> str:
    cnt = defaultdict(lambda: defaultdict(int))
    sizes = sorted({r["n"] for r in rows})
    for r in rows:
        cnt[(r["n"], r["heuristic"])][r["status"]] += 1
    body = []
    for n in sizes:
        inst = cnt[(n, "h1")]
        total = sum(inst.values())
        line = [n, total]
        for h in ORDER:
            c = cnt[(n, h)]
            line.append(f"{c['SOLVED']} / {c['UNSOLVABLE']} / {c['LIMIT']}")
        body.append(line)
    return md_table(["N", "instances"] + [f"{h} (S / U / L)" for h in ORDER], body)


def metric_rows(groups: dict, names: list[str]) -> tuple[list[list], dict]:
    """Median metrics per (N, heuristic) on instances completed by all `names`."""
    per_n = defaultdict(list)
    for g in groups.values():
        if all(h in g for h in names) and completed_by(g, names):
            per_n[next(iter(g.values()))["n"]].append(g)
    body, series = [], defaultdict(dict)
    for n in sorted(per_n):
        gs = per_n[n]
        for h in names:
            rs = [g[h] for g in gs]
            e = med([r["expanded"] for r in rs])
            t = med([r["time_median_s"] for r in rs])
            us = med([r["time_median_s"] / max(r["expanded"], 1) * 1e6 for r in rs])
            body.append([n, h, len(gs), fmt(e), fmt(med([r["generated"] for r in rs])),
                         fmt(med([r["pruned"] for r in rs])), fmt(med([r["visited"] for r in rs])),
                         fmt(med([r["max_frontier"] for r in rs])), fmt(t * 1000, 2), fmt(us, 1)])
            series[h][n] = dict(expanded=e, time=t, us=us, count=len(gs))
    return body, series


METRIC_HEADER = ["N", "heuristic", "instances", "expanded", "generated", "pruned", "visited",
                 "max_frontier", "time [ms]", "time / expansion [µs]"]


def ratio_table(groups: dict, key: str, names: list[str], label: str) -> tuple[str, dict]:
    """Median per-instance ratio metric(h) / metric(h1), grouped by `key`."""
    acc = defaultdict(lambda: defaultdict(lambda: {"exp": [], "time": []}))
    limits = defaultdict(lambda: defaultdict(int))
    totals = defaultdict(int)
    for g in groups.values():
        r1 = g["h1"]
        k = key(r1)
        if k is None:
            continue
        totals[k] += 1
        for h in names:
            if g[h]["status"] == "LIMIT":
                limits[k][h] += 1
        if r1["status"] not in DONE or r1["expanded"] == 0:
            continue
        for h in names:
            r = g[h]
            if r["status"] in DONE:
                acc[k][h]["exp"].append(r["expanded"] / r1["expanded"])
                acc[k][h]["time"].append(r["time_median_s"] / r1["time_median_s"])
    body, series = [], defaultdict(dict)
    for k in sorted(acc, key=str):
        line = [k, totals[k]]
        for h in names:
            e, t = acc[k][h]["exp"], acc[k][h]["time"]
            line.append(f"{med(e):.3f} / {med(t):.2f} ({limits[k][h]} L)" if e else f"- ({limits[k][h]} L)")
            if e:
                series[h][k] = med(e)
        body.append(line)
    header = [label, "instances"] + [f"{h}: expanded ratio / time ratio" for h in names]
    return md_table(header, body), series


def head_to_head(groups: dict, a: str, b: str) -> list:
    both = [g for g in groups.values() if g[a]["status"] in DONE and g[b]["status"] in DONE]
    if not both:
        return [f"{a} vs {b}", 0, "-", "-", "-"]
    fewer = sum(g[a]["expanded"] < g[b]["expanded"] for g in both)
    equal = sum(g[a]["expanded"] == g[b]["expanded"] for g in both)
    faster = sum(g[a]["time_median_s"] < g[b]["time_median_s"] for g in both)
    return [f"{a} vs {b}", len(both), f"{fewer} ({100 * fewer / len(both):.0f}%)",
            f"{equal} ({100 * equal / len(both):.0f}%)", f"{faster} ({100 * faster / len(both):.0f}%)"]


def correctness(rows: list[dict]) -> str:
    solved = [r for r in rows if r["status"] == "SOLVED"]
    valid = sum(r["valid"] == "True" for r in solved)
    cost_ok = sum(r["cost"] == str(r["n"]) for r in solved)
    checked = [r for r in rows if r["consistent_with_oracle"] != ""]
    ok = sum(r["consistent_with_oracle"] == "True" for r in checked)
    dups = sum(r["dup_skips"] for r in rows)
    return (f"- SOLVED runs: {len(solved)}; valid solutions: {valid}; cost = N: {cost_ok}\n"
            f"- runs checked against the oracle: {len(checked)}; consistent: {ok}\n"
            f"- duplicate states detected in all runs: {dups}")


# ------------------------------------------------------------------ plots
def line_plot(series: dict, names: list[str], metric: str, ylabel: str, title: str, path: Path,
              logy: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ends = []
    for h in names:
        pts = sorted(series.get(h, {}).items())
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1][metric] if isinstance(p[1], dict) else p[1] for p in pts]
        ax.plot(xs, ys, color=COLOR[h], marker=MARKER[h], lw=2, ms=7, label=h,
                markeredgecolor="white", markeredgewidth=1.2)
        ends.append([ys[-1], xs[-1], h])
    if logy:
        ax.set_yscale("log")
    # Direct end labels; labels whose end points nearly coincide are pushed apart.
    ends.sort()
    offsets = [0.0] * len(ends)
    for i in range(1, len(ends)):
        a, b = ends[i - 1][0], ends[i][0]
        close = (b / a < 1.3) if logy and a > 0 else (abs(b - a) < 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
        if close and ends[i - 1][1] == ends[i][1]:
            offsets[i - 1] -= 5
            offsets[i] += 5
    for (y, x, h), dy in zip(ends, offsets):
        ax.annotate(h, (x, y), xytext=(6, dy), textcoords="offset points",
                    va="center", color=INK2, fontsize=9)
    ax.set_xlabel("board size N")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("->", path)


def limit_rate_plot(rows: list[dict], path: Path) -> None:
    total, lim = defaultdict(int), defaultdict(int)
    for r in rows:
        total[(r["heuristic"], r["n"])] += 1
        lim[(r["heuristic"], r["n"])] += r["status"] == "LIMIT"
    series = {h: {n: 100 * lim[(h, n)] / total[(h, n)] for (hh, n) in total if hh == h} for h in ORDER}
    line_plot(series, ORDER, "", "runs stopped by LIMIT [%]",
              "Share of runs that hit the limit (100k expansions / 20 s)", path, logy=False)


def ratio_plot(series: dict, names: list[str], xlabel: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    keys = sorted({k for h in names for k in series.get(h, {})}, key=str)
    x = range(len(keys))
    width = 0.8 / len(names)
    for i, h in enumerate(names):
        ys = [series.get(h, {}).get(k, float("nan")) for k in keys]
        ax.bar([xi + (i - (len(names) - 1) / 2) * width for xi in x], ys, width * 0.9,
               color=COLOR[h], label=h, edgecolor="white", linewidth=1)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.text(len(keys) - 0.5, 1.0, " h1 = 1", va="bottom", ha="right", color=INK2, fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(list(x), [str(k) for k in keys])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("median expanded(h) / expanded(h1)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right", ncol=len(names))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("->", path)


def cost_plot(cost_rows: list[dict], path: Path) -> None:
    series = defaultdict(dict)
    for r in cost_rows:
        series[r["heuristic"]][int(r["n"])] = float(r["us_per_call_median"])
    line_plot(series, ORDER, "", "time per evaluation [µs] (median)",
              "Cost of one heuristic evaluation (uniform p = 0.10)", path)


def f_depth_plot(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for h in ORDER:
        pts = sorted((int(r["depth"]), float(r["f_mean"]), float(r["f_min"]))
                     for r in rows if r["heuristic"] == h)
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[h], marker=MARKER[h],
                lw=2, ms=6, label=f"{h} (mean)", markeredgecolor="white")
    n = int(rows[0]["n"])
    ax.annotate(f"h1, h2, h_adm overlap: f = N = {n} at every depth",
                (n / 2, n), xytext=(0, 9), textcoords="offset points", ha="center",
                color=INK2, fontsize=9)
    ax.set_xlabel("depth k (queens placed)")
    ax.set_ylabel("f = k + h  on completable states")
    ax.set_title(f"f along the depth of the tree (classic N = {n})", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("->", path)


# ------------------------------------------------------------------ main
def main() -> None:
    main_rows = load(TABLES / "runs_main.csv")
    large_rows = load(TABLES / "runs_large.csv")
    if not main_rows:
        sys.exit("runs_main.csv not found - run run_experiments.py first")
    PLOTS.mkdir(parents=True, exist_ok=True)
    g_main = by_instance(main_rows)
    # For N >= 18 prefer the equal-time rerun: the 100k expansion cap of the first
    # large run stops cheap-per-node heuristics early and biases the sample.
    timed_rows_for_all = load(TABLES / "runs_large_time.csv")
    g_all = by_instance(main_rows + (timed_rows_for_all or large_rows))
    large_label = "main + large (equal time)" if timed_rows_for_all else "main + large"

    out = ["# Experiment summary (generated by compare_heuristics.py)", ""]
    out += ["## Correctness of all runs", "", correctness(main_rows + large_rows), ""]
    out += ["## Status per N - main suite (S = SOLVED, U = UNSOLVABLE, L = LIMIT)", "",
            status_table(main_rows), ""]
    if large_rows:
        out += ["## Status per N - large suite", "", status_table(large_rows), ""]

    timed_rows = load(TABLES / "runs_large_time.csv")
    if timed_rows:
        out += ["## Large suite with an EQUAL TIME budget (30 s, expansion cap 2,000,000, 1 run)", "",
                "The default expansion limit (100k) favours heuristics that are expensive per node; "
                "this rerun gives every heuristic the same wall-clock budget instead.", "",
                status_table(timed_rows), ""]
        g_t = by_instance(timed_rows)
        body = []
        for name in sorted(g_t, key=lambda k: (g_t[k]["h1"]["n"], k)):
            g = g_t[name]
            body.append([name] + [
                f"{g[h]['status'][0]} {g[h]['time_median_s']:.2f}s / {fmt(g[h]['expanded'])}" for h in ORDER])
        out += ["Per instance: status, time / expanded.", "",
                md_table(["instance"] + ORDER, body), ""]

    body4, s4 = metric_rows(g_main, ORDER)
    out += ["## All four heuristics - instances completed by all four (medians)", "",
            md_table(METRIC_HEADER, body4), ""]
    body3, s3 = metric_rows(g_all, ADM)
    out += [f"## Admissible heuristics - instances completed by h1, h2, h_adm ({large_label}, medians)",
            "", md_table(METRIC_HEADER, body3), ""]

    t_dens, s_dens = ratio_table(g_main, lambda r: r["density_target"] if r["n"] >= 10 else None,
                                 ["h2", "h3", "h_adm"], "density p (N >= 10)")
    out += ["## By block density (N = 10..16): median per-instance ratio vs h1", "",
            "Each cell: expanded ratio / time ratio (number of LIMIT runs). Ratios use only "
            "instances where both h1 and the heuristic finished.", "", t_dens, ""]
    t_dist, s_dist = ratio_table(
        g_main, lambda r: r["distribution"] if r["distribution"] != "none" and r["n"] >= 10 else None,
        ["h2", "h3", "h_adm"], "distribution (N >= 10)")
    out += ["## By block distribution (N = 10..16, p > 0): median per-instance ratio vs h1", "",
            t_dist, ""]
    t_solv, _ = ratio_table(
        g_main, lambda r: ("solvable" if r["oracle_solvable"] == "True" else "unsolvable")
        if r["n"] >= 10 else None, ["h2", "h3", "h_adm"], "instance type (N >= 10)")
    out += ["## Solvable vs unsolvable instances (N = 10..16): median ratio vs h1", "", t_solv, ""]

    h2h = [head_to_head(g_all, a, b) for a, b in
           [("h_adm", "h2"), ("h_adm", "h1"), ("h2", "h1"), ("h3", "h1"), ("h3", "h2")]]
    out += [f"## Head to head (instances where both finished, {large_label})", "",
            md_table(["pair", "instances", "a expands fewer", "equal expansions", "a is faster"], h2h), ""]

    cost_rows = list(csv.DictReader((TABLES / "heuristic_cost.csv").open(encoding="utf-8"))) \
        if (TABLES / "heuristic_cost.csv").exists() else []
    if cost_rows:
        sizes = sorted({int(r["n"]) for r in cost_rows})
        lookup = {(int(r["n"]), r["heuristic"]): float(r["us_per_call_median"]) for r in cost_rows}
        out += ["## Cost of one heuristic evaluation [µs, median]", "",
                md_table(["N"] + ORDER, [[n] + [fmt(lookup[(n, h)], 2) for h in ORDER] for n in sizes]), ""]
        cost_plot(cost_rows, PLOTS / "heuristic_cost.png")

    bn_path = TABLES / "h3_bottleneck.csv"
    if bn_path.exists():
        bn = list(csv.DictReader(bn_path.open(encoding="utf-8")))
        out += ["## f-bottleneck lower bound vs measured expansions", "",
                md_table(["instance", "heuristic", "reachable states", "F*", "forced expansions (lower bound)",
                          "measured expanded", "status"],
                         [[r["instance"], r["heuristic"], r["reachable_states"], f"{float(r['f_star']):.3f}",
                           r["forced_expansions_lower_bound"], r["measured_expanded"], r["status"]] for r in bn]), ""]
    fd_path = TABLES / "f_by_depth.csv"
    if fd_path.exists():
        f_depth_plot(list(csv.DictReader(fd_path.open(encoding="utf-8"))), PLOTS / "f_by_depth.png")

    (TABLES / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("->", TABLES / "summary.md")

    line_plot(s4, ORDER, "expanded", "median expanded nodes (log)",
              "Expanded nodes - instances completed by all four", PLOTS / "expanded_all_four.png")
    line_plot(s4, ORDER, "time", "median run time [s] (log)",
              "Run time - instances completed by all four", PLOTS / "time_all_four.png")
    line_plot(s3, ADM, "expanded", "median expanded nodes (log)",
              f"Expanded nodes - admissible heuristics ({large_label})", PLOTS / "expanded_admissible.png")
    line_plot(s3, ADM, "time", "median run time [s] (log)",
              f"Run time - admissible heuristics ({large_label})", PLOTS / "time_admissible.png")
    line_plot(s3, ADM, "us", "median time per expansion [µs] (log)",
              "Time per expansion - admissible heuristics", PLOTS / "time_per_expansion.png")
    limit_rate_plot(main_rows + large_rows, PLOTS / "limit_rate.png")
    ratio_plot(s_dens, ["h2", "h3", "h_adm"], "block density p",
               "Expansions relative to h1 by density (N = 10..16)", PLOTS / "ratio_by_density.png")
    ratio_plot(s_dist, ["h2", "h3", "h_adm"], "block distribution",
               "Expansions relative to h1 by distribution (N = 10..16)", PLOTS / "ratio_by_distribution.png")


if __name__ == "__main__":
    main()

