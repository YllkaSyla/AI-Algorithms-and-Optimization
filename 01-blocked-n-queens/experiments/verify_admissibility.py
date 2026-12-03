"""Exhaustive empirical check of admissibility and consistency.

For every instance of a fixed, seeded set of small boards, ALL reachable states
(every consistent prefix = every state A* can generate) are enumerated with the
independent oracle, and the exact optimal remaining cost is computed:

    h*(s) = N - k   if s is completable,   +inf otherwise.

For every heuristic and every state we record
    * overestimation       h(s) > h*(s) with h*(s) finite (admissibility violation)
    * wrong infinity       h(s) = +inf although s is completable (the dangerous kind)
    * consistency          h(s) > 1 + h(s') on an edge s -> s'
    * exactness            h(s) == h*(s)
    * dead-state detection share of non-completable states with h(s) = +inf
For admissible heuristics in this model (h <= N - k on completable states) the
only way to be more informed is to recognise more dead states, so the last
column measures informedness.

This verification complements, and does not replace, the proofs in the README.
Output: results/tables/admissibility.csv and admissibility.md
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.board import Instance, read_lp  # noqa: E402
from src.generators import DISTRIBUTIONS, blocked_column, blocked_row, generate  # noqa: E402
from src.heuristics import HEURISTICS  # noqa: E402
from src.oracle import enumerate_reachable  # noqa: E402
from src.state import State  # noqa: E402

ORDER = ["h1", "h2", "h3", "h_adm"]
TABLES = ROOT / "results" / "tables"
EPS = 1e-9


def instance_set() -> list[Instance]:
    out = [read_lp(ROOT / "data" / "instances" / "official_example.lp")]
    out += [Instance(n, name=f"classic_n{n}") for n in range(4, 10)]
    out += [blocked_row(6, 2), blocked_column(6, 3)]
    for n in (5, 6, 7, 8):
        for p in (0.1, 0.2, 0.3):
            for dist in DISTRIBUTIONS:
                for seed in range(2):
                    out.append(generate(dist, n, p, seed))
    return out


def check(inst: Instance) -> list[dict]:
    table = enumerate_reachable(inst)
    n = inst.n
    rows = []
    for name in ORDER:
        h = HEURISTICS[name]
        values = {p: h(State(p), inst) for p in table}
        over = wrong_inf = exact = dead = dead_hit = cons = edges = 0
        max_over = 0.0
        for p, ok in table.items():
            v, star = values[p], (n - len(p) if ok else math.inf)
            if ok:
                if v == math.inf:
                    wrong_inf += 1
                elif v > star + EPS:
                    over += 1
                    max_over = max(max_over, v - star)
            else:
                dead += 1
                dead_hit += v == math.inf
            exact += (v == star) or (v != math.inf and star != math.inf and abs(v - star) < EPS)
            if len(p) < n:
                for c in State(p).successors(inst):
                    edges += 1
                    if v > 1 + values[c.cols] + EPS:
                        cons += 1
        rows.append(dict(
            instance=inst.name, n=n, heuristic=name, states=len(table),
            completable=len(table) - dead, dead=dead, overestimations=over,
            wrong_infinite=wrong_inf, max_overestimation=round(max_over, 4),
            consistency_violations=cons, edges=edges, exact=exact,
            dead_detected=dead_hit,
        ))
    return rows


def main() -> None:
    instances = instance_set()
    rows = []
    for inst in instances:
        rows.extend(check(inst))
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / "admissibility.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# Exhaustive admissibility check ({len(instances)} instances, N = 4..9)", "",
        "| heuristic | states | edges | overestimations | wrong +inf | max overestimation "
        "| consistency violations | h = h* | dead states detected | instances with a violation |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ORDER:
        rs = [r for r in rows if r["heuristic"] == name]
        states = sum(r["states"] for r in rs)
        dead = sum(r["dead"] for r in rs)
        hit = sum(r["dead_detected"] for r in rs)
        bad = sum(1 for r in rs if r["overestimations"] or r["wrong_infinite"])
        lines.append(
            f"| {name} | {states:,} | {sum(r['edges'] for r in rs):,} | "
            f"{sum(r['overestimations'] for r in rs):,} | {sum(r['wrong_infinite'] for r in rs)} | "
            f"{max(r['max_overestimation'] for r in rs):.3f} | {sum(r['consistency_violations'] for r in rs):,} | "
            f"{sum(r['exact'] for r in rs):,} ({100 * sum(r['exact'] for r in rs) / states:.1f}%) | "
            f"{hit:,} / {dead:,} ({100 * hit / dead:.1f}%) | {bad} / {len(rs)} |")
    (TABLES / "admissibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
