"""Compare the independent evaluators with the UNMODIFIED official ESA code.

For every case, three results must be identical:
  official   reference/official_evaluator_small_graph.py (torch), via the harness
  evaluator  src/torso_evaluator.fitness (bitset elimination, used by the search)
  validator  src/validation.width (symbolic elimination, README definition)

Cases: the README example graph, small random connected graphs, and the
official easy and medium graphs, with random and heuristic permutations and
random thresholds. Two special cases are included: repeated entries (official:
[501, n]) and the degree > 500 abort (random orders on medium).
Output: results/tables/official_crosscheck.csv
"""
from __future__ import annotations

import csv
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference"))

from official_harness import official_udp  # noqa: E402
from src.graph import Graph, load_gr, parse_gr, write_gr  # noqa: E402
from src.initialization import min_degree_order  # noqa: E402
from src.torso_evaluator import fitness  # noqa: E402
from src import validation  # noqa: E402

README_EXAMPLE = "0 1\n0 2\n1 6\n2 8\n3 8\n3 9\n4 5\n4 6\n4 7\n"


def random_connected_graph(n: int, extra: int, rng: random.Random) -> Graph:
    extra = min(extra, n * (n - 1) // 2 - (n - 1))  # cannot exceed the complete graph
    edges = {(rng.randrange(i), i) for i in range(1, n)}  # random spanning tree
    while len(edges) < n - 1 + extra:
        u, v = rng.sample(range(n), 2)
        if (u, v) not in edges and (v, u) not in edges:
            edges.add((u, v))
    return Graph(n, tuple(sorted(edges)))


def cases(rng: random.Random):
    tmp = Path(tempfile.mkdtemp(prefix="crosscheck_"))
    g = parse_gr(README_EXAMPLE, "readme_example")
    p = tmp / "readme_example.gr"
    write_gr(g, p)
    yield "readme_example", g, p, [[0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 6]]
    for k in range(20):
        n = rng.randint(5, 30)
        g = random_connected_graph(n, rng.randint(0, 2 * n), rng)
        p = tmp / f"random_{k}.gr"
        write_gr(g, p)
        xs = []
        for _ in range(10):
            perm = list(range(n))
            rng.shuffle(perm)
            xs.append(perm + [rng.randrange(n)])
        yield f"random_{k}", g, p, xs
    for name, count in (("easy", 25), ("medium", 15)):
        p = ROOT / "data" / "instances" / f"{name}.gr"
        g = load_gr(p)
        xs = []
        for k in range(count):
            perm = min_degree_order(g, rng) if k % 2 == 0 else rng.sample(range(g.n), g.n)
            xs.append(perm + [rng.randrange(g.n)])
        dup = list(range(g.n))
        dup[1] = dup[0]                     # repeated entry
        xs.append(dup + [0])
        yield name, g, p, xs


def main() -> None:
    rng = random.Random(2024)
    rows, mismatches = [], 0
    for name, g, path, xs in cases(rng):
        udp = official_udp(path)
        for x in xs:
            t0 = time.perf_counter()
            off = [int(v) for v in udp.fitness(x)]
            t_off = time.perf_counter() - t0
            mine = fitness(g, x)
            perm, t = x[:-1], x[-1]
            repeated = len(set(perm)) != len(perm)
            val = [501, g.n] if repeated else [validation.width(g, perm, t), t]
            ok = off == mine == val
            mismatches += not ok
            rows.append({"graph": name, "n": g.n, "m": g.m, "t": t, "repeated_entries": repeated,
                         "official": off, "evaluator": mine, "validator": val, "match": ok,
                         "official_seconds": round(t_off, 4)})
        print(f"{name:<16} {len(xs):>3} vectors, mismatches so far: {mismatches}", flush=True)
    out = ROOT / "results" / "tables" / "official_crosscheck.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} decision vectors compared, mismatches: {mismatches} -> {out}")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
