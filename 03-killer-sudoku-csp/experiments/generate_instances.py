"""Generate the synthetic instance set into data/instances/ (run once).

  easy_00..04    cages of 1-3 cells, unique solution (proved)
  medium_00..04  cages of 2-4 cells, unique solution (proved)
  hard_00..04    cages of 3-5 cells, unique solution (proved)
  multiple_00,01 cages of 4-6 cells, at least two solutions (found)
  nosol_total_*  no solution by construction (cage sums do not add up to 405)
  nosol_swap_*   no solution, proved by exhaustive MAC search
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.board import save_puzzle  # noqa: E402
from src.generators import generate, multiple_solutions, swapped_sums, total_mismatch  # noqa: E402

OUT = ROOT / "data" / "instances"


def main() -> None:
    t0 = time.perf_counter()
    made = {}
    for diff in ("easy", "medium", "hard"):
        for seed in range(5):
            p = generate(diff, seed)
            made[p.name] = p
            print(f"{p.name:<12} attempt {p.metadata['attempt']:>3}, {len(p.cages)} cages "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    for seed in range(2):
        p = multiple_solutions(seed)
        made[p.name] = p
        print(f"{p.name:<12} ({time.perf_counter() - t0:.0f}s)", flush=True)
    for base in ("easy_00", "medium_00"):
        p = total_mismatch(made[base])
        made[p.name] = p
    for base in ("easy_01", "medium_01"):
        p = swapped_sums(made[base])
        made[p.name] = p
        print(f"{p.name} ({time.perf_counter() - t0:.0f}s)", flush=True)
    for name, p in made.items():
        save_puzzle(p, OUT / f"{name}.json")
    print(f"{len(made)} instances written to {OUT}")


if __name__ == "__main__":
    main()
