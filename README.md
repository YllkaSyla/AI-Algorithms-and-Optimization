# AI Algorithms and Optimization

Assignments for the course *Artificial Intelligence*.

| # | Assignment | Method | Status |
|---|---|---|---|
| 1 | [Blocked N-Queens](01-blocked-n-queens/) | A* search, three heuristics, a proved admissible heuristic | complete |
| 2 | [Guest Seating (SAT)](02-sat-guest-seating/) | SAT model, CNF with a Totalizer encoding, PySAT | complete |
| 3 | [Killer Sudoku (CSP)](03-killer-sudoku-csp/) | backtracking, MRV, Degree, LCV, forward checking, MAC | complete |
| 4 | [Torso Decompositions (ESA SpOC-3)](04-torso-decompositions/) | HC, random-restart HC, simulated annealing, NSGA-II; Pareto front and hypervolume | complete |

## Requirements

- Python 3.10 or newer
- `python -m pip install -r requirements.txt` (matplotlib, pytest, python-sat)

Each assignment folder has its own README with the problem description, the
method, the experimental results and the instructions to run it.

## Quick start (assignment 1)

```bash
python -m pip install -r requirements.txt
cd 01-blocked-n-queens
python -m pytest -q
python solve.py data/instances/official_example.lp --heuristic all
```
