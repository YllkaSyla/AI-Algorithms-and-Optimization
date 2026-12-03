# Killer Sudoku as a Constraint Satisfaction Problem

Assignment 3 of the course *Artificial Intelligence*. Killer Sudoku is modelled
as a CSP and solved with backtracking search, combined with MRV, the Degree
heuristic, LCV, forward checking and constraint propagation (MAC). Six
configurations are compared on the same instances.

All numbers below come from real runs of the code in this folder. They were
produced on Windows 11 with Python 3.14.5. Raw data are in
[`results/tables/runs.csv`](results/tables/runs.csv) and the generated summary
is [`results/tables/summary.md`](results/tables/summary.md).

> **Data notice.** No official puzzles were provided. All 21 instances are
> **synthetic**, generated with fixed seeds. They are not published puzzles
> (see [`data/instances/README.md`](data/instances/README.md)).

---

## Contents

1. [Problem](#1-problem)
2. [Formal CSP model](#2-formal-csp-model)
3. [Search and strategies](#3-search-and-strategies)
4. [Implementation](#4-implementation)
5. [Instances](#5-instances)
6. [Installation and usage](#6-installation-and-usage)
7. [Testing](#7-testing)
8. [Experiments](#8-experiments)
9. [Analysis](#9-analysis)
10. [Limitations](#10-limitations)
11. [References](#11-references)

---

## 1. Problem

Killer Sudoku uses the 9×9 Sudoku grid. Every row, every column and every 3×3
box must contain the digits 1–9 exactly once. In addition, the grid is
partitioned into **cages**: connected groups of cells, each with a target sum.
The digits in a cage must add up to its sum and must all be different.
Usually no digit is given in advance.

| Puzzle `hard_00` (25 cages) | Its unique solution |
|---|---|
| ![](results/plots/hard_00_puzzle.png) | ![](results/plots/hard_00_solution.png) |

## 2. Formal CSP model

| | Definition |
|---|---|
| **Variables** | X_{r,c}, one per cell: 81 variables, indexed r·9 + c |
| **Domains** | D_{r,c} = {1, …, 9}, stored as bitmasks. The unary constraints (givens, single-cell cages) are applied once at the start (node consistency) for every configuration. |
| **Row, column, box** | AllDifferent over each of the 27 units, used as the equivalent binary constraints X ≠ Y between *peers* (20 peers per cell) |
| **Cage** | For each cage C with sum S, one n-ary constraint: AllDifferent(C) ∧ Σ_{x∈C} x = S |

**Cages are checked during the search, not only at the end.** For a partial
assignment, let A be the set of digits already placed in the cage, k the
number of empty cells, and R = S − ΣA the remaining sum. A candidate value v is
consistent only if v ∉ A and the remaining k − 1 cells can still reach R − v
with distinct unused digits:

  min_{k−1}(avail) ≤ R − v ≤ max_{k−1}(avail)

Here min_j (max_j) is the sum of the j smallest (largest) available digits.
This is `CageConstraint.consistent_value`. When the cage is full, the test
becomes exact: R − v = 0.

## 3. Search and strategies

All configurations use the same recursive **backtracking search**: pick an
unassigned variable, try its values in some order, and undo the assignment if
its subtree contains no solution. Implementation:
[`src/solver.py`](src/solver.py).

| Strategy | Implementation |
|---|---|
| **MRV** | Choose the variable with the fewest remaining values. With forward checking or MAC these are the current domains. **Without inference** the domains never shrink, so MRV counts the *legal* values (those consistent with the current assignment), as defined by Russell & Norvig. Otherwise MRV would have no effect. |
| **Degree** | Tie-break for MRV: the variable with the most unassigned neighbours (peers and cage mates). |
| **LCV** | Order the values by how many options they remove from unassigned neighbours, fewest first. |
| **Forward checking (FC)** | After X = v: remove v from all unassigned peers, and filter X's cage. Every empty cage cell keeps only the digits that pass the sum-bound test. A wiped-out domain causes an immediate backtrack. |
| **MAC (constraint propagation)** | FC followed by propagation to a fixpoint. (a) **Arc consistency for X ≠ Y**: a singleton domain {a} removes a from all peers; for ≠ this is exactly AC-3's revise. (b) **Generalized arc consistency for every cage**: a digit stays in a cell's domain only if it occurs in some complete, valid filling of the cage. The digit sets of the right size and sum are enumerated, and bipartite matching (Kuhn) decides which digit can go to which cell. Each changed cell re-queues its peers and its cage. |

**Configurations compared:**

| Name | Variable order | Value order | Inference |
|---|---|---|---|
| BT | static (row-major) | natural | none |
| BT+MRV | MRV + Degree | natural | none |
| BT+MRV+LCV | MRV + Degree | LCV | none |
| BT+MRV+FC | MRV + Degree | natural | FC |
| BT+MRV+LCV+FC | MRV + Degree | LCV | FC |
| BT+MRV+LCV+MAC | MRV + Degree | LCV | MAC |

BT+MRV+FC (without LCV) is added to isolate the effect of LCV. Degree is not
measured on its own: it only breaks MRV ties.

**Statistics:**

- `nodes`: calls of the recursive search;
- `assignments`: variable assignments made;
- `backtracks`: assignments undone;
- `checks`: elementary constraint tests (a comparison with an assigned peer, a
  cage bound test, or one step of the cage GAC);
- `prunings`: domain values removed by inference.

**Statuses:**

- `SOLVED`: a solution was found;
- `NO_SOLUTION`: the search space was exhausted;
- `LIMIT`: the node or time limit was reached. LIMIT is **never** treated as
  "no solution".

**Uniqueness.** `solve(..., max_solutions=2)` keeps searching after the first
solution. The result is *unique* (search exhausted with exactly one solution),
*multiple* (two solutions found), *none*, or *unknown* (limit reached).

## 4. Implementation

```
03-killer-sudoku-csp/
├── solve.py                  # CLI
├── src/
│   ├── board.py              # Puzzle/Cage, JSON format, input validation
│   ├── csp.py                # variables, domains, peers, cage constraints, neighbours
│   ├── constraints.py        # CageConstraint: partial check, forward check, GAC
│   ├── heuristics.py         # static, MRV + Degree, natural, LCV
│   ├── solver.py             # backtracking, FC, MAC, statistics, configurations
│   ├── validation.py         # independent validator (no solver code)
│   ├── visualization.py      # text grid, cage map, PNG rendering
│   └── generators.py         # seeded synthetic instances
├── experiments/
│   ├── generate_instances.py # builds data/instances (run once)
│   ├── run_experiments.py    # -> results/tables/runs.csv
│   └── summarize.py          # -> results/tables/summary.md, results/plots/*.png
├── tests/test_killer_sudoku.py   # 160 tests
├── data/instances/           # 21 JSON puzzles + format description
└── results/{tables,plots,solutions}/
```

- **Generic size.** The code supports n = k² (9×9 and 4×4). The 4×4 variant
  is used only in the tests, where every puzzle can be checked against all
  288 valid 4×4 grids.
- **Independent validator.** `validation.py` checks rows, columns, boxes, cage
  sums, cage repetitions and givens on a plain list of lists. It does not use
  the CSP model. Every solution returned in the experiments and the tests is
  validated.
- **Input validation.** The following are rejected with explanatory messages:
  wrong size, cells outside the grid, overlapping or uncovered cells, empty or
  disconnected cages, cages larger than 9 cells, impossible sums, and
  malformed givens. A well-formed but contradictory puzzle (for example, sums
  that do not add up to 405) is not invalid: it has no solution, and the
  search proves it.

## 5. Instances

See [`data/instances/README.md`](data/instances/README.md). To build an
instance, a random complete grid is drawn first (seeded backtracking). It is
partitioned into connected cages that never repeat a digit of the grid, and
the sums are read from the grid. Larger cages give less information.

| Category | Files | Cage size | Status |
|---|---|---|---|
| easy | 5 | 1–3 (43–47 cages) | unique, proved |
| medium | 5 | 2–4 (28–34 cages) | unique, proved |
| hard | 5 | 3–5 (25–29 cages) | unique, proved |
| multiple | 2 | 4–6 | at least 2 solutions |
| nosol | 4 | – | no solution: 2 by construction (total ≠ 405), 2 proved by exhaustive search |

Generating each unique hard puzzle took between 4 and 52 attempts, because most
random partitions into large cages admit several solutions.

## 6. Installation and usage

```bash
python -m pip install -r requirements.txt       # from the repository root (matplotlib, pytest)
cd 03-killer-sudoku-csp

python -m pytest -q                               # 160 tests
python solve.py data/instances/hard_00.json      # default: BT+MRV+LCV+MAC, checks uniqueness
python solve.py data/instances/hard_00.json --config BT+MRV+LCV+FC --count 1
python solve.py data/instances/easy_00.json --plot results/solutions/easy_00.png --out results/solutions/easy_00.json

python experiments/generate_instances.py         # rebuilds the 21 instances (about 4.5 minutes)
python experiments/run_experiments.py            # 168 runs (about 12 minutes)
python experiments/run_experiments.py --rerun-anomalies
python experiments/summarize.py
```

Example output (`python solve.py data/instances/hard_00.json`):

```
[BT+MRV+LCV+MAC] status=SOLVED solutions_found=1 uniqueness=unique
nodes=1530 assignments=2208 backtracks=2208 checks=338196 prunings=46696 time=1506.8 ms
independent validation: OK
8 9 2 | 7 6 5 | 1 3 4
3 5 7 | 4 2 1 | 6 9 8
...
```

## 7. Testing

`python -m pytest -q` gives **160 passed**.

| Requirement | Tests |
|---|---|
| row, column and box rules | validator tests for each rule; every returned solution is validated |
| cage sum and no repeats | `test_validator_cage_sum_and_repeats`; partial cage checks |
| exact cage coverage | uncovered, overlapping and disconnected cages are rejected |
| valid instances solved | all 6 configurations on a 9×9 puzzle; all 21 stored instances |
| unsolvable instances | wrong total; brute-force-verified 4×4 puzzles with 0 solutions; stored `nosol_*` |
| invalid input | 10 malformed variants, broken JSON |
| heuristics | MRV, the Degree tie-break, static order and LCV ordering on hand-built domains |
| propagation | cage forward check; **GAC equals brute-force supports** on 60 random cages; MAC root domains ⊆ FC root domains |
| uniqueness | stored instances: unique / multiple / none, re-checked by searching for 2 solutions |

**Cross-check against brute force.** For 40 random 4×4 puzzles (9 with no
solution, 14 with a unique solution, 17 with several solutions), **each of the 6
configurations** finds exactly as many solutions as an exhaustive enumeration
of all 288 grids. There are no duplicates, and every solution passes the
validator.

## 8. Experiments

**Setup.** All 21 instances are run with all 6 configurations, searching for
the first solution (experiment 1). The FC and MAC configurations also search
for two solutions, to decide uniqueness (experiment 2). Limits: 1,000,000
nodes or 20 s. Times are the median of 3 runs when a run takes under 5 s.

**Correctness of the 168 runs:**

- 115 runs returned solutions, and **115 / 115** were valid according to the
  independent validator;
- **147 / 147** finished runs agree with the recorded status;
- 21 runs reached the limit.

**Note on two measurements.** The computer went to sleep during two runs
(`multiple_01` with BT+MRV+FC and with BT+MRV+LCV+FC), which then reported 1,516 s
and 10,009 s against a 20 s limit, with very few nodes. A run that is really
working overshoots the limit by only milliseconds, so these two measurements
were invalid. They were re-executed with `--rerun-anomalies` (any run longer
than 1.5 × the limit): 8.1 s and 7.4 s, both SOLVED.

### 8.1 Status per category (SOLVED / NO_SOLUTION / LIMIT), first solution

| Category | BT | BT+MRV | BT+MRV+LCV | BT+MRV+FC | BT+MRV+LCV+FC | BT+MRV+LCV+MAC |
|---|---|---|---|---|---|---|
| easy (5) | 5/0/0 | 5/0/0 | 5/0/0 | 5/0/0 | 5/0/0 | 5/0/0 |
| medium (5) | 3/0/**2** | 4/0/**1** | 5/0/0 | 5/0/0 | 5/0/0 | 5/0/0 |
| hard (5) | 1/0/**4** | 1/0/**4** | 2/0/**3** | 5/0/0 | 5/0/0 | 5/0/0 |
| multiple (2) | 1/0/1 | 0/0/2 | 0/0/2 | 2/0/0 | 1/0/1 | 2/0/0 |
| nosol (4) | 0/4/0 | 0/4/0 | 0/4/0 | 0/4/0 | 0/4/0 | 0/4/0 |

### 8.2 Medians on instances finished by all six configurations

| Category | Config | Nodes | Assignments | Backtracks | Constraint checks | Time [ms] |
|---|---|---|---|---|---|---|
| easy (5) | BT | 2,002 | 2,001 | 1,920 | 59,022 | 28.9 |
| | BT+MRV | 106 | 105 | 24 | 179,957 | 83.9 |
| | BT+MRV+LCV | 97 | 96 | 15 | 159,358 | 84.0 |
| | BT+MRV+FC | 97 | 105 | 24 | 1,820 | 3.9 |
| | BT+MRV+LCV+FC | 92 | 96 | 15 | 1,673 | 4.2 |
| | BT+MRV+LCV+MAC | 82 | 81 | **0** | 3,051 | 9.2 |
| medium (3) | BT | 80,560 | 80,559 | 80,478 | 3,674,135 | 1,130.4 |
| | BT+MRV | 799 | 798 | 717 | 1,719,874 | 831.6 |
| | BT+MRV+LCV | 817 | 816 | 735 | 1,751,008 | 832.8 |
| | BT+MRV+FC | 601 | 798 | 717 | 12,962 | 17.7 |
| | BT+MRV+LCV+FC | 617 | 816 | 735 | 13,137 | 20.2 |
| | BT+MRV+LCV+MAC | 82 | 82 | 1 | 5,190 | 13.5 |
| nosol (4) | BT | 71,442 | 71,442 | 71,442 | 2,205,340 | 965.2 |
| | BT+MRV | 543 | 542 | 542 | 1,316,510 | 645.4 |
| | BT+MRV+LCV | 543 | 542 | 542 | 1,316,510 | 638.5 |
| | BT+MRV+FC | 412 | 542 | 542 | 8,864 | 17.4 |
| | BT+MRV+LCV+FC | 412 | 542 | 542 | 8,864 | 19.2 |
| | BT+MRV+LCV+MAC | 15 | 18 | 18 | 3,433 | 8.7 |

| Nodes | Constraint checks |
|---|---|
| ![](results/plots/nodes_all.png) | ![](results/plots/checks_all.png) |

### 8.3 Inference configurations on all categories (instances finished by all three)

| Category | BT+MRV+FC nodes / ms | BT+MRV+LCV+FC nodes / ms | BT+MRV+LCV+MAC nodes / ms |
|---|---|---|---|
| easy (5) | 97 / 3.9 | 92 / 4.2 | 82 / 9.2 |
| medium (5) | 601 / 17.7 | 617 / 20.2 | 91 / 18.0 |
| hard (5) | 30,637 / 996 | 34,207 / 1,217 | **192 / 103** |
| multiple (1) | 198,399 / 8,141 | 167,518 / 7,380 | **111 / 267** |
| nosol (4) | 412 / 17.4 | 412 / 19.2 | **15 / 8.7** |

![Run time, inference configurations](results/plots/time_inference.png)

### 8.4 Deciding uniqueness (search for two solutions)

| Category | FC: result | FC: median ms | MAC: result | MAC: median ms |
|---|---|---|---|---|
| easy | 5 unique | 4.4 | 5 unique | 10.3 |
| medium | 5 unique | 37.4 | 5 unique | 25.4 |
| hard | 5 unique | 5,739 | 5 unique | **739** |
| multiple | 1 multiple, **1 unknown (LIMIT)** | 7,310 | **2 multiple** | 1,006 |
| nosol | 4 none | 16.5 | 4 none | 7.5 |

MAC decided all 21 instances. On two `nosol` puzzles, propagation at the root
alone proves that there is no solution, with 0 search nodes.

## 9. Analysis

**Backtracking alone.** BT checks constraints only after choosing a value in
a fixed order. It needs 2,002 nodes on easy puzzles, about 80,000 on medium
ones, and reaches the limit on 4 of 5 hard puzzles. It is cheap per node, which
is why it is faster than BT+MRV on easy puzzles, but it does not scale.

**MRV (with Degree).** MRV reduces nodes by about 20× (easy) to 100× (medium)
and lets BT solve one more medium puzzle. Without inference, MRV has to compute
the legal values of every unassigned variable at every node: about 1,700–2,400
checks per node, against about 30–45 for BT. On easy puzzles this means 3× more checks
in total than BT, so MRV alone saves nodes but not time there. On medium and
unsolvable puzzles, the saving in nodes outweighs the cost per node.

**LCV.** The effect is small and not consistent. LCV saves about 9% of the
assignments on easy puzzles, but makes 2–17% more on medium and hard ones. On
the unsolvable instances it changes nothing, because the whole space must be
explored in any order. This matches theory: LCV can only help to find the
*first* solution sooner, and its counting rule (options removed from
neighbours) is a weak predictor when the cage sums dominate the structure. It
is kept in the full configuration because it does not hurt MAC.

**Forward checking.** BT+MRV and BT+MRV+FC make **exactly the same
assignments** on every instance, and a test confirms this. FC keeps in its
domains the same information that MRV-without-inference recomputes at every
node: the values consistent with the assignment. FC therefore explores the
same tree, but with **about 100–150× fewer constraint checks**, and it is 20–50×
faster. With FC, every hard puzzle is solved.

**MAC (constraint propagation).** Arc consistency on ≠, together with GAC on
the cages, removes most of the search:

- 0 backtracks on easy puzzles;
- 192 instead of about 30,000 nodes on hard puzzles (160×), and 10× less time;
- every uniqueness question decided, where FC reached the limit on one.

The price is a much higher cost per node, because every cage revision solves a
small matching problem. On easy puzzles MAC is therefore 2× slower than FC.
The benefit grows with difficulty.

**Do the results match theory?** Yes:

- more inference means fewer nodes and a higher cost per node;
- MRV is effective only when it sees reduced domains;
- value ordering cannot help on unsolvable instances;
- FC equals "MRV over legal values" in its search tree.

**Recommendation.** Use BT+MRV+LCV+MAC (the default) for medium and harder
puzzles, and always when uniqueness must be decided. On very easy puzzles,
BT+MRV+FC is about 2× faster.

## 10. Limitations

- All instances are synthetic. Published puzzles are designed to require
  specific deduction techniques, so their difficulty may differ from that of
  random cage partitions.
- The sample is small: 5 instances per difficulty and 2 with multiple
  solutions. The trends are consistent, but the exact factors are indicative.
- MAC handles AllDifferent as binary ≠ constraints. Full GAC for AllDifferent
  (Régin's matching algorithm) or rules such as "the 45 rule" for units and
  cages would prune more.
- Python is slow per node. Absolute times depend on the machine, and two
  measurements had to be repeated after the system went to sleep (Section 8).
- LCV counts removed options. Other scores, such as the product of the
  remaining domain sizes, were not tried.

## 11. References

- S. Russell, P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed.,
  Pearson, 2020, Ch. 6 (CSP, backtracking, MRV, Degree, LCV, forward checking,
  AC-3, MAC).
- A. K. Mackworth. Consistency in networks of relations. *Artificial
  Intelligence*, 8(1), 1977.
- R. M. Haralick, G. L. Elliott. Increasing tree search efficiency for
  constraint satisfaction problems. *Artificial Intelligence*, 14(3), 1980.
- J.-C. Régin. A filtering algorithm for constraints of difference in CSPs.
  *AAAI 1994*.
- H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research
  Logistics Quarterly*, 2, 1955.
