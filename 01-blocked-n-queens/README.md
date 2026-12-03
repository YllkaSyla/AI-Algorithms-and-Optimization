# Blocked N-Queens with A* Search

Assignment 1 of the course *Artificial Intelligence*. The Blocked N-Queens problem
is solved with the A* algorithm. Three heuristics are compared, and an admissible
heuristic is proposed on the basis of that comparison and proved correct.

All numbers in this document come from real runs of the code in this folder.
They were produced on Windows 11 with Python 3.14.5. Raw data are in
[`results/tables/`](results/tables/) and figures are in [`results/plots/`](results/plots/).

---

## Contents

1. [Problem description](#1-problem-description)
2. [Goal of the implementation](#2-goal-of-the-implementation)
3. [Search formulation](#3-search-formulation)
4. [The A* algorithm](#4-the-a-algorithm)
5. [The three heuristics](#5-the-three-heuristics)
6. [The proposed admissible heuristic](#6-the-proposed-admissible-heuristic)
7. [Experimental setup](#7-experimental-setup)
8. [Results](#8-results)
9. [Comparison and discussion](#9-comparison-and-discussion)
10. [Testing and verification](#10-testing-and-verification)
11. [Project structure](#11-project-structure)
12. [Installation and usage](#12-installation-and-usage)
13. [Conclusions](#13-conclusions)
14. [Limitations](#14-limitations)
15. [References](#15-references)

---

## 1. Problem description

**N-Queens.** Place N queens on an N×N chessboard so that no two queens attack
each other. Two queens attack each other when they share a row, a column or a
diagonal.

**Blocked N-Queens** (Namasivayam & Truszczynski, ASP Competition) adds a set
*B* of blocked squares. No queen may stand on a blocked square. A blocked square
does **not** stop an attack: it only forbids placement.

A placement *Q* is a valid solution if and only if:

1. |Q| = N;
2. every row contains exactly one queen;
3. every column contains exactly one queen;
4. no two queens share a diagonal, i.e. |r₁ − r₂| ≠ |c₁ − c₂|;
5. no queen stands on a square of *B*.

**Official format** (1-based indices). The instance file contains `num(1). … num(N).`
for the size and `block(i,j).` for each blocked square. A solution is a set of
atoms `queen(i,j)`. The official example is
[`data/instances/official_example.lp`](data/instances/official_example.lp):
N = 4 with blocks (1,1), (2,2), (4,3). It has exactly **one** solution, namely
`queen(1,3) queen(2,1) queen(3,4) queen(4,2)`. Our solver and the independent
oracle both return this solution.

**Effect of the blocks on the search space.** Blocks shrink the domain of each
row, so there are fewer branches. They also remove solutions, so the search
meets dead ends more often, and an instance can become unsolvable (for example,
when a whole row or column is blocked). Fewer blocks therefore do not
necessarily mean an easier search.

## 2. Goal of the implementation

- A correct, deterministic and tested implementation of A* for Blocked N-Queens.
- Three heuristics that estimate the remaining cost in genuinely different ways.
- An objective comparison on identical instances, limits and tie-breaking.
- An admissible heuristic proposed from that comparison and proved
  mathematically, then verified exhaustively against the exact cost h\*.

## 3. Search formulation

The formulation is **incremental**: queens are placed row by row.

| Component | Definition |
|---|---|
| **State** | Tuple *s* = (c₀, …, c_{k−1}): the queen of row *i* stands in column cᵢ. Only consistent placements are represented. |
| **Initial state** | `()`: the empty board, k = 0. |
| **Goal state** | k = N. Every reachable state is consistent, so a full state is a solution. Each solution is still validated independently. |
| **Actions** | Place a queen in row k, in a column *c* ∈ D_k(s). |
| **Domain** | D_r(s) = { c : (r,c) ∉ B, c ∉ {c₀..c_{k−1}}, ∀i<k: \|r−i\| ≠ \|c−cᵢ\| }. |
| **Step cost** | 1 per placed queen, so **g(s) = k**. |
| **Heuristic h(s)** | Estimate of the remaining cost (Section 5). |
| **Evaluation** | **f(s) = g(s) + h(s)**: the cost paid so far plus the estimated cost to finish. A* always expands the frontier node with the smallest *f*. |

### Theoretical properties of the formulation

These properties were stated before implementation. They are essential for
interpreting the results.

- **K1. Uniform solution cost.** Every solution costs exactly N, so for each state
  h\*(s) = N − k if *s* can be completed, and h\*(s) = +∞ otherwise.
  Optimality is therefore trivial. In this model, admissibility means in
  practice "never declare a completable state dead".
- **K2. Plateau of f.** Every admissible h satisfies h ≤ N − k on completable
  states. For h₁ = N − k, every node has f = N. An admissible heuristic can be
  informative in only two ways: by returning +∞ for provably dead states
  (pruning), or through **tie-breaking**.
- **K3. The perfect heuristic is a decision problem.** Computing h\* means
  deciding whether a partial placement can be completed. The N-Queens
  completion problem is NP-complete (Gent, Jefferson & Nightingale, 2017).
- **K4. The search space is a tree.** A state determines its unique parent (its
  prefix) and its g. Duplicates cannot occur. The `closed` set and the `best_g`
  table are implemented as required, and no duplicate was found in any of the
  experiments.
- **K5. Unsolvable instances require exhausting the tree**, so limits are needed.
  The status *proven unsolvable* is kept separate from *stopped by a limit*.

## 4. The A* algorithm

Implementation: [`src/astar.py`](src/astar.py).

```
A*(instance, h, tiebreak = None):
    s0 = (); if h(s0) = ∞: return UNSOLVABLE
    OPEN = heap{(h(s0), 0, tb(s0), counter, s0)};  best_g = {s0: 0};  CLOSED = ∅
    while OPEN ≠ ∅:
        pop the entry with the smallest key; s = its state
        if s ∈ CLOSED: continue                    # stale entry
        if s is a goal: return SOLVED(s)            # goal test on expansion
        if the expansion or time limit is reached: return LIMIT
        CLOSED ← CLOSED ∪ {s}
        for each consistent successor s':
            if s' ∈ CLOSED or g+1 ≥ best_g[s']: continue
            if h(s') = ∞: pruned += 1; continue    # provably dead
            best_g[s'] = g+1; push (g+1+h(s'), −(g+1), tb(s'), counter, s')
    return UNSOLVABLE                               # frontier exhausted
```

Design decisions:

- **Priority key `(f, −g, tb, counter)`.** Among equal *f*, deeper nodes come
  first. `counter` makes the search deterministic. `tb` is 0 for all heuristics
  in the main comparison. The **same rule is used for every heuristic**; a
  non-zero tie-breaker appears only in the separately labelled variants of
  Section 6.4.
- **Goal test on expansion,** as in classic A*.
- **Nodes with h = +∞ are discarded,** because they provably cannot lead to a
  goal. This never discards a solution.
- **Limits bound the number of expansions,** so they are checked after the goal
  test. A goal already at the top of the frontier is still returned (Section 10
  describes the bug this fixed).
- **Solution path.** The goal state contains its whole history, so the sequence
  of actions place(row, col) is read directly from it.

**Statistics** (identical definitions in code and in this document):

| Metric | Meaning |
|---|---|
| `expanded` | nodes removed from OPEN and expanded |
| `generated` | consistent successors created |
| `pruned` | generated successors with h = +∞ |
| `visited` | distinct states discovered (`len(best_g)`, including the root) |
| `max_frontier` | peak size of OPEN, a proxy for memory |
| `dup_skips` | duplicates detected (0, as predicted by K4) |
| `cost` | g of the goal (always N) |

## 5. The three heuristics

Implementation: [`src/heuristics.py`](src/heuristics.py). Notation:
U = {k, …, N−1} is the set of unassigned rows. Domains are bitmasks, so |D_r| is
a popcount.

### h₁: remaining queens

**h₁(s) = N − k**

- *Intuition:* each missing queen costs at least one action.
- *Admissible:* yes. h₁ = h\* on completable states, and h₁ < ∞ = h\* on dead states.
- *Consistent:* yes, since h₁(s) = 1 + h₁(s').
- *Expected impact:* none. f = N everywhere, so A* is guided only by the
  tie-breaking rule. This is the baseline.

### h₂: forward checking (domain wipe-out)

**h₂(s) = +∞ if ∃ r ∈ U with D_r(s) = ∅, otherwise N − k**

- *Intuition:* if some future row has no legal square, the state is a dead end.
- *Admissible:* domains only shrink along a path, so an empty domain can never be
  filled again and h\* = +∞.
- *Consistent:* D_r(s') ⊆ D_r(s), so +∞ is inherited by successors.
- *Expected impact:* early pruning of dead branches, at a cost of O((N−k)·k) per
  evaluation.

### h₃: domain tightness (not admissible)

**h₃(s) = Σ_{r∈U} N / |D_r(s)|**, and +∞ if some |D_r| = 0

- *Intuition:* a row with few options is "expensive" to fill. States that leave
  the remaining rows many options are preferred (the least-constraining
  principle).
- *Not admissible:* |D_r| ≤ N, so every term is ≥ 1 and h₃ ≥ N − k.
  **Counterexample:** N = 4, block (0,0), initial state. Here h\* = 4, but
  h₃ = 4/3 + 1 + 1 + 1 ≈ 4.33.
- *Practical effect:* h₃ returns +∞ only when a domain is empty, so it never
  discards a solution. All its solutions are valid (K1), but it carries no
  theoretical guarantee.

The three heuristics evaluate states differently: h₁ counts, h₂ tests
feasibility, and h₃ measures the size of the domains.

## 6. The proposed admissible heuristic

### 6.1 How the comparison led to the proposal

| Observation (Section 8) | Consequence |
|---|---|
| Pruning reduces expansions systematically: h₂ needs 0.43× and h_adm 0.26× the expansions of h₁. Among admissible heuristics, informedness equals the share of dead states recognised. | The heuristic should recognise **as many dead states as possible**. |
| h₃ carries useful ordering information, but as part of *f* it turns A* into a near breadth-first search (Section 8.7). | Use that information **outside f**, only as a tie-breaker. |

### 6.2 Definition

Relax the diagonal constraints **among the unassigned rows**. Diagonals attacked
by queens already placed stay excluded through D_r. Let G(s) be the bipartite
graph with rows U on one side, columns on the other, and an edge (r, c) for
every c ∈ D_r(s).

**h_adm(s) = +∞ if G(s) has no perfect matching (maximum matching < |U|),
otherwise N − k.**

The maximum matching is computed with Kuhn's augmenting-path algorithm.

**Recommended configuration:** h_adm with h₃ as a **secondary tie-breaker**,
i.e. key `(f, −g, h₃, counter)`. The values of h, and therefore admissibility,
are unchanged.

### 6.3 Proofs

**Admissibility** means h(s) ≤ h\*(s) for every reachable state.

**Theorem 1 (h_adm is admissible).** Let *s* be completable and let σ be a valid
completion. For every r ∈ U, σ(r) ∈ D_r(s): the square is not blocked and is not
attacked by the placed queens. The columns σ(r) are pairwise distinct. Hence
{(r, σ(r))} is a perfect matching of G(s), and h_adm(s) = N − k = h\*(s).

By contraposition, if G(s) has no perfect matching then *s* is not completable,
h\*(s) = +∞, and h_adm(s) = +∞ ≤ h\*(s). ∎

**Theorem 2 (h_adm is consistent: h(s) ≤ 1 + h(s')).**

- If h(s) is finite, then h(s') ∈ {N−k−1, +∞}, and the inequality holds in both cases.
- If h(s) = +∞, suppose G(s') with s' = s + (k, c) had a perfect matching M'.
  Since D_r(s') ⊆ D_r(s) and column c is not used by M', the set M' ∪ {(k, c)}
  would be a perfect matching of G(s), a contradiction. Hence h(s') = +∞. ∎

**Theorem 3 (dominance).** h_adm ≥ h₂ ≥ h₁ on every state, because an empty
domain makes a perfect matching impossible. All three put every frontier node
at f = N, so with a common tie-breaking rule the order of expansion is the same
and pruning can only remove nodes:
**expanded(h_adm) ≤ expanded(h₂) ≤ expanded(h₁)**.

The same argument holds for the variants with the h₃ tie-breaker. The tests
assert this property, and the experiments confirm it.

**Admissible vs. non-admissible.** An admissible heuristic never overestimates,
which guarantees that A* returns an optimal solution. Here that means it never
prunes a solvable state. A non-admissible heuristic such as h₃ may overestimate.
In general that can cost optimality. In this model every solution costs N, so
the real danger is a wrong +∞, which would delete solutions. h₃ never produces
one, but it gives no guarantee, and it violates both admissibility and
consistency in practice (Section 6.5).

### 6.4 Tie-breaker ablation

Script: [`experiments/compare_tiebreak.py`](experiments/compare_tiebreak.py).
Table: [`results/tables/tiebreak.md`](results/tables/tiebreak.md).
The table shows the median number of expanded nodes on the same 384 instances,
counting only instances finished by all four configurations. "1 L" means one
LIMIT run.

| N | h₂ | h₂+tb | h_adm | **h_adm+tb** |
|---|---|---|---|---|
| 8 | 41 | 26 | 30 | **20** |
| 12 | 111 | 89 | 75 | **63** |
| 16 | 3,277 | 181 | 1,740 | **125** |
| 20 | 47,557 | 154 | 21,992 | **90** |
| 24 | 99,206 (1 L) | 1,104 (0 L) | 32,376 (1 L) | **720 (0 L)** |

![Tie-breaker ablation](results/plots/tiebreak_expanded.png)

- **Most of the improvement comes from the tie-breaker,** which acts as value
  ordering among siblings. It helps h₂ almost as much as h_adm. With it, both
  configurations solve all 6 instances at N = 24, including the one that no
  configuration without it solved within 30 s.
- **h_adm+tb never expands more nodes than h₂+tb:** it expands fewer on 359 of
  384 instances (93%) and the same number on the other 25. This agrees with
  Theorem 3.
- **On the 26 unsolvable instances the tie-breaker changes nothing:** the
  expansions are identical, because an exhaustive search expands the same set
  of nodes in any order.
- **Run time:** h₂+tb is faster than h_adm+tb on 91% of the instances, because
  one evaluation of h_adm costs 4–7 times more (Section 8.6).

### 6.5 Exhaustive empirical verification

Script: [`experiments/verify_admissibility.py`](experiments/verify_admissibility.py).
The check covers **all 30,940 reachable states** of 81 instances with N = 4–9.
The instances include solvable and unsolvable ones, a fully blocked row, a fully
blocked column, the official example, and three block distributions. h\* comes
from the independent oracle.

| Heuristic | Overestimations | Wrong +∞ | Max. overestimation | Consistency violations | Dead states detected |
|---|---|---|---|---|---|
| h₁ | 0 | 0 | 0 | 0 | 0 / 24,605 (0.0%) |
| h₂ | 0 | 0 | 0 | 0 | 15,449 / 24,605 (62.8%) |
| h₃ | **5,322** | 0 | **28.0** | **4,656** | 15,449 / 24,605 (62.8%) |
| **h_adm** | **0** | **0** | **0** | **0** | **18,531 / 24,605 (75.3%)** |

This verification confirms the proofs; it does not replace them. h₃ violates
admissibility on 69 of the 81 instances, even though every solution it finds is
valid.

## 7. Experimental setup

Scripts: [`experiments/run_experiments.py`](experiments/run_experiments.py),
[`experiments/heuristic_analysis.py`](experiments/heuristic_analysis.py),
[`experiments/compare_heuristics.py`](experiments/compare_heuristics.py).

**Instances.** Only the example on the official page is available. No benchmark
files are linked from the problem page, so all other instances are generated
with [`src/generators.py`](src/generators.py) and stored in the official format
in [`data/instances/generated/`](data/instances/generated/), 384 files in total.
For a given size N and density p, every generator blocks exactly round(p·N²)
squares. The seeds are strings, so every instance can be regenerated exactly.

- *uniform*: squares are chosen uniformly at random;
- *clustered*: contiguous blobs grown from random centres;
- *diagonal*: squares on the two main diagonal bands (|r−c| ≤ 1 or |r+c−(N−1)| ≤ 1).

| Suite | Instances | Limits | Timing |
|---|---|---|---|
| `main` | N ∈ {6,8,10,12,14,16} × p ∈ {0.05,0.10,0.20,0.30} × 3 distributions × 5 seeds, plus the unblocked board for each N: 366 | 100,000 expansions / 20 s | median of 3 runs |
| `large` | N ∈ {18,20,24} × p ∈ {0.05,0.10}, uniform, 3 seeds: 18 | 100,000 expansions / 20 s | median of 3 runs |
| `large` with equal time | the same 18 | **30 s** for every heuristic (2,000,000 expansions only as a memory guard) | 1 run |

**Fairness.**

- Every heuristic runs on the same instances, with the same limits and the same
  tie-breaking rule.
- Metrics are compared only on instances that **every** compared heuristic
  finished.
- LIMIT runs are counted separately. **LIMIT is never interpreted as
  "unsolvable".**
- Repeated runs are checked to give identical statistics and solutions.

**Ground truth.** For N ≤ 16, the independent exact solver
[`src/oracle.py`](src/oracle.py) decides solvability, and every A* answer is
checked against it.

**Why the equal-time suite exists.** The 100,000-expansion cap favours
heuristics that are expensive per node. At N ≥ 20, h₁ and h₂ reached the cap in
1–6 s, while h₃ was stopped by the 20 s clock. The equal-time rerun gives every
heuristic the same wall-clock budget. For N ≥ 18, Section 8 uses the equal-time
results.

## 8. Results

The full generated summary is [`results/tables/summary.md`](results/tables/summary.md).

### 8.1 Correctness of all runs

- 1,328 SOLVED runs: all solutions are valid and all have cost N.
- 1,393 answers were checked against the oracle: all are consistent.
- 0 duplicate states were detected in any run.

### 8.2 Status per N (S / U / L = SOLVED / UNSOLVABLE / LIMIT)

| N | Instances | h₁ | h₂ | h₃ | h_adm |
|---|---|---|---|---|---|
| 6 | 61 | 42 / 19 / 0 | 42 / 19 / 0 | 42 / 19 / 0 | 42 / 19 / 0 |
| 8 | 61 | 57 / 4 / 0 | 57 / 4 / 0 | 57 / 4 / 0 | 57 / 4 / 0 |
| 10 | 61 | 59 / 2 / 0 | 59 / 2 / 0 | 59 / 2 / 0 | 59 / 2 / 0 |
| 12 | 61 | 60 / 1 / 0 | 60 / 1 / 0 | 60 / 1 / 0 | 60 / 1 / 0 |
| 14 | 61 | 60 / 0 / 1 | 61 / 0 / 0 | 40 / 0 / **21** | 61 / 0 / 0 |
| 16 | 61 | 59 / 0 / 2 | 61 / 0 / 0 | 14 / 0 / **47** | 61 / 0 / 0 |
| 18 * | 6 | 6 / 0 / 0 | 6 / 0 / 0 | 0 / 0 / **6** | 6 / 0 / 0 |
| 20 * | 6 | 6 / 0 / 0 | 6 / 0 / 0 | 0 / 0 / **6** | 6 / 0 / 0 |
| 24 * | 6 | 5 / 0 / 1 † | 5 / 0 / 1 | 0 / 0 / **6** | 5 / 0 / 1 |

\* Equal 30 s budget. † On this run h₁ was stopped by the 2,000,000-expansion
memory guard after 17 s, not by the clock.

![Share of runs stopped by a limit](results/plots/limit_rate.png)

### 8.3 All four heuristics

Medians over the instances finished by all four heuristics:

| N | Instances | Expanded h₁ / h₂ / h₃ / h_adm | Time [ms] h₁ / h₂ / h₃ / h_adm | max_frontier h₃ vs h_adm |
|---|---|---|---|---|
| 6 | 61 | 31 / 17 / 19 / 15 | 0.16 / 0.18 / 0.23 / 0.30 | 15 vs 7 |
| 8 | 61 | 99 / 41 / 121 / 30 | 0.46 / 0.53 / 2.27 / 0.97 | 142 vs 13 |
| 10 | 61 | 108 / 52 / 708 / 37 | 0.70 / 0.88 / 25.65 / 1.79 | 1,222 vs 21 |
| 12 | 61 | 278 / 111 / 4,987 / 75 | 1.53 / 2.13 / 248.43 / 4.69 | 11,957 vs 34 |
| 14 | 39 | 1,651 / 666 / 32,824 / 386 | 11.47 / 18.46 / 2,966.79 / 23.08 | 88,129 vs 41 |
| 16 | 13 | 3,983 / 1,293 / 66,246 / 678 | 24.42 / 39.52 / 5,128.91 / 57.87 | 164,430 vs 47 |

![Expanded nodes, all four heuristics](results/plots/expanded_all_four.png)

### 8.4 Admissible heuristics up to N = 24

Medians over the instances finished by h₁, h₂ and h_adm. For N ≥ 18 the
equal-time suite is used.

| N | Instances | Expanded h₁ | Expanded h₂ | Expanded h_adm | Time h₁ | Time h₂ | Time h_adm |
|---|---|---|---|---|---|---|---|
| 6 | 61 | 31 | 17 | 15 | 0.16 ms | 0.18 ms | 0.30 ms |
| 10 | 61 | 108 | 52 | 37 | 0.70 ms | 0.88 ms | 1.79 ms |
| 12 | 61 | 278 | 111 | 75 | 1.53 ms | 2.13 ms | 4.69 ms |
| 14 | 60 | 1,650 | 673 | 418 | 10.6 ms | 18.1 ms | 23.8 ms |
| 16 | 59 | 7,645 | 3,215 | 1,709 | 61 ms | 105 ms | 137 ms |
| 18 | 6 | 24,686 | 9,514 | 4,942 | 0.24 s | 0.42 s | 0.60 s |
| 20 | 6 | 131,882 | 47,557 | 21,992 | 0.92 s | 1.78 s | 1.87 s |
| 24 | 5 | 251,334 | 99,206 | 32,376 | 2.10 s | 4.33 s | 3.74 s |

| Expanded nodes | Run time |
|---|---|
| ![](results/plots/expanded_admissible.png) | ![](results/plots/time_admissible.png) |

**Head to head** (instances where both heuristics finished):

| Pair | Instances | a expands fewer | a is faster |
|---|---|---|---|
| h_adm vs h₂ | 383 | 376 (98%), equal on 7 | 37 (10%) |
| h_adm vs h₁ | 380 | 380 (100%) | 21 (6%) |
| h₂ vs h₁ | 380 | 380 (100%) | 52 (14%) |
| h₃ vs h₁ | 296 | 93 (31%) | 24 (8%) |
| h₃ vs h₂ | 298 | 29 (10%), equal on 28 | 21 (7%) |

### 8.5 Effect of density and distribution (N = 10–16)

Each cell gives the median per-instance ratio to h₁, as *expanded ratio / time
ratio*, followed by the number of LIMIT runs.

| Density p | Instances | h₂ | h₃ | h_adm |
|---|---|---|---|---|
| 0 | 4 | 0.448 / 1.59 | 43.5 / 434 (2 L) | 0.292 / 3.25 |
| 0.05 | 60 | 0.442 / 1.65 | 22.4 / 138 (30 L) | 0.295 / 2.79 |
| 0.10 | 60 | 0.436 / 1.56 | 23.5 / 204 (20 L) | 0.271 / 2.43 |
| 0.20 | 60 | 0.408 / 1.50 | 12.9 / 110 (13 L) | 0.255 / 2.43 |
| 0.30 | 60 | 0.379 / 1.43 | 2.60 / 21.5 (3 L) | 0.210 / 2.12 |

| Distribution | Instances | h₂ | h₃ | h_adm |
|---|---|---|---|---|
| clustered | 80 | 0.441 / 1.57 | 4.21 / 33.6 (21 L) | 0.263 / 2.38 |
| diagonal | 80 | 0.423 / 1.51 | 10.5 / 73.2 (23 L) | 0.266 / 2.46 |
| uniform | 80 | 0.425 / 1.52 | 14.8 / 127 (22 L) | 0.254 / 2.44 |

| By density | By distribution |
|---|---|
| ![](results/plots/ratio_by_density.png) | ![](results/plots/ratio_by_distribution.png) |

- Pruning gains more as density grows: h_adm falls from 0.30× to 0.21× of h₁.
- h₃ improves strongly with density, because its search tree becomes small, but
  it stays worse than h₁ on median.
- The distribution of blocks barely affects the admissible heuristics. For h₃,
  clustered blocks are the least harmful and uniform blocks the most.
- Unsolvable instances with N ≥ 10 are rare in this suite (3). On them h_adm
  needs 0.044× the expansions and 0.41× the time of h₁. The sample is too small
  for a general claim.

### 8.6 Cost of one heuristic evaluation

Median time per call, measured on 400 random reachable states per N (uniform,
p = 0.10):

| N | h₁ | h₂ | h₃ | h_adm | Complexity |
|---|---|---|---|---|---|
| 8 | 0.09 µs | 4.76 µs | 4.56 µs | 18.2 µs | |
| 16 | 0.09 µs | 9.32 µs | 9.83 µs | 45.8 µs | h₁: O(1) |
| 24 | 0.09 µs | 19.7 µs | 21.5 µs | 115 µs | h₂: O((N−k)·k), stops early |
| 32 | 0.14 µs | 41.0 µs | 43.3 µs | 293 µs | h₃: Θ((N−k)·k); h_adm: O((N−k)·k) + matching, O(N³) worst case |

![Cost of one heuristic evaluation](results/plots/heuristic_cost.png)

Run time is roughly (generated nodes) × (cost of h) plus the cost of the queue.
h_adm halves the number of nodes compared with h₂, but each node costs about
2.5 times more (measured time per expansion). This explains why h_adm expands
fewer nodes but is rarely faster. As N grows, the gap in nodes widens: the ratio
h_adm/h₂ falls from 0.53 at N = 16 to 0.33 at N = 24, and at N = 24 the median
time of h_adm is lower than that of h₂ (3.74 s vs 4.33 s, 5 instances).

### 8.7 Why h₃ performs poorly: an f-bottleneck argument

When domains shrink, the terms N/|D_r| grow. Just before a goal, the last row
usually has |D| = 1 and contributes **N** by itself. So the parent of a goal has
f ≈ (N−1) + N = 2N − 1. For the unblocked N = 10 board, the mean f over
completable states rises from 10 at the root to about 31 at depth 7:

![f along the depth of the tree](results/plots/f_by_depth.png)

**Proposition (best-first search).** Let F\* = min over solution paths P of
max_{n∈P} f(n). Every node that is reachable from the root through nodes with
f < F\* must be expanded before a goal can be returned.

We computed F\* exactly on the complete reachable tree and counted these
**forced** nodes. This count is a proven lower bound on expansions.

| Instance | F\* (h₃) | Forced expansions (lower bound) | Measured expanded (h₃) |
|---|---|---|---|
| classic_n8 | 20.0 | 229 | 233 |
| classic_n10 | 23.3 | 1,693 | 1,804 |
| uniform_n10_p0.10_s0 | 24.3 | 871 | 878 |
| uniform_n10_p0.10_s1 | 25.8 | 1,101 | 1,149 |
| uniform_n10_p0.10_s2 | 24.3 | 928 | 933 |
| clustered_n10_p0.20_s0 | 29.8 | 878 | 896 |
| clustered_n10_p0.20_s1 | 30.8 | 116 | 123 |
| clustered_n10_p0.20_s2 | 41.0 | 2,630 | 2,735 |

The lower bound explains **94–99.5 %** of the measured expansions. h₃ forces A*
to expand almost all shallow nodes before it can go deep, so the search behaves
like breadth-first search, with a frontier of up to 164,430 nodes at N = 16. For
h₁, h₂ and h_adm, F\* = N and the bound is 0: their order is decided by the
tie-breaking rule (K2).

## 9. Comparison and discussion

**Which heuristic performs best?**

- *Fewest expansions:* h_adm. It expands fewer nodes than h₂ on 98% of the
  instances and fewer than h₁ on all of them. With the h₃ tie-breaker the
  effect is much larger (Section 6.4).
- *Fastest:* h₁ on solvable instances up to N = 24, because each evaluation is
  almost free and the DFS-like order (K2) reaches a solution early. With the
  tie-breaker, h₂+tb is fastest.
- *Least memory:* h₁, h₂ and h_adm keep frontiers of O(N²) at most (61–64 nodes
  at N = 16). h₃ is orders of magnitude worse.
- *Worst:* h₃. It is not admissible, and as a component of f it is
  counter-productive.

**Do the results match theory?** Yes, on every point that can be checked:

- dominance h_adm ≥ h₂ ≥ h₁ and the nested expansion sets (Theorem 3);
- identical expansions on unsolvable instances, regardless of ordering;
- 0 duplicates (K4);
- admissibility and consistency on all states (Theorems 1 and 2);
- the f-bottleneck lower bound explains the cost of h₃.

**Limitations of each heuristic.**

- h₁ cannot see dead ends. On unsolvable or dense instances it explores
  unnecessary subtrees; for example, a blocked column is invisible to it.
- h₂ detects only empty domains, not conflicts between rows that compete for
  the same columns.
- h_adm costs a matching per generated node, and it ignores diagonals among
  unassigned rows, so it does not detect every dead end (75% in Section 6.5).
- h₃ overestimates, gives no guarantees, and needs exponential memory in
  practice.

## 10. Testing and verification

Run with `python -m pytest -q`. Result: **241 passed**.

| File | What it verifies |
|---|---|
| `test_board.py` | parser and writer, 1-/0-based indices, malformed input, N = 50 and a fully blocked board |
| `test_state.py` | domains and successors computed by hand, and cross-checked against the oracle on every prefix |
| `test_validation.py` | each of the five conditions separately, empty placements, two queens on one square, N = 2 checked exhaustively |
| `test_oracle.py` | solution counts for N = 1…8 (OEIS A000170), 2,057 reachable states for 8-Queens, h\* |
| `test_heuristics.py` | h ≤ h\* and consistency on every state of 33 instances, the counterexample for h₃, h(goal) = 0, dominance |
| `test_astar.py` | all four heuristics on boards with and without blocks, solvable and unsolvable boards, N = 1…18, a fully blocked board, blocked rows and columns, a board whose only free squares form one solution, LIMIT by expansions and by time, a differential test against the oracle (60 random instances with N = 4–8, plus 12 instances with N = 10), and the documented nested-expansion property |
| `test_generators.py` | exact block counts, determinism, unsolvable constructions |

**Bug found by the tests.** The expansion limit was originally checked before a
node was popped from the frontier. With exactly the number of expansions the
search needed, A* returned LIMIT even though the goal was the next node to be
popped. The limits are now checked after the goal test.
`test_expansion_budget_is_exact` guards this for all heuristics.

## 11. Project structure

```
01-blocked-n-queens/
├── solve.py                  # CLI: solve one instance
├── src/
│   ├── board.py              # Instance, official .lp format
│   ├── state.py              # State, domains (bitmasks), successors
│   ├── heuristics.py         # h1, h2, h3, h_adm (+ Kuhn matching)
│   ├── astar.py              # A*, statistics, SOLVED/UNSOLVABLE/LIMIT
│   ├── oracle.py             # independent exact solver and h* (verification only)
│   ├── validation.py         # independent validation of solutions
│   ├── generators.py         # seeded instance generators
│   └── visualization.py      # ASCII board
├── experiments/
│   ├── run_experiments.py    # suites -> results/tables/runs_*.csv
│   ├── heuristic_analysis.py # cost per evaluation, f-bottleneck analysis
│   ├── compare_heuristics.py # tables (summary.md) and plots
│   ├── verify_admissibility.py
│   └── compare_tiebreak.py   # Phase 6 ablation
├── tests/                    # pytest, 241 tests
├── data/instances/           # official example + 384 generated instances
└── results/{tables,plots}/
```

The oracle shares no code with the search (it does not use `State`, bitmasks
or heuristics), so a bug in the search cannot hide by also appearing in the
verifier.

## 12. Installation and usage

```bash
python -m pip install -r requirements.txt     # from the repository root
cd 01-blocked-n-queens

python -m pytest -q                            # 241 tests

# solve one instance
python solve.py data/instances/official_example.lp --heuristic all
python solve.py --random uniform --n 24 --p 0.10 --heuristic h_adm --tiebreak h3

# reproduce the experiments (about 30 + 11 + 12 minutes on the reference machine)
python experiments/run_experiments.py --suite main
python experiments/run_experiments.py --suite large
python experiments/run_experiments.py --suite large --max-expansions 2000000 \
       --time-limit 30 --repeats 1 --out results/tables/runs_large_time.csv
python experiments/heuristic_analysis.py
python experiments/compare_heuristics.py
python experiments/verify_admissibility.py

# Phase 6 tie-breaker ablation
python experiments/run_experiments.py --suite main  --configs "h_adm,h_adm+tb" --out results/tables/runs_main_tb.csv
python experiments/run_experiments.py --suite main  --configs "h2,h2+tb"       --out results/tables/runs_main_tb_h2.csv
python experiments/run_experiments.py --suite large --configs "h_adm,h_adm+tb" --max-expansions 2000000 \
       --time-limit 30 --repeats 1 --out results/tables/runs_large_time_tb.csv
python experiments/run_experiments.py --suite large --configs "h2,h2+tb"       --max-expansions 2000000 \
       --time-limit 30 --repeats 1 --out results/tables/runs_large_time_tb_h2.csv
python experiments/compare_tiebreak.py
```

Expansion counts are deterministic and reproduce exactly. Run times depend on
the machine and its load: only ratios measured within one session should be
compared.

## 13. Conclusions

1. A* solves Blocked N-Queens correctly in all 1,393 runs that were checked
   against the oracle. Every solution is valid and has cost N.
2. With uniform cost, **every admissible heuristic leaves f constant (= N)**.
   Admissible heuristics can only help through pruning and tie-breaking, and in
   these experiments **a good tie-breaker matters more than the heuristic
   itself**.
3. h₂ and h_adm reduce expansions by 2–4× (and up to 8× at N = 24) compared with
   h₁, and the reduction grows with density. h₃, although it looks informative,
   increases expansions by orders of magnitude. The f-bottleneck argument
   explains this precisely.
4. **Proposed admissible heuristic: h_adm** (bipartite-matching relaxation),
   used with h₃ as a tie-breaker. It is proved admissible and consistent, has 0
   violations on 30,940 states, recognises more dead states than any other
   admissible heuristic tested (75.3%), and needs the fewest expansions of all
   configurations: for example 720 instead of 251,334 for h₁ at N = 24.
5. When wall-clock time is the only criterion and N ≤ 24, **h₂+tb** is the
   practical alternative: it has the same guarantees, weaker pruning, and
   cheaper evaluations.

## 14. Limitations

- Apart from the official example, all instances are generated in the official
  format.
- Few unsolvable instances with N ≥ 10 (3 in `main`), so no general claim is made
  about large unsolvable instances.
- The all-four comparison at N = 14 and 16 uses only the instances h₃ finished
  (39 and 13). This favours easier instances.
- The `large` suites use only the uniform distribution, with 5–6 instances per N
  and single-run timing.
- Absolute times depend on Python and the machine. The same configuration
  measured 1.87 s and 3.89 s in two sessions, for example. Expansion counts are
  exact.

## 15. References

- G. Namasivayam, M. Truszczynski. *Blocked N-Queens*, ASP Competition benchmark.
  <https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml>
- S. Russell, P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed.,
  Pearson, 2020 (Ch. 3: A*, admissibility, consistency; Ch. 6: forward checking).
- P. E. Hart, N. J. Nilsson, B. Raphael. A formal basis for the heuristic
  determination of minimum cost paths. *IEEE Trans. Systems Science and
  Cybernetics*, 4(2), 1968.
- I. P. Gent, C. Jefferson, P. Nightingale. Complexity of n-Queens Completion.
  *Journal of Artificial Intelligence Research*, 59, 2017.
- H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research
  Logistics Quarterly*, 2, 1955. P. Hall. On representatives of subsets.
  *J. London Math. Soc.*, 10, 1935.
- OEIS A000170: number of solutions of the N-Queens problem. <https://oeis.org/A000170>
