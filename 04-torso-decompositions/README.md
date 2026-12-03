# Torso Decompositions (ESA SpOC-3) with Local Search and Metaheuristics

Assignment 4 of the course *Artificial Intelligence*. This is the official
**ESA SpOC-3 challenge "Torso Decompositions"** (GECCO 2024), a bi-objective
permutation problem. It is solved with hill climbing, random-restart hill
climbing, simulated annealing and NSGA-II, all compared under the same budget
of objective-function evaluations.

All numbers below come from real runs of the code in this folder. They were
produced on Windows 11 with Python 3.14.5. Raw data are in
[`results/tables/`](results/tables/), fronts in
[`results/pareto_fronts/`](results/pareto_fronts/), and figures in
[`results/plots/`](results/plots/).

**Official sources:**

- Challenge page: <https://optimise.esa.int/challenge/spoc-3-torso-decompositions/About>
- Repository and instances: <https://github.com/esa/SpOC3>
- Official evaluation code (small graph):
  <https://api.optimize.esa.int/media/problems/spoc-3-torso-decompositions-small-graph-1711380312223.py>

---

## Contents

1. [Problem](#1-problem)
2. [The official evaluation, analysed](#2-the-official-evaluation-analysed)
3. [Independent evaluator and verification](#3-independent-evaluator-and-verification)
4. [Representation, constraints and the key observation](#4-representation-constraints-and-the-key-observation)
5. [Algorithms](#5-algorithms)
6. [Pareto dominance and hypervolume](#6-pareto-dominance-and-hypervolume)
7. [Instances](#7-instances)
8. [Installation and usage](#8-installation-and-usage)
9. [Testing](#9-testing)
10. [Experiments](#10-experiments)
11. [Analysis](#11-analysis)
12. [Limitations and conclusions](#12-limitations-and-conclusions)

---

## 1. Problem

The input is a connected undirected graph G = (V, E) with V = {0, …, n−1}.
A solution is the official decision vector

  x = (π₀, π₁, …, π_{n−1}, t)

where π is a permutation of V and t ∈ {0, …, n−1}.

**Construction (official README).** Orient every edge {u, v} as (u, v) if u
comes before v in π. Scan π from left to right. Whenever a vertex u has two
out-neighbours v and w that are not adjacent, add the edge {v, w}, oriented by
π. The last n − t vertices of π form the **torso**.

**Objectives (both minimised by the official fitness):**

| | Objective | Direction |
|---|---|---|
| f₁ | **torso width**: the maximum out-degree, fill edges included, of any vertex in the torso | minimise |
| f₂ | **t**: the torso size is n − t, so maximising the size means minimising t | minimise |

f(π, t) = (width, t). The task is to approximate the **Pareto front**. A
submission contains at most **20** decision vectors and is scored by its
hypervolume.

**Context.** Eliminating the vertices V \ X in any order turns the remaining
graph into the *torso* of X: two vertices of X become adjacent when a path
through V \ X connects them. The width is then the elimination width of the
order restricted to X on that torso, and its minimum over those orders is the
treewidth of the torso of X. This context is not needed for correctness: all
computations follow the official code.

## 2. The official evaluation, analysed

[`reference/official_evaluator_small_graph.py`](reference/official_evaluator_small_graph.py)
is stored unchanged (SHA-256 `5D64AC5D…6E6`). Its behaviour:

| Aspect | Official behaviour |
|---|---|
| Reading `.gr` | Each line is split on `" "` into two ints. n = (largest id) + 1. A symmetric boolean n×n adjacency matrix (torch) is built. |
| Chromosome | x[:-1] is the permutation and x[-1] is t; length n + 1. Bounds are 0..n−1 for every entry (`get_bounds`). |
| Elimination | For `step, v in enumerate(perm)`: `nz` = current neighbours of v, and **d = len(nz)**. If `step >= t`, then width = max(width, d). All pairs of `nz` are connected (a clique). v is removed. |
| Width cap | If **d > 500 at any step, including steps before t**, width = 501 and the evaluation stops. |
| Invalid permutation | Repeated entries give **[501, n]**. The length, the id range and the bounds of t are **not** checked: pygmo's bounds are expected to enforce them. |
| Objectives | `[width, t]` |
| Hypervolume | `combine_scores`: reference point (n, n), score = **−HV** (pygmo). Lower is better. |

The "current neighbours of v" are exactly the out-neighbours of v in the filled
graph described in the README, because every earlier vertex has already been
removed. The official README example (x = [0,1,2,4,5,3,6,8,9,7,6], so torso
size 4 and width 2) is reproduced by all three implementations below.

## 3. Independent evaluator and verification

Three implementations are compared:

| Implementation | Algorithm | Role |
|---|---|---|
| official (`reference/`) | torch, dense n×n matrix | reference only, never called by the solver |
| [`src/torso_evaluator.py`](src/torso_evaluator.py) | bitset elimination: `adj[u] = (adj[u] \| N(v)) − {u, v}` | used by every algorithm |
| [`src/validation.py`](src/validation.py) | symbolic elimination with parent propagation (Rose, Tarjan & Lueker): the out-set of u, without its earliest member p, is passed to p | independent validator for reported solutions |

**Result** ([`experiments/crosscheck_official.py`](experiments/crosscheck_official.py),
[`results/tables/official_crosscheck.csv`](results/tables/official_crosscheck.csv)):
**243 decision vectors, 0 mismatches** between the three implementations. The
vectors cover the README example, 20 random graphs, and the official `easy`
and `medium` graphs, with random and heuristic permutations, random t, the
repeated-entry rule and the > 500 abort. The official module is loaded
unchanged by [`reference/official_harness.py`](reference/official_harness.py).
pygmo and loguru are replaced by empty modules: they appear only in logging,
plotting and the leaderboard HV, never in `fitness`.

## 4. Representation, constraints and the key observation

**Representation.** The official chromosome (π, t), see
[`src/solution.py`](src/solution.py).

**Hard constraints.** Every reported solution must satisfy all of them:

- π is a permutation of 0..n−1;
- t ∈ 0..n−1;
- the length is n + 1;
- no vertex reaches degree > 500 during the elimination. The official code
  scores such a vector as 501; the challenge guarantees that the width can
  always be kept ≤ 500, and these vectors are never reported.

Feasibility of π is preserved by construction, because every operator only
moves vertices. t is clipped to its range. The archive only accepts
non-aborted profiles, and the independent validator re-checks every submitted
vector. There are no soft constraints.

**Key observation (exact).** The degree sequence d₀ … d_{n−1} of the
elimination **does not depend on t**. One elimination of π therefore gives the
official objective vector for every threshold at once:

  width(π, t) = max_{s ≥ t} d_s   (a suffix maximum), or 501 for every t if
  the process aborted.

This **profile** costs exactly one official evaluation. Its non-dominated
points, the smallest t for each width value, form a staircase
([`Profile.front`](src/torso_evaluator.py)). The search can therefore
concentrate on permutations, and t is obtained optimally for every width
level. One **evaluation** = one elimination run. This is the budget unit for
all algorithms.

**Neighbourhood operators** ([`src/neighborhood.py`](src/neighborhood.py)).
All of them keep π a permutation.

| Operator | Move | Used by |
|---|---|---|
| `swap` | exchange two random positions | HC, RRHC, SA, NSGA-II (mutation) |
| `insert` | remove a vertex and re-insert it elsewhere | all |
| `reverse` | reverse a segment of length ≤ 50 | all |
| `bottleneck` | **problem-specific**: take a vertex whose degree defines the width for some t (a step of the profile) and move it earlier. Width is a suffix maximum, so this vertex is the bottleneck for every threshold up to its position. | HC, RRHC, SA (NSGA-II mutates without a profile) |
| `local_insert` | move a vertex by at most 10 positions | parameter study only |
| `mutate_t` | Gaussian step (σ = 0.05·n) or uniform reset of t, clipped | NSGA-II |

The default mixture uses swap, insert, reverse and bottleneck with equal
weights.

**Initial solutions** ([`src/initialization.py`](src/initialization.py)).
A *random* permutation always aborts (degree > 500) on `medium` and `hard`;
this was measured, and a test checks it. All algorithms therefore start from
**randomised minimum-degree elimination orders**: the vertex of smallest
current degree is eliminated first, with random tie-breaking. A min-fill order
is implemented as well. It is slightly narrower (easy 19 vs 21, medium 275 vs
290), but about 100 times slower to build on `medium` (19.6 s), so it is not
used in the experiments.

## 5. Algorithms

All algorithms use the same evaluator, the same initial heuristic, the same
budget and the same **external archive**. The archive stores the
non-dominated (width, t) points of every evaluated permutation, together with
one permutation for each point
([`src/objective.py`](src/objective.py),
[`src/multiobjective.py`](src/multiobjective.py)).

**Guiding scalar for single-solution methods.** These methods compare
permutations by the **hypervolume of the permutation's own front**
(reference (n, n), normalised by n²). Hypervolume is Pareto-compliant: a
profile that dominates another never scores lower. It is not a weighted sum.
Both objectives remain separate in the archive and in every report.

| Algorithm | Principle | Main parameters | Stop | Constraints |
|---|---|---|---|---|
| **MD-sampling** (baseline) | evaluate fresh randomised min-degree orders, with no local moves | – | budget | by construction |
| **HC** ([`local_search.py`](src/local_search.py)) | stochastic first-improvement over sampled neighbours. A move is accepted if not worse; sideways moves cross plateaus. | patience 300 | patience (no strict improvement in 300 evaluations) or budget | operators keep feasibility |
| **RRHC** | HC restarted from a new min-degree order after every stop | patience 150 | budget | same |
| **SA** ([`simulated_annealing.py`](src/simulated_annealing.py)) | accept Δ ≥ 0, otherwise accept with probability exp(Δ/T). T₀ is calibrated from 30 sampled moves, so that a median worsening move has acceptance p₀ = 0.5. Geometric cooling reaches T₀·10⁻³ exactly at the end of the budget. | p₀ = 0.5, final ratio 10⁻³ | budget | same |
| **NSGA-II** ([`genetic_algorithm.py`](src/genetic_algorithm.py)) | works on the official vector (π, t) and its objectives (width, t), without the profile shortcut. Binary tournament on (rank, crowding distance); OX1 order crossover on π (p = 0.9) and t taken from a parent; one permutation move and `mutate_t` (p = 0.5); (μ+λ) survival with non-dominated sorting and crowding. | population 30 | budget | OX1 and moves keep permutations; t is clipped |

A separate weighted-sum GA was not implemented: NSGA-II is the
genetic algorithm, with non-dominated sorting as required. Tabu search was not
implemented either: with n ≈ 1,400–2,400 the neighbourhood has millions of
members and must be sampled, which makes a tabu list of moves ineffective.

## 6. Pareto dominance and hypervolume

- a dominates b ⇔ a₁ ≤ b₁, a₂ ≤ b₂ and a ≠ b (both objectives minimised).
- **HV** is computed exactly in 2-D:
  HV = Σᵢ (w_{i+1} − wᵢ)(n − tᵢ) over the front sorted by width, with
  reference point (n, n). Higher is better.
- **Official score** = −HV of the submitted set (lower is better). Because at
  most 20 vectors may be submitted, the **best subset of ≤ 20 points** is
  chosen by an exact dynamic program (O(k·m²)), which a test checks against
  brute force.

**Structure of the HV in this problem.** The point (w₀, 0), the width of the
whole permutation, alone covers (n − w₀)·n. Each unit of w₀ is therefore
worth about n ≈ 1,400–2,400 HV units, while lowering the t of a single width
level is worth only 1 unit per vertex. The extreme points are trivial:
(0, n−1) is always attainable, and (w₀, 0) always exists. Neither is a
"result". The interesting part is the staircase between them.

A non-dominated set found here is **not** a proven Pareto-optimal front:
metaheuristics give no optimality guarantee.

## 7. Instances

The three **official** graphs are copied unchanged from
<https://github.com/esa/SpOC3>, under GPL-3.0; see
[`data/instances/README.md`](data/instances/README.md). The loader checks
them: two integers per line, no self-loops, no repeated edges, consecutive
ids, connected. All three pass.

| Instance | Official id | n | m | Degree min / max | Min-degree order: width at t = 0 |
|---|---|---|---|---|---|
| easy | small-graph | 1,357 | 2,280 | 1 / 7 | 21 |
| medium | medium-graph | 1,399 | 13,799 | 3 / 92 | 290 |
| hard | large-graph | 2,426 | 253,895 | 2 / **538** | 499 (cap 500) |

No synthetic instance is used in the experiments. Small random graphs appear
only in the tests and in the cross-check.

## 8. Installation and usage

```bash
python -m pip install -r requirements.txt     # from the repository root (matplotlib, pytest)
cd 04-torso-decompositions
python -m pytest -q                            # 84 tests

# optional, only for the comparison with the official torch code:
python -m pip install torch numpy
python experiments/crosscheck_official.py      # 243 vectors (several minutes: the official torch code is slow)

python experiments/run_experiments.py          # 101 runs, 12 worker processes (about 25 minutes)
python experiments/summarize.py                # tables, plots, official-format submissions
```

`results/pareto_fronts/submission_<instance>.json` follows the official
submission format (`decisionVector` with ≤ 20 vectors, `problem`, `challenge`).

## 9. Testing

`python -m pytest -q` gives **84 passed**. With torch installed, the official
cross-check test runs too; otherwise it is skipped.

| Area | What is verified |
|---|---|
| graph | official sizes; self-loops, repeated edges, malformed lines, non-consecutive ids, disconnected graphs and the wrong extension are all rejected |
| chromosome | round trip; repeated or out-of-range ids, t outside 0..n−1 and wrong length are rejected |
| elimination | README example (width 2, size 4); hand-computed path and star; profile = suffix maxima; the 500 cap applies to every t; the repeated-entry rule; evaluator = validator on 30 random graphs and on official `easy`; **evaluator = unmodified official code** (48 vectors, plus repeated-entry cases) |
| Pareto tools | dominance; non-dominated filter; hand-computed HV; **best-20 subset = brute-force optimum**; archive |
| operators | swap, insert, reverse, bottleneck and OX1 always give permutations; bottleneck moves a profile step earlier; t stays in range |
| initial solutions | all are permutations; min-degree is valid on `medium`, random aborts there |
| algorithms | budget enforced; every returned front is non-dominated and passes the validator; **same seed gives the same result** (all 5 algorithms); HC stops at patience; NSGA-II sorting and crowding |

## 10. Experiments

**Setup** ([`experiments/run_experiments.py`](experiments/run_experiments.py)):

- equal evaluation budgets per instance: easy 3,000, medium 1,000, hard 200;
- seeds 0–4 (hard: 0–2, because one evaluation costs about 0.2 s there);
- 101 runs in 12 parallel processes, so the seconds include contention;
- every run's best-20 set was re-validated: **101 / 101 valid**.

The summary is in [`results/tables/summary.md`](results/tables/summary.md).
The tables report the mean ± standard deviation over the seeds.

### 10.1 Main results

**easy** (n = 1,357, 3,000 evaluations):

| Algorithm | Archive HV | HV gain | Width at t = 0 | Evaluations used | Seconds |
|---|---|---|---|---|---|
| MD-sampling | **1,815,856 ± 0** | 3,474 ± 1,194 | **19.0 ± 0.0** | 3,000 | 176.5 |
| HC | 1,812,401 ± 1,187 | 19 ± 12 | 21.6 ± 0.9 | **331 ± 67** (patience) | 6.2 |
| RRHC | 1,814,378 ± 577 | 1,996 ± 1,506 | 20.2 ± 0.4 | 3,000 | 55.9 |
| SA | 1,813,669 ± 1,139 | 1,287 ± 213 | 21.6 ± 0.9 | 3,000 | 96.2 |
| NSGA-II | 1,815,133 ± 167 | 614 ± 167 | 20.0 ± 0.0 | 3,000 (99 generations) | 83.6 |

**medium** (n = 1,399, 1,000 evaluations):

| Algorithm | Archive HV | HV gain | Width at t = 0 | Valid evaluations | Seconds |
|---|---|---|---|---|---|
| MD-sampling | **1,620,806 ± 1,862** | 20,863 ± 11,467 | **265.8 ± 1.6** | 1,000 | 585.9 |
| HC | 1,599,997 ± 10,153 | 54 ± 54 | 284.4 ± 9.1 | 642 of 643 | 115.6 |
| RRHC | 1,610,521 ± 5,652 | 10,579 ± 8,039 | 275.0 ± 5.0 | 1,000 | 175.4 |
| SA | 1,607,698 ± 10,867 | 7,755 ± 3,959 | 284.4 ± 9.1 | 991 | 307.8 |
| NSGA-II | 1,619,400 ± 2,081 | 4,016 ± 2,989 | 270.6 ± 3.8 | 996 | 195.6 |

**hard** (n = 2,426, 200 evaluations):

| Algorithm | Archive HV | HV gain | Width at t = 0 | Valid evaluations | Seconds |
|---|---|---|---|---|---|
| MD-sampling | 4,799,652 ± 0 | 0 ± 0 | 499 | 200 | 501.5 |
| HC | **4,848,846 ± 9,530** | **49,194 ± 9,530** | 499 | 184 | 101.9 |
| RRHC | **4,848,846 ± 9,530** | **49,194 ± 9,530** | 499 | 184 | 102.0 |
| SA | 4,814,603 ± 12,894 | 14,951 ± 12,894 | 499 | 133 | 79.5 |
| NSGA-II | 4,802,455 ± 483 | 2,803 ± 483 | 499 | 193 | 157.2 |

On `hard`, RRHC made no restart within 200 evaluations (patience 150), so with
the same seeds it produced the same runs as HC.

| Pareto fronts, hard (best seed per algorithm) | Convergence, medium |
|---|---|
| ![](results/plots/front_hard.png) | ![](results/plots/convergence_medium.png) |

Further plots: `front_easy.png`, `front_medium.png`, `convergence_easy.png`,
`convergence_hard.png`, and `final_hv_<instance>.png` (every run). The HC curve
ends early because HC stops at its patience limit.

### 10.2 Best set per instance (official submission format, ≤ 20 vectors)

| Instance | Run | HV | Official score |
|---|---|---|---|
| easy | MD-sampling, seed 0 | 1,815,856 | −1,815,856 |
| medium | SA, seed 2 | 1,623,018 | −1,623,018 |
| hard | HC, seed 2 | 4,845,087 | −4,845,087 |

The (width, t) points are listed in the summary. For example, the `hard` set
reaches width 37 with a torso of 38 vertices, width 415 with a torso of 417,
and width 480 with a torso of 1,936. The three files were re-validated
independently: 0 errors, and the HV matches.

### 10.3 Parameter study (easy, 3,000 evaluations, 3 seeds)

| Configuration | HV gain | Width at t = 0 |
|---|---|---|
| SA p₀ = 0.1 / 0.5 / 0.9 | 789 / 1,328 / 1,398 | 22.0 |
| SA without the bottleneck move | **575 ± 243** | 22.0 |
| SA with only the bottleneck move | **1,450 ± 259** | 22.0 |
| SA with local moves (local insert, reverse, bottleneck) | 1,373 ± 245 | 22.0 |
| RRHC patience 50 / 150 / 600 | **3,228** / 2,375 / 1,084 | 19.7 / 20.3 / 21.3 |
| NSGA-II population 16 / 30 / 60 | 615 / 733 / **964** | 20.3 / 20.0 / 20.0 |

![](results/plots/parameter_study.png)

## 11. Analysis

**1. The HV is dominated by the width of the whole permutation.** The point
(w₀, 0) is worth (n − w₀)·n. On `easy` and `medium`, the best methods are
therefore the ones that **lower w₀**: MD-sampling, NSGA-II and RRHC. On `easy`, the
final w₀ of HC and SA is, **for every seed, exactly the w₀ of the initial
order** (21, 22, 23, 21, 21). None of the local moves lowered it. The
width of an elimination order is a maximum over n steps, so changing one
position rarely lowers it and often raises it: the landscape for w₀ is a
plateau with narrow descents. Sampling new min-degree orders, which differ
from each other in many positions, finds w₀ = 19 on `easy` and about 266 on
`medium`.

**2. Local search improves the staircase.** HC and SA raise the HV mostly by
lowering t for small widths. On `hard`, w₀ = 499 is fixed by the cap, so only
the staircase can improve. There HC/RRHC gain 49,000 ± 9,500 HV, against 0
for MD-sampling: none of the 199 further sampled orders improved on the first
one. The
problem-specific **bottleneck move is the most useful operator**: SA with
only this move gains 1,450, against 575 without it (3 seeds).

**3. Restarts beat long climbs on easy and medium.** HC stops after about 330
evaluations on `easy` (patience). Smaller patience means more restarts and a
higher HV: RRHC with patience 50 gains 3,228, with patience 600 gains 1,084.
This is the same phenomenon as point 1.

**4. NSGA-II is consistent.** It has the second-best mean on `easy` and
`medium`, with a small spread across seeds (±167 and ±2,081, close to
MD-sampling and far below HC and SA). It does not use the profile.
Its crossover mixes min-degree orders, which explores w₀ like sampling does.
A larger population helped (60 > 30 > 16).

**5. Cost per evaluation is not equal.** MD-sampling builds a new min-degree
order for every evaluation, so it took about 2–3 times longer than SA, NSGA-II
and RRHC for the same number of evaluations (easy: 176 s against 56–96 s;
medium: 586 s against 175–308 s). Under
an equal *time* budget, the ranking on `easy` and `medium` could change. The
evaluation budget was chosen because it is machine-independent.

**Summary.** No single method wins on every instance. When the width of the
whole order can still be reduced (`easy`, `medium`), diversification wins:
sampling, restarts, crossover. When it cannot (`hard`), local refinement with
the bottleneck move wins. A natural hybrid, not implemented here, would sample
orders for w₀ and then refine the tail of the best one.

## 12. Limitations and conclusions

**Limitations:**

- The budgets are small, especially on `hard` (200 evaluations of 0.2 s
  each), and there are only 3–5 seeds. The trends are consistent, but the
  exact differences are indicative.
- The archive keeps every non-dominated point found by an algorithm, not only
  its final population. This is the same for all algorithms.
- Times include contention from 12 parallel processes and pure-Python cost.
- The fronts are approximations without an optimality proof. No comparison
  with the official leaderboard was made.
- The min-fill initialisation and an incremental re-evaluation of partial
  orders would likely help, but were not used.

**Conclusions:**

1. The official evaluation was analysed and re-implemented twice,
   independently. Both versions agree with the unmodified official code on
   243 vectors (0 mismatches), including the README example, the 500 cap and
   the repeated-entry rule.
2. One evaluation yields the objectives for **all** thresholds (the profile).
   This exact property lets the single-solution methods search over
   permutations only.
3. Four metaheuristics and a baseline were compared on the three official
   graphs under equal evaluation budgets. All 101 result sets passed the
   independent validator.
4. Best submitted sets (≤ 20 vectors): easy −1,815,856, medium −1,623,018,
   hard −4,845,087 (official convention, lower is better).

**References:** ESA ACT, SpOC-3 Torso Decompositions (links above);
K. Deb et al., A fast and elitist multiobjective genetic algorithm: NSGA-II,
*IEEE TEC* 6(2), 2002; S. Kirkpatrick et al., Optimization by simulated
annealing, *Science* 220, 1983; D. J. Rose, R. E. Tarjan, G. S. Lueker,
Algorithmic aspects of vertex elimination on graphs, *SIAM J. Comput.* 5(2),
1976; H. L. Bodlaender, A tourist guide through treewidth, *Acta Cybernetica*
11, 1993; E. Zitzler, L. Thiele, Multiobjective evolutionary algorithms: a
comparative case study and the strength Pareto approach (hypervolume),
*IEEE TEC* 3(4), 1999.
