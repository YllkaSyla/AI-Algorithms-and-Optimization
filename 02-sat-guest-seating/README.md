# Guest Seating Arrangement as a SAT Problem

Assignment 2 of the course *Artificial Intelligence*. A seating arrangement for
100 guests at 10 tables is modelled as a Boolean satisfiability (SAT) problem,
translated to CNF, and solved with a SAT solver. If the instance is SAT, the
model is decoded into a seating and checked by an independent validator. If it
is UNSAT, the program reports that no valid seating exists.

All numbers below come from real runs of the code in this folder. They were
produced on Windows 11 with Python 3.14.5 and PySAT 1.9.dev25, using the
solver Glucose 4. Raw data are in [`results/tables/`](results/tables/).

> **Data notice.** No real guest lists were provided. Every instance is
> **synthetic**: it was generated with a fixed seed for demonstration and
> testing, and it does not describe real people (see
> [`data/instances/README.md`](data/instances/README.md)).

---

## Contents

1. [Problem](#1-problem)
2. [Mathematical model](#2-mathematical-model)
3. [CNF formulas](#3-cnf-formulas)
4. [Cardinality encoding: Totalizer](#4-cardinality-encoding-totalizer)
5. [Two additions: implied constraint and symmetry breaking](#5-two-additions-implied-constraint-and-symmetry-breaking)
6. [Architecture](#6-architecture)
7. [Input format and validation](#7-input-format-and-validation)
8. [Installation and usage](#8-installation-and-usage)
9. [Testing](#9-testing)
10. [Experiments](#10-experiments)
11. [Example solution](#11-example-solution)
12. [Conclusions](#12-conclusions)
13. [Limitations](#13-limitations)
14. [References](#14-references)

---

## 1. Problem

There are 100 guests and 10 tables with exactly 10 seats each. A seating is
valid if and only if:

1. every guest sits at exactly one table;
2. every table has exactly 10 guests;
3. given pairs of guests do **not** sit at the same table (*incompatible*);
4. given pairs or groups of guests **do** sit at the same table (*together*);
5. at every table, |M_t − F_t| ≤ 3, where M_t and F_t are the numbers of men
   and women at table t.

**Interpretation of condition 5 (stated as an assumption).** M_t + F_t = 10
implies M_t ∈ [⌈(10−3)/2⌉, ⌊(10+3)/2⌋] = **[4, 6]**, and the same range holds
for women. Since M_t − F_t = 2M_t − 10 is always even, "≤ 3" and "< 3" define
exactly the same seatings. An alternative reading, a gender balance for the
whole event instead of per table, is not used. The bound is a parameter
(`max_gender_difference`), so other values can be used without changing the
code.

The task is a **decision problem**: does a valid seating exist? No preference
or objective is optimised.

## 2. Mathematical model

**Boolean variables.** For every guest i ∈ {1..G} and table t ∈ {1..T}:

  **x(i,t) = true ⇔ guest i sits at table t**

That gives G·T = 1,000 primary variables, numbered x(i,t) = i·T + t + 1
(0-based i and t). The cardinality encodings introduce auxiliary variables,
which are allocated after this block, so the two ranges never overlap.

| # | Condition | Logical form |
|---|---|---|
| C1 | at least one table | ⋁ₜ x(i,t) |
| C2 | at most one table | Σₜ x(i,t) ≤ 1 |
| C3 | table size | Σᵢ x(i,t) = 10 |
| C4 | incompatible pair (a,b) | ∀t: ¬(x(a,t) ∧ x(b,t)) |
| C5 | together group S | ∀t, ∀m ∈ S: x(m,t) ↔ x(r,t), where r = first member of S |
| C6 | gender balance | ∀t: 4 ≤ Σ_{i ∈ Men} x(i,t) ≤ 6 |

**Groups are closed transitively.** If (A,B) and (B,C) must sit together,
union-find merges them into one group {A,B,C}. Every member is then tied to
the same representative, so the whole group always sits at one table, not
just some of its pairs.

## 3. CNF formulas

| Condition | Clauses | Count for the sample instance |
|---|---|---|
| C1 | (x(i,1) ∨ … ∨ x(i,10)) for every guest | 100 |
| C2 | (¬x(i,t) ∨ ¬x(i,t')) for t < t' (pairwise at-most-one, no auxiliary variables) | 4,500 |
| C3 | Totalizer for Σᵢ x(i,t) = 10, for every table | 33,330 |
| C4 | (¬x(a,t) ∨ ¬x(b,t)) for every table | 10 per pair, 600 in total |
| C5 | (¬x(r,t) ∨ x(m,t)) ∧ (¬x(m,t) ∨ x(r,t)) | 20 per extra member, 320 in total |
| C6 | Totalizer for 4 ≤ M_t ≤ 6, for every table | 12,160 |
| implied | global count of men (Section 5) | 4,227 |

The sample instance has 7,690 variables (1,000 primary and 6,690 auxiliary)
and 55,237 clauses.

The pairwise encoding is used for C2 because it adds no variables and, with
10 tables, costs only 45 binary clauses per guest. The cardinality constraints
C3 and C6 cannot be written naively: forbidding every set of 11 guests at a
table would need C(100,11) ≈ 10¹⁴ clauses.

## 4. Cardinality encoding: Totalizer

Implementation: `totalizer` and `totalizer_range` in
[`src/cnf_encoding.py`](src/cnf_encoding.py), following Bailleux & Boufkhad
(2003). The inputs are split recursively into a binary tree. Every node owns
unary output variables r₁ … r_m, with r_j ⇔ (at least j of its inputs are
true). A node with children a (p outputs) and b (q outputs) gets the clauses:

- upward (count ≥ i+j ⇒ r): ¬a_i ∨ ¬b_j ∨ r_{i+j}
- downward (r ⇒ count ≥ …): a_{i+1} ∨ b_{j+1} ∨ ¬r_{i+j+1}

with a₀ = b₀ = true and a_{p+1} = b_{q+1} = false. The bound lo ≤ Σ ≤ hi then
needs only two unit clauses on the root: r_lo and ¬r_{hi+1}.

**Why the Totalizer:**

- Both directions are encoded, so **one** structure enforces a lower and an
  upper bound together. That suits "= 10" (C3) and "4…6" (C6) directly,
  whereas a sequential counter needs a separate at-least construction.
- Outputs above hi+1 are merged into a single "≥ hi+1" output. This keeps the
  size at O(n·k) clauses instead of O(n²): one table with n = 100 and k = 11
  needs 3,333 clauses.
- Its outputs form an exact unary count, which the implied constraint of
  Section 5 reuses.

**Correctness.** For every n ≤ 7, every pair of bounds, and **every**
assignment of the inputs, the encoding is satisfiable exactly when lo ≤ count
≤ hi (16,890 cases, `test_totalizer_range_exhaustive`).

PySAT's sequential counter and sorting network are included only for
comparison (Section 10.4).

## 5. Two additions: implied constraint and symmetry breaking

Neither addition changes which seatings are valid. Both only help the solver.

### 5.1 Implied global gender count (default: on)

**Problem found during testing.** An instance with 61 men (at most 6 per
table, so at most 60 in total) is UNSAT for a simple counting reason, yet
Glucose gave **TIMEOUT** on it. Resolution-based solvers cannot add up ten
separate per-table bounds, in the same way they struggle with pigeonhole
formulas (Haken, 1985).

**Remedy.** Add the fact Σₜ M_t = (total number of men). It holds in every
solution, because every man sits at exactly one table. It is encoded with a
totalizer over the unary outputs of the ten per-table gender totalizers, plus
monotonicity clauses r_{j+1} → r_j. The result (Section 10.5): **TIMEOUT
becomes UNSAT in about 35 ms**, and on satisfiable instances the extra cost is
about 4,000 clauses with no measurable slowdown. This addition is available
with the Totalizer encoding only.

### 5.2 Symmetry breaking (option `--symmetry-breaking`)

Tables are interchangeable, so every solution has 10! ≈ 3.6·10⁶ symmetric
copies. Guests are ordered by decreasing number of incompatibilities. The
k-th guest in this order may only sit at a table with index ≤ k.

**Soundness.** Take any solution and renumber its tables in the order in which
they first appear along the guest order. The result is again a solution, and
in it the k-th guest sits at a table ≤ k, because at most k+1 distinct tables
can appear among the first k+1 guests. So SAT stays SAT and UNSAT stays UNSAT.
`test_random_tiny_instances_agree_with_brute_force` also checks this
exhaustively on 40 random instances.

## 6. Architecture

```
02-sat-guest-seating/
├── solve.py                # CLI: solve one JSON instance
├── src/
│   ├── instance.py         # data model, JSON format, input validation
│   ├── variables.py        # x(i,t) numbering, auxiliary variable pool, model decoding
│   ├── constraints.py      # logical constraints (WHAT must hold), group merging,
│   │                       #   symmetry order, explanations of obvious UNSAT causes
│   ├── cnf_encoding.py     # constraints -> CNF clauses (HOW); own Totalizer
│   ├── solver.py           # PySAT call, SAT/UNSAT/TIMEOUT, decoding + validation
│   ├── validation.py       # independent check of a seating (no SAT code)
│   ├── reporting.py        # text and JSON output
│   └── generators.py       # seeded synthetic instances (SAT and UNSAT by construction)
├── experiments/
│   ├── run_experiments.py  # 5 suites -> results/tables/runs_*.csv
│   └── summarize.py        # -> results/tables/summary.md
├── tests/                  # pytest, 91 tests
├── data/instances/         # sample_instance.json + format description
└── results/{tables,solutions}/
```

The flow is: `load_instance` (which validates the input) → `build_constraints`
→ `encode` → `run_solver` → `decode` → `validate` → `reporting`.

**SAT is not the same as a valid seating.** The solver answers about the
formula. The seating it produces is then checked by `validation.py` against the
original problem statement: guest ids, table numbers, the raw together-groups
and the rule |M − F| ≤ d. The validator uses no variables, no clauses, and not
even the derived 4…6 bounds. A test simulates a buggy encoder to confirm that
the pipeline catches an invalid "SAT" result.

**Technologies:** Python 3.10+, [PySAT](https://pysathq.github.io/)
(`python-sat`) with Glucose 4 as the default solver, and pytest.

**Statuses:** `SAT`, `UNSAT`, and `TIMEOUT`. TIMEOUT means the time limit was
reached first; it is **never** reported as UNSAT. Time limits use PySAT's
`interrupt`. CaDiCaL 1.9.5 ignored the interrupt in a test on a hard formula,
so time limits are accepted only for solvers that honour it. Glucose stops a
few seconds after the limit, and the time reported is the real elapsed time.

## 7. Input format and validation

See [`data/instances/README.md`](data/instances/README.md). In short:

```json
{"tables": 10, "capacity": 10, "max_gender_difference": 3,
 "guests": [{"id": "G001", "name": "Guest 1", "gender": "M"}, ...],
 "incompatible": [["G001", "G017"], ...],
 "together": [["G003", "G004", "G010"], ...]}
```

The number of guests, tables, pairs and groups can be changed freely, without
touching the solver code.

**Invalid input** is rejected before any formula is built, with a message for
every problem found. This covers missing fields, non-positive sizes, duplicate
ids, genders other than M/F, unknown guests, malformed pairs or groups, and a
number of guests different from tables × capacity.

A well-formed but contradictory instance is **UNSAT**, not invalid. For UNSAT
answers the program also lists obvious causes, if any (for example, "61 men
cannot be spread over 10 tables with 4..6 men each"). These explanations never
replace the solver's verdict.

## 8. Installation and usage

```bash
python -m pip install -r requirements.txt          # from the repository root
cd 02-sat-guest-seating

python -m pytest -q                                  # 91 tests

python solve.py data/instances/sample_instance.json
python solve.py data/instances/sample_instance.json --out results/solutions/sample_solution.json
python solve.py <instance.json> --time-limit 30 --symmetry-breaking
python solve.py <instance.json> --encoding seqcounter --no-implied

python experiments/run_experiments.py               # about 8.5 minutes on the reference machine
python experiments/summarize.py
```

Exit codes: 0 = SAT and valid; 1 = UNSAT, TIMEOUT, or an invalid seating;
2 = invalid input. Installing from scratch in a new virtual environment was
checked: `pip install -r requirements.txt`, then all tests pass.

## 9. Testing

**91 tests**, all passing: `tests/test_sat.py` and `tests/test_encoding.py`.

| Required case | Tests |
|---|---|
| small SAT instance | `test_small_solvable_instance` |
| UNSAT instance | `test_small_unsolvable_instance`; constructed UNSAT families with 100 guests; pigeonhole |
| exactly one table per guest | `test_every_guest_at_exactly_one_table`; model decoding raises on 0 or 2 tables |
| exactly 10 per table | `test_every_table_has_exactly_ten_guests` |
| incompatible pairs | `test_incompatible_pairs_are_separated` |
| together groups | `test_together_groups_share_a_table`; transitive merging; a contradiction inside a merged group |
| gender balance | `test_gender_balance_four_to_six_men`; bound formula; empty interval → UNSAT |
| invalid input | 13 malformed inputs, each checked for its explanatory message; broken JSON |
| model checked by the validator | every kind of violation is detected; a simulated encoder bug is caught |
| full 100 × 10 instance | `test_full_instance_is_sat_and_valid` |

The strongest test, `test_random_tiny_instances_agree_with_brute_force`,
compares the SAT/UNSAT answer with an exhaustive search over every assignment.
It runs on 40 random small instances (11 SAT, 29 UNSAT) and covers all five
configurations: Totalizer, without the implied constraint, with symmetry
breaking, sequential counter, and sorting network. A separate test confirms
that a TIMEOUT is never reported as UNSAT.

## 10. Experiments

Scripts: [`experiments/run_experiments.py`](experiments/run_experiments.py)
and [`experiments/summarize.py`](experiments/summarize.py). The full output is
[`results/tables/summary.md`](results/tables/summary.md).

The time limit is 20 s. Times are the median of 3 runs for finished runs;
TIMEOUT runs are executed once. Instances are SAT by construction (*planted*:
a hidden valid seating is drawn first) or UNSAT by construction.

### 10.1 Correctness of all runs

- 168 runs: 124 SAT, 31 UNSAT, 13 TIMEOUT.
- **124 / 124** seatings passed the independent validator.
- **155 / 155** finished runs agree with the status known by construction.

### 10.2 Main suite: 100 guests, 10 tables (Totalizer, implied constraint on)

The table shows medians over 3 seeds. Every one of these 45 instances is SAT.

| Incompatible pairs | Groups requested (actual) | Variables | Clauses | Build [ms] | Solve [ms] |
|---|---|---|---|---|---|
| 0 | 0 | 7,444 | 52,634 | 60.4 | 63.1 |
| 0 | 20 (17–19) | 7,567 | 54,330 | 78.9 | 78.6 |
| 100 | 10 (9–10) | 7,567 | 54,850 | 38.3 | 37.5 |
| 200 | 10 (9–10) | 7,485 | 55,367 | 37.9 | 42.7 |
| 400 | 10 (10) | 7,608 | 58,210 | 38.6 | 41.2 |
| 800 | 0 | 7,608 | 61,750 | 40.4 | 42.5 |
| 800 | 20 (16–19) | 7,567 | 62,090 | 39.6 | 50.4 |

All 15 configurations are in the summary.

| UNSAT family (3 seeds each) | Status | Variables | Clauses | Solve [ms] |
|---|---|---|---|---|
| `too_many_men` (61 men) | 3 UNSAT | 7,611 | 51,932 | 36.7 |
| `too_few_men` (39 men) | 3 UNSAT | 7,116 | 50,474 | 38.5 |
| `oversized_group` (11 members) | 3 UNSAT | 7,567 | 53,970 | 40.2 |
| `conflicting_group` (incompatible pair inside a group) | 3 UNSAT | 7,608 | 54,220 | 43.0 |

Each incompatible pair adds exactly 10 clauses. The formula is dominated by the
table-size totalizers (60%). Every run of the main suite, SAT and UNSAT alike,
was decided in under 0.1 s (the maximum was 82 ms).

### 10.3 Scaling (10 seats per table)

| Tables | Guests | Status | Variables | Clauses | Build [ms] | Solve [ms] |
|---|---|---|---|---|---|---|
| 10 | 100 | 3 SAT | 7,567 | 54,850 | 41 | 41 |
| 20 | 200 | 3 SAT | 29,891 | 242,794 | 221 | 185 |
| 30 | 300 | 3 SAT | 66,793 | 593,113 | 1,036 | 998 |
| 40 | 400 | 3 SAT | 118,096 | 1,134,466 | 958 | 1,043 |

The size grows roughly quadratically in the number of guests, because there
are G·T primary variables and T totalizers over G inputs each. The pure-Python
formula construction takes about as long as solving.

### 10.4 Comparing cardinality encodings (implied constraint off for all three)

| Guests | Encoding | Status | Variables | Clauses | Build [ms] | Solve [ms] |
|---|---|---|---|---|---|---|
| 100 | **totalizer** | 9 SAT | 7,340 | 51,140 | 58 | 87 |
| 100 | seqcounter | 9 SAT | 23,780 | 51,580 | 38 | 83 |
| 100 | sortnetwrk | 9 SAT | 81,600 | 127,880 | 99 | 1,489 |
| 300 | **totalizer** | 3 SAT | 65,460 | 558,540 | 363 | 430 |
| 300 | seqcounter | **3 TIMEOUT** | 225,840 | 577,020 | 261 | – |
| 300 | sortnetwrk | **3 TIMEOUT** | 1,637,040 | 2,585,340 | 2,271 | – |

- With 100 guests, the Totalizer and the sequential counter are equally fast.
  The Totalizer needs about 3× fewer variables.
- With 300 guests, only the Totalizer solved the instances within 20 s.
- The sorting network is the largest encoding and the slowest.

These results confirm the choice of the Totalizer. The 300-guest result rests
on 3 instances and one solver, so it is an observation, not a general law.

### 10.5 Implied global gender-count constraint

| Instances | Implied | Status | Variables | Clauses | Solve [ms] |
|---|---|---|---|---|---|
| planted (9) | off | 9 SAT | 7,340 | 51,140 | 44.3 |
| planted (9) | on | 9 SAT | 7,690 | 55,367 | 38.9 |
| too_many_men (3) | off | **3 TIMEOUT** | 7,610 | 51,880 | – |
| too_many_men (3) | on | **3 UNSAT** | 7,611 | 51,932 | 34.8 |
| too_few_men (3) | off | **3 TIMEOUT** | 6,780 | 46,400 | – |
| too_few_men (3) | on | **3 UNSAT** | 7,116 | 50,474 | 30.1 |

### 10.6 Symmetry breaking and the pigeonhole principle

In the pigeonhole instances, tables + 1 guests are pairwise incompatible, so
the instance is UNSAT by the pigeonhole principle. Each table has 10 seats.

| Tables | Guests | Without symmetry breaking | With symmetry breaking |
|---|---|---|---|
| 6 | 60 | UNSAT (0.02 s) | UNSAT (0.01 s) |
| 7 | 70 | UNSAT (0.05 s) | UNSAT (0.01 s) |
| 8 | 80 | UNSAT (0.54 s) | UNSAT (0.02 s) |
| 9 | 90 | UNSAT (14.95 s) | UNSAT (0.09 s) |
| 10 | 100 | **TIMEOUT (20.1 s)** | **UNSAT (0.04 s)** |

Without symmetry breaking, the time grows by roughly an order of magnitude per
extra table, as expected from the exponential lower bound for resolution
proofs of the pigeonhole principle. With symmetry breaking, every case is
decided in under 0.1 s. On the 9 planted SAT instances, symmetry breaking adds
45 clauses and does not change the solve time noticeably (75 ms without, 70 ms
with).

## 11. Example solution

`python solve.py data/instances/sample_instance.json` gives:

```
Formula         : 7690 variables, 55237 clauses (encoding=totalizer, implied constraint=on, symmetry breaking=off)
Result          : SAT
Validation      : OK - every condition holds

Table  1 [6M/4F]: G035(F), G039(F), G041(F), G046(F), G086(M), G090(M), G092(M), G093(M), G097(M), G099(M)
Table  2 [6M/4F]: G075(M), G078(M), G079(M), G080(M), G081(M), G085(M), G095(F), G096(F), G098(F), G100(F)
Table  9 [5M/5F]: G005(F), G011(M), G012(F), G013(M), G014(M), G017(M), G018(M), G019(F), G058(F), G059(F)
...
```

(Guest names are omitted here.) The full seating is in
[`results/solutions/sample_solution.json`](results/solutions/sample_solution.json).

## 12. Conclusions

1. The problem is modelled as a pure SAT formula: 1,000 primary variables, with
   CNF for every condition and a Totalizer for the cardinality constraints. The
   sample instance (100 guests) has 7,690 variables and 55,237 clauses and is
   solved in about 0.1 s.
2. Every SAT answer was confirmed by an independent validator (124/124). Every
   finished answer matched the known status (155/155). TIMEOUT was always kept
   separate from UNSAT.
3. The Totalizer is the right choice here. It is the smallest in variables, it
   handles both bounds with one structure, and it was the only encoding that
   solved the 300-guest instances within the limit.
4. UNSAT instances are the hard part. Counting contradictions (too many men)
   and pigeonhole contradictions are exponentially hard for resolution.
   **Modelling decides the outcome:** an implied constraint and sound symmetry
   breaking turn TIMEOUT into UNSAT in milliseconds, without changing the set
   of valid seatings.

## 13. Limitations

- All instances are synthetic. Real guest lists may have a different
  structure, for example large groups or dense conflicts.
- Symmetry breaking is a simple, sound partial scheme. It is off by default,
  because it does not help SAT instances. Full value-precedence constraints
  would break more symmetry.
- The implied constraint is implemented for the Totalizer encoding only.
- Other hard UNSAT structures, for example combined counting and conflict
  arguments, can still lead to TIMEOUT. TIMEOUT is reported honestly as
  "unknown".
- Times depend on the machine. Each encoding comparison uses a single solver.
  Glucose overshoots the time limit by a few seconds when it is interrupted.

## 14. References

- O. Bailleux, Y. Boufkhad. Efficient CNF encoding of Boolean cardinality
  constraints. *CP 2003*, LNCS 2833.
- C. Sinz. Towards an optimal CNF encoding of Boolean cardinality constraints.
  *CP 2005*, LNCS 3709.
- A. Haken. The intractability of resolution. *Theoretical Computer Science*,
  39, 1985.
- G. Audemard, L. Simon. Predicting learnt clauses quality in modern SAT
  solvers (Glucose). *IJCAI 2009*.
- A. Ignatiev, A. Morgado, J. Marques-Silva. PySAT: A Python toolkit for
  prototyping with SAT oracles. *SAT 2018*.
- S. Russell, P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed.,
  2020 (Ch. 7: propositional logic, CNF, SAT).
