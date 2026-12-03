# Official evaluation code (reference only)

`official_evaluator_small_graph.py` is the official SpOC-3 fitness function
(UDP `graph_torso_udp`). It was downloaded unchanged from
<https://api.optimize.esa.int/media/problems/spoc-3-torso-decompositions-small-graph-1711380312223.py>.

SHA-256: `5D64AC5D67C003D96675CE8E85C02CB9D6AEFA85BA3C51F55E4A16530B9163E6`.

**It is not used by the solver.** The search uses the independent
re-implementation `src/torso_evaluator.py`, and reported solutions are checked
with a third, independent algorithm, `src/validation.py`. The official code
serves only as the reference for cross-checking:

- `official_harness.py` loads the file without modifying it. pygmo and loguru
  are replaced by empty modules, because the official `fitness` never uses
  them: they appear only in logging, plotting and the leaderboard
  hypervolume. numpy and torch are the real libraries.
- `tests/test_torso.py::test_matches_unmodified_official_evaluator` compares
  48 random decision vectors and 8 vectors with repeated entries. The test is
  skipped if torch is not installed.
- `experiments/crosscheck_official.py` compares 243 decision vectors,
  including the official easy and medium graphs. The result is in
  `results/tables/official_crosscheck.csv`: **0 mismatches**.

To run the cross-check: `pip install torch numpy`. torch is not part of the
shared `requirements.txt`, because it is large and the solver does not need it.
