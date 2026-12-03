import random

import pytest

from src.astar import LIMIT, SOLVED, UNSOLVABLE, astar
from src.board import Instance
from src.heuristics import HEURISTICS
from src.oracle import is_solvable
from src.validation import validate

NAMES = list(HEURISTICS)


def run(inst, name, **kw):
    return astar(inst, HEURISTICS[name], name=name, **kw)


def check_solved(inst, res):
    assert res.status == SOLVED
    assert res.cost == inst.n
    assert validate(inst, res.queens) == []
    assert res.path() == res.queens


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [1, 4, 5, 6, 8])
def test_no_blocks_solvable(name, n):
    inst = Instance(n)
    check_solved(inst, run(inst, name))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [2, 3])
def test_classic_unsolvable_sizes(name, n):
    res = run(Instance(n), name)
    assert res.status == UNSOLVABLE and res.solution is None and res.cost is None


@pytest.mark.parametrize("name", NAMES)
def test_official_example(name):
    inst = Instance(4, frozenset({(0, 0), (1, 1), (3, 2)}))
    res = run(inst, name)
    check_solved(inst, res)
    assert res.solution == (2, 0, 3, 1)  # the unique solution


@pytest.mark.parametrize("name", NAMES)
def test_single_blocked_square_n1(name):
    assert run(Instance(1, frozenset({(0, 0)})), name).status == UNSOLVABLE


@pytest.mark.parametrize("name", NAMES)
def test_fully_blocked_row(name):
    inst = Instance(6, frozenset((3, c) for c in range(6)))
    assert run(inst, name).status == UNSOLVABLE


@pytest.mark.parametrize("name", NAMES)
def test_fully_blocked_column(name):
    inst = Instance(6, frozenset((r, 2) for r in range(6)))
    assert run(inst, name).status == UNSOLVABLE


@pytest.mark.parametrize("name", NAMES)
def test_blocks_on_some_squares_still_solvable(name):
    inst = Instance(8, frozenset({(0, 0), (1, 1), (2, 2), (5, 7), (7, 3)}))
    check_solved(inst, run(inst, name))


def test_expansion_limit():
    res = run(Instance(12), "h1", max_expansions=3)
    assert res.status == LIMIT and res.stats.expanded == 3


def test_time_limit():
    res = run(Instance(14, frozenset({(0, 0)})), "h1", time_limit=0.0)
    assert res.status == LIMIT


def test_tree_has_no_duplicates():
    res = run(Instance(8), "h1")
    assert res.stats.dup_skips == 0


def test_statistics_are_coherent():
    res = run(Instance(8, frozenset({(0, 3), (4, 4)})), "h2")
    st = res.stats
    assert st.expanded <= st.visited <= st.generated + 1
    assert st.visited == st.generated - st.pruned - st.dup_skips + 1
    assert st.max_frontier >= 1 and st.time_s >= 0


def test_tiebreak_does_not_change_correctness():
    inst = Instance(7, frozenset({(1, 1), (3, 5)}))
    res = astar(inst, HEURISTICS["h_adm"], tiebreak=HEURISTICS["h3"], name="h_adm+tb")
    check_solved(inst, res)


def _random_instances(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.randint(4, 8)
        p = rng.choice([0.0, 0.1, 0.2, 0.3, 0.4])
        yield Instance(n, frozenset((r, c) for r in range(n) for c in range(n) if rng.random() < p))


def test_time_limit_is_honoured_on_a_hard_instance():
    # Classic N=30 is far beyond what h1 solves in 0.3 s (measured: > 20 s).
    res = run(Instance(30), "h1", time_limit=0.3)
    assert res.status == LIMIT and res.solution is None and res.cost is None
    assert res.stats.time_s < 2.0


# --------------------------------------------------------------------------
# Boundary cases
# --------------------------------------------------------------------------
FULL5 = Instance(5, frozenset((r, c) for r in range(5) for c in range(5)))


@pytest.mark.parametrize("name", NAMES)
def test_fully_blocked_board(name):
    res = run(FULL5, name)
    assert res.status == UNSOLVABLE and res.solution is None
    # h1 cannot see the dead end and must expand the root (which has no
    # successors); the other three already return +inf for the root.
    assert res.stats.expanded == (1 if name == "h1" else 0)
    assert res.stats.generated == 0 and res.stats.visited == 1


@pytest.mark.parametrize("name", NAMES)
def test_only_the_cells_of_one_solution_are_free(name):
    sol = (0, 4, 7, 5, 2, 6, 1, 3)  # a classic 8-queens solution
    free = set(enumerate(sol))
    inst = Instance(8, frozenset((r, c) for r in range(8) for c in range(8) if (r, c) not in free))
    res = run(inst, name)
    check_solved(inst, res)
    assert res.solution == sol


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("line", [0, 2, 4])
def test_every_fully_blocked_row_or_column_is_unsolvable(name, line):
    row = Instance(5, frozenset((line, c) for c in range(5)))
    col = Instance(5, frozenset((r, line) for r in range(5)))
    assert run(row, name).status == UNSOLVABLE
    assert run(col, name).status == UNSOLVABLE


def test_blocked_row_detected_at_root_by_h2_and_column_only_by_h_adm():
    """A blocked row empties a domain (h2 sees it immediately). A blocked
    column empties no domain, so h2 must search, while the matching relaxation
    of h_adm detects that N rows cannot use N-1 columns already at the root."""
    row = Instance(6, frozenset((3, c) for c in range(6)))
    col = Instance(6, frozenset((r, 2) for r in range(6)))
    assert run(row, "h2").stats.expanded == 0
    assert run(col, "h2").stats.expanded > 0
    assert run(col, "h_adm").stats.expanded == 0


# --------------------------------------------------------------------------
# LIMIT status
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_expansion_budget_is_exact(name):
    """Regression test: with exactly the number of expansions the search needs,
    the goal must still be returned; with one fewer the status is LIMIT."""
    inst = Instance(7, frozenset({(0, 0), (2, 5), (4, 1)}))
    full = run(inst, name)
    check_solved(inst, full)
    e = full.stats.expanded
    same = run(inst, name, max_expansions=e)
    assert same.status == SOLVED and same.solution == full.solution
    short = run(inst, name, max_expansions=e - 1)
    assert short.status == LIMIT and short.stats.expanded == e - 1 and short.solution is None


@pytest.mark.parametrize("name", NAMES)
def test_limit_on_unsolvable_instance_is_not_reported_as_unsolvable(name):
    # A blocked column is invisible to h1/h2/h3 at the root, so they need many
    # expansions; LIMIT must be reported instead of a premature "no solution".
    inst = Instance(9, frozenset((r, 4) for r in range(9)))
    res = run(inst, name, max_expansions=2)
    if name == "h_adm":
        assert res.status == UNSOLVABLE  # proven at the root, no expansion needed
    else:
        assert res.status == LIMIT


@pytest.mark.parametrize("name", NAMES)
def test_zero_time_limit(name):
    res = run(Instance(8), name, time_limit=0.0)
    assert res.status == LIMIT and res.stats.expanded == 0


# --------------------------------------------------------------------------
# Larger N
# --------------------------------------------------------------------------
# N=10: p=0.15 gives solvable boards; p=0.45 gives a mix (3 solvable, 5 not).
MEDIUM = [(0.15, s) for s in range(4)] + [(0.45, s) for s in range(8)]


def test_medium_set_contains_solvable_and_unsolvable():
    from src.generators import generate

    flags = {is_solvable(generate("uniform", 10, p, s)) for p, s in MEDIUM}
    assert flags == {True, False}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("p,seed", MEDIUM)
def test_medium_n_all_heuristics_agree_with_oracle(name, p, seed):
    from src.generators import generate

    inst = generate("uniform", 10, p, seed)
    res = run(inst, name, time_limit=30)
    if is_solvable(inst):
        check_solved(inst, res)
    else:
        assert res.status == UNSOLVABLE


@pytest.mark.parametrize("name", ["h1", "h2", "h_adm"])
@pytest.mark.parametrize("n,p", [(16, 0.0), (16, 0.05), (18, 0.05)])
def test_large_n_admissible_heuristics(name, n, p):
    from src.generators import generate

    inst = generate("uniform", n, p, seed=1)
    res = run(inst, name, time_limit=60)
    assert res.status in (SOLVED, UNSOLVABLE)
    if res.status == SOLVED:
        check_solved(inst, res)
    else:
        assert not is_solvable(inst)


def test_h3_solves_n12():
    check_solved(Instance(12), run(Instance(12), "h3", time_limit=60))


# --------------------------------------------------------------------------
# Documented consequence of the model (uniform cost, plateau of f)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(10))
def test_admissible_heuristics_follow_the_same_order(seed):
    """For h1, h2 and h_adm every frontier node has f = N, so the order is
    decided by the common tie-breaking rule (-g, insertion order). The three
    therefore return the SAME solution - the lexicographically first one, as
    found by the independent oracle - and pruning can only remove nodes:
    expanded(h_adm) <= expanded(h2) <= expanded(h1)."""
    from src.generators import generate
    from src.oracle import solve_exact

    inst = generate("uniform", 6 + seed % 6, 0.1, seed)
    ref = solve_exact(inst)
    results = {k: run(inst, k) for k in ("h1", "h2", "h_adm")}
    for res in results.values():
        assert res.solution == ref
    e = {k: r.stats.expanded for k, r in results.items()}
    assert e["h_adm"] <= e["h2"] <= e["h1"]


@pytest.mark.parametrize("name", NAMES)
def test_differential_against_oracle(name):
    """A* finds a solution  <=>  the independent oracle says one exists."""
    for inst in _random_instances(seed=7, count=60):
        res = run(inst, name)
        if is_solvable(inst):
            check_solved(inst, res)
        else:
            assert res.status == UNSOLVABLE, inst
