"""Tests: input validation, independent validator, heuristics, propagation,
complete search (cross-checked against brute force on 4x4 boards) and the
generated 9x9 instances."""
import json
import random
from itertools import product
from pathlib import Path

import pytest

from src import heuristics as H
from src.board import Cage, InvalidPuzzleError, Puzzle, from_dict, load_puzzle, sum_range
from src.constraints import CageConstraint, bit, values
from src.csp import KillerCSP
from src.generators import generate, partition_cages, random_grid
from src.solver import CONFIGS, LIMIT, NO_SOLUTION, SOLVED, Solver, Stats, solve
from src.validation import to_rows, validate

DATA = Path(__file__).resolve().parent.parent / "data" / "instances"
ALL = list(CONFIGS)


def mask(*vs):
    return sum(bit(v) for v in vs)


# ------------------------------------------------------------------ 4x4 brute force
def all_grids_4x4():
    grids, g = [], [[0] * 4 for _ in range(4)]

    def ok(r, c, v):
        if v in g[r] or any(g[i][c] == v for i in range(4)):
            return False
        br, bc = r - r % 2, c - c % 2
        return all(g[i][j] != v for i in range(br, br + 2) for j in range(bc, bc + 2))

    def rec(pos):
        if pos == 16:
            grids.append([row[:] for row in g])
            return
        r, c = divmod(pos, 4)
        for v in range(1, 5):
            if ok(r, c, v):
                g[r][c] = v
                rec(pos + 1)
                g[r][c] = 0

    rec(0)
    return grids


GRIDS_4 = all_grids_4x4()


def brute_count(p: Puzzle) -> int:
    return sum(1 for g in GRIDS_4 if not validate(p, g))


def random_4x4(seed: int) -> Puzzle:
    rng = random.Random(seed)
    grid = random_grid(4, rng)
    cages = partition_cages(grid, (1, rng.choice([2, 3, 4])), rng)
    if rng.random() < 0.4 and len(cages) >= 2:  # perturb two sums (keeps the total)
        a, b = rng.sample(range(len(cages)), 2)
        ca, cb = cages[a], cages[b]
        if ca.total + 1 <= sum_range(len(ca.cells), 4)[1] and cb.total - 1 >= sum_range(len(cb.cells), 4)[0]:
            cages[a], cages[b] = Cage(ca.total + 1, ca.cells), Cage(cb.total - 1, cb.cells)
    return Puzzle(4, tuple(cages), name=f"r4_{seed}")


def test_there_are_288_grids_4x4():
    assert len(GRIDS_4) == 288


@pytest.mark.parametrize("seed", range(40))
def test_solution_counts_match_brute_force_for_every_config(seed):
    p = random_4x4(seed)
    truth = brute_count(p)
    for name in ALL:
        res = solve(p, name, max_solutions=10_000)
        assert res.exhausted and len(res.solutions) == truth, (name, truth, len(res.solutions))
        assert len(set(res.solutions)) == len(res.solutions)  # no duplicates
        for s in res.solutions:
            assert validate(p, to_rows(s, 4)) == []


def test_brute_force_set_covers_all_statuses():
    counts = [brute_count(random_4x4(s)) for s in range(40)]
    assert 0 in counts and 1 in counts and any(c >= 2 for c in counts)


# ------------------------------------------------------------------ input validation
def simple_valid_dict():
    """4x4 with one cage per cell row-pair, built from a known grid."""
    g = GRIDS_4[0]
    cages = [{"sum": g[r][c] + g[r][c + 1], "cells": [[r, c], [r, c + 1]]} for r in range(4) for c in (0, 2)]
    return {"size": 4, "cages": cages}


def test_valid_dict_loads():
    p = from_dict(simple_valid_dict())
    assert p.size == 4 and len(p.cages) == 8 and brute_count(p) >= 1


@pytest.mark.parametrize("mutate,fragment", [
    (lambda d: d.update(size=5), "'size' must be 9"),
    (lambda d: d.update(cages=[]), "non-empty list"),
    (lambda d: d["cages"].pop(), "not covered"),
    (lambda d: d["cages"][0]["cells"].append([1, 0]), "belongs to cage"),
    (lambda d: d["cages"][0]["cells"].__setitem__(0, [4, 0]), "outside the 4x4 grid"),
    (lambda d: d["cages"][0].update(sum=1), "impossible for 2 distinct digits"),
    (lambda d: d["cages"][0].update(sum="7"), "must be an integer"),
    (lambda d: d["cages"][0].update(cells=[]), "non-empty list"),
    (lambda d: d.update(givens=[[0, 0, 9]]), "outside the grid or the digit range"),
    (lambda d: d.update(givens=[[0, 0, 1], [0, 0, 2]]), "given twice"),
])
def test_invalid_inputs_are_rejected(mutate, fragment):
    d = simple_valid_dict()
    mutate(d)
    with pytest.raises(InvalidPuzzleError) as exc:
        from_dict(d)
    assert any(fragment in e for e in exc.value.errors), exc.value.errors


def test_disconnected_cage_is_rejected():
    d = simple_valid_dict()
    # swap one cell between two cages so that both become disconnected
    d["cages"][0]["cells"][1], d["cages"][3]["cells"][1] = d["cages"][3]["cells"][1], d["cages"][0]["cells"][1]
    with pytest.raises(InvalidPuzzleError) as exc:
        from_dict(d)
    assert any("not orthogonally connected" in e for e in exc.value.errors)


def test_broken_json(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("{oops", encoding="utf-8")
    with pytest.raises(InvalidPuzzleError):
        load_puzzle(f)


def test_wrong_total_is_not_invalid_but_unsolvable():
    d = simple_valid_dict()
    d["cages"][0]["sum"] += 1  # still a possible sum for 2 digits, total now 41
    p = from_dict(d)
    res = solve(p)
    assert res.status == NO_SOLUTION and res.exhausted


# ------------------------------------------------------------------ independent validator
EX = from_dict(simple_valid_dict())
GOOD = [row[:] for row in GRIDS_4[0]]


def test_validator_accepts_solution():
    assert validate(EX, GOOD) == []


def test_validator_row_column_box_rules():
    bad = [row[:] for row in GOOD]
    bad[0][0], bad[0][1] = bad[0][1], bad[0][0]  # row still fine, columns/boxes/cages?
    errs = validate(EX, bad)
    assert any("column" in e for e in errs)
    bad2 = [row[:] for row in GOOD]
    bad2[0][0] = bad2[0][1]
    errs2 = validate(EX, bad2)
    assert any("row 1" in e for e in errs2) and any("repeats a digit" in e for e in errs2)


def test_validator_cage_sum_and_repeats():
    p = Puzzle(4, tuple(Cage(c.total + (1 if k == 0 else -1 if k == 1 else 0), c.cells)
                        for k, c in enumerate(EX.cages)))
    errs = validate(p, GOOD)
    assert any("cage #0 sums to" in e for e in errs) and any("cage #1 sums to" in e for e in errs)


def test_validator_shape_and_digits():
    assert validate(EX, GOOD[:3]) == ["grid must be 4x4"]
    assert "cells without a digit" in validate(EX, [[0] * 4] * 4)[0]


def test_validator_givens():
    p = Puzzle(4, EX.cages, givens=((0, 0, GOOD[0][0] % 4 + 1),))
    assert any("given" in e for e in validate(p, GOOD))


# ------------------------------------------------------------------ heuristics
def tiny_csp():
    return KillerCSP(EX)


def test_mrv_picks_smallest_domain_and_degree_breaks_ties():
    csp = tiny_csp()
    assignment = [0] * 16
    opts = [mask(1, 2, 3, 4)] * 16
    opts[5] = mask(2, 3)
    assert H.select_mrv(csp, list(range(16)), opts, assignment) == 5
    opts[9] = mask(1, 4)
    # tie between 5 and 9: give 5 fewer unassigned neighbours
    for y in csp.neighbors[5]:
        if y != 9:
            assignment[y] = 1
    assert H.degree(csp, 9, assignment) > H.degree(csp, 5, assignment)
    unassigned = [x for x in range(16) if not assignment[x]]
    assert H.select_mrv(csp, unassigned, opts, assignment) == 9
    assert H.select_mrv(csp, unassigned, opts, assignment, use_degree=False) == 5


def test_static_order_is_row_major():
    assert H.select_static(tiny_csp(), [7, 3, 12], [0] * 16) == 3


def test_lcv_orders_by_number_of_ruled_out_neighbour_options():
    csp = tiny_csp()
    assignment = [0] * 16
    opts = [mask(1, 2, 3, 4)] * 16
    for y in csp.neighbors[0]:
        opts[y] = mask(1, 2)       # value 1 and 2 appear in every neighbour
    opts[csp.neighbors[0][0]] = mask(3)  # one neighbour contains 3, none contains 4
    order = H.order_lcv(csp, 0, opts, assignment)
    assert order[0] == 4 and order[1] == 3
    assert H.lcv_score(csp, 0, 4, opts, assignment) == 0


# ------------------------------------------------------------------ constraints / propagation
def test_cage_partial_check_detects_violations_early():
    st = Stats()
    cage = CageConstraint(0, 3, (0, 1), 4)  # two cells, sum 3 -> {1, 2}
    a = [0] * 16
    assert cage.consistent_value(0, 1, a, st) and cage.consistent_value(0, 2, a, st)
    assert not cage.consistent_value(0, 3, a, st)  # 3 + at least 1 > 3
    a[0] = 1
    assert not cage.consistent_value(1, 1, a, st)  # repeat inside the cage
    assert cage.consistent_value(1, 2, a, st) and not cage.consistent_value(1, 4, a, st)
    assert st.checks == 6  # one check per call


def test_cage_forward_check():
    st = Stats()
    cage = CageConstraint(0, 3, (0, 1), 4)
    d = [mask(1, 2, 3, 4)] * 16
    a = [0] * 16
    assert cage.forward_check(d, a, st) == [0, 1] and d[0] == d[1] == mask(1, 2)
    a[0], d[0] = 1, mask(1)
    assert cage.forward_check(d, a, st) == [1] and d[1] == mask(2)


@pytest.mark.parametrize("seed", range(60))
def test_gac_equals_brute_force_supports(seed):
    rng = random.Random(seed)
    n = 9
    k = rng.randint(1, 5)
    cells = tuple(range(k + 2))
    a = [0] * 81
    assigned = rng.sample(range(1, 10), 2) if rng.random() < 0.5 else []
    for c, v in zip(cells[k:], assigned):
        a[c] = v
    free = [c for c in cells if not a[c]]
    total = sum(a[c] for c in cells) + rng.randint(sum_range(len(free), n)[0], sum_range(len(free), n)[1])
    d = [0] * 81
    for c in cells:
        d[c] = bit(a[c]) if a[c] else sum(bit(v) for v in range(1, 10) if rng.random() < 0.6)
    cage = CageConstraint(0, total, cells, n)
    expected = {c: 0 for c in free}
    used = {a[c] for c in cells if a[c]}
    rem = total - sum(used)
    for combo in product(*[list(values(d[c])) for c in free]):
        if len(set(combo)) == len(combo) and not used & set(combo) and sum(combo) == rem:
            for c, v in zip(free, combo):
                expected[c] |= bit(v)
    dd = list(d)
    res = cage.gac(dd, a, Stats())
    if any(expected[c] == 0 for c in free) and free:
        assert res is None
    else:
        assert all(dd[c] == expected[c] for c in free)


def test_mac_root_domains_are_subsets_of_fc_root_domains():
    p = generate("medium", 0)
    fc = Solver(p, "BT+MRV+LCV+FC")._root_domains(Stats())
    mac = Solver(p, "BT+MRV+LCV+MAC")._root_domains(Stats())
    assert all(m & ~f == 0 for m, f in zip(mac, fc))
    assert sum(x.bit_count() for x in mac) < sum(x.bit_count() for x in fc)


@pytest.mark.parametrize("seed", range(3))
def test_fc_explores_the_same_tree_as_mrv_over_legal_values(seed):
    """BT+MRV computes legal values by checking constraints; BT+MRV+FC keeps the
    same information in its domains. Both make the same assignments; FC only
    pays far fewer constraint checks for it (documented property)."""
    p = generate("easy", seed)
    a, b = solve(p, "BT+MRV"), solve(p, "BT+MRV+FC")
    assert a.solution == b.solution
    assert a.stats.assignments == b.stats.assignments and a.stats.backtracks == b.stats.backtracks
    assert b.stats.checks < a.stats.checks


# ------------------------------------------------------------------ search behaviour
def test_limit_is_not_no_solution():
    p = generate("medium", 1)
    res = solve(p, "BT", node_limit=50)
    assert res.status == LIMIT and not res.exhausted and res.uniqueness == "unknown"


def test_time_limit():
    res = solve(generate("medium", 1), "BT", time_limit=0.0)
    assert res.status == LIMIT


@pytest.mark.parametrize("name", ALL)
def test_every_config_solves_easy_9x9(name):
    p = generate("easy", 0)
    res = solve(p, name, node_limit=500_000)
    assert res.status == SOLVED
    assert validate(p, to_rows(res.solution, 9)) == []
    assert to_rows(res.solution, 9) == p.metadata["generating_grid"]  # unique puzzle


def test_mac_solves_easy_without_backtracking():
    res = solve(generate("easy", 0), "BT+MRV+LCV+MAC")
    assert res.status == SOLVED and res.stats.backtracks == 0


# ------------------------------------------------------------------ stored instances
INSTANCE_FILES = sorted(DATA.glob("*.json"))


@pytest.mark.skipif(not INSTANCE_FILES, reason="run experiments/generate_instances.py first")
@pytest.mark.parametrize("path", INSTANCE_FILES, ids=lambda p: p.stem)
def test_stored_instances_have_the_recorded_status(path):
    p = load_puzzle(path)
    assert p.metadata.get("synthetic") is True
    res = solve(p, max_solutions=2, time_limit=60)
    expected = p.metadata["uniqueness"]
    assert res.uniqueness == expected, (res.uniqueness, expected)
    for s in res.solutions:
        assert validate(p, to_rows(s, 9)) == []
    if expected == "unique":
        assert to_rows(res.solution, 9) == p.metadata["generating_grid"]
