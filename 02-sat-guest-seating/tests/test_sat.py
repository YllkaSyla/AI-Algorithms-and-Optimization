"""End-to-end tests of the SAT model: SAT and UNSAT instances, each constraint,
invalid input, the independent validator and the full 100-guest instance."""
import json
import random
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from src.constraints import merge_groups, obvious_conflicts
from src.generators import conflicting_group, oversized_group, pigeonhole, planted, too_many_men
from src.instance import Guest, Instance, InvalidInstanceError, from_dict, load_instance
from src.solver import SAT, TIMEOUT, UNSAT, run_solver, solve_instance
from src.validation import validate

DATA = Path(__file__).resolve().parent.parent / "data" / "instances"


def make(tables, capacity, genders, incompatible=(), together=(), diff=3):
    guests = tuple(Guest(f"g{i}", s) for i, s in enumerate(genders))
    return Instance(tables=tables, capacity=capacity, guests=guests,
                    incompatible=tuple(incompatible), together=tuple(together),
                    max_gender_difference=diff, name="tiny")


def brute_force_solvable(inst: Instance) -> bool:
    """Exhaustive oracle: try every assignment of guests to tables."""
    ids = [g.id for g in inst.guests]
    return any(not validate(inst, {g: t + 1 for g, t in zip(ids, tables)})
               for tables in product(range(inst.tables), repeat=len(ids)))


def tables_of(res):
    out = {}
    for g, t in res.assignment.items():
        out.setdefault(t, set()).add(g)
    return out


# --------------------------------------------------------------- 1, 2: SAT/UNSAT
def test_small_solvable_instance():
    inst = make(2, 2, "MFMF", incompatible=[("g0", "g2")], together=[("g0", "g1")], diff=0)
    res = solve_instance(inst)
    assert res.status == SAT and res.valid
    assert res.assignment["g0"] == res.assignment["g1"] != res.assignment["g2"]


def test_small_unsolvable_instance():
    # 3 mutually incompatible guests, 2 tables -> pigeonhole, UNSAT
    inst = make(2, 2, "MFMF", incompatible=[("g0", "g1"), ("g0", "g2"), ("g1", "g2")], diff=2)
    assert not brute_force_solvable(inst)
    res = solve_instance(inst)
    assert res.status == UNSAT and res.assignment == {}


@pytest.mark.parametrize("seed", range(40))
def test_random_tiny_instances_agree_with_brute_force(seed):
    """SAT/UNSAT answer == exhaustive search, for every encoding option."""
    rng = random.Random(seed)
    tables, capacity = rng.choice([(2, 2), (3, 2), (2, 3), (3, 3)])
    n = tables * capacity
    genders = "".join(rng.choice("MF") for _ in range(n))
    ids = [f"g{i}" for i in range(n)]
    pairs = [tuple(rng.sample(ids, 2)) for _ in range(rng.randint(0, n))]
    groups = [tuple(rng.sample(ids, rng.randint(2, 3))) for _ in range(rng.randint(0, 2))]
    inst = make(tables, capacity, genders, pairs, groups, diff=rng.choice([0, 1, 2, 3]))
    truth = brute_force_solvable(inst)
    for kw in ({}, {"implied": False}, {"symmetry_breaking": True},
               {"encoding": "seqcounter"}, {"encoding": "sortnetwrk"}):
        res = solve_instance(inst, **kw)
        assert (res.status == SAT) == truth, kw
        if res.status == SAT:
            assert res.valid, (kw, res.validation_errors)


# --------------------------------------------------------------- 3-7: each constraint
FULL = load_instance(DATA / "sample_instance.json")
FULL_RES = solve_instance(FULL)


def test_full_instance_is_sat_and_valid():
    assert FULL.n_guests == 100 and FULL.tables == 10 and FULL.capacity == 10
    assert FULL_RES.status == SAT and FULL_RES.validation_errors == []


def test_every_guest_at_exactly_one_table():
    assert sorted(FULL_RES.assignment) == sorted(g.id for g in FULL.guests)
    assert all(1 <= t <= 10 for t in FULL_RES.assignment.values())


def test_every_table_has_exactly_ten_guests():
    assert {t: len(gs) for t, gs in tables_of(FULL_RES).items()} == {t: 10 for t in range(1, 11)}


def test_incompatible_pairs_are_separated():
    assert FULL.incompatible
    for a, b in FULL.incompatible:
        assert FULL_RES.assignment[a] != FULL_RES.assignment[b]


def test_together_groups_share_a_table():
    assert FULL.together
    for grp in FULL.together:
        assert len({FULL_RES.assignment[g] for g in grp}) == 1


def test_gender_balance_four_to_six_men():
    gender = {g.id: g.gender for g in FULL.guests}
    for members in tables_of(FULL_RES).values():
        men = sum(gender[g] == "M" for g in members)
        assert 4 <= men <= 6 and abs(men - (10 - men)) <= 3


def test_gender_bounds_formula():
    assert make(10, 10, "M" * 50 + "F" * 50).gender_bounds() == (4, 6)
    assert make(1, 3, "MMF", diff=0).gender_bounds() == (2, 1)  # empty -> UNSAT, not invalid
    assert solve_instance(make(1, 3, "MMF", diff=0)).status == UNSAT


def test_groups_are_merged_transitively():
    inst = make(2, 3, "MFMFMF", together=[("g0", "g1"), ("g1", "g2"), ("g4", "g5")], diff=3)
    assert merge_groups(inst) == [(0, 1, 2), (4, 5)]
    res = solve_instance(inst)
    assert res.status == SAT and res.assignment["g0"] == res.assignment["g2"]


def test_constraint_violation_makes_instance_unsat():
    # incompatible pair inside a transitively merged group
    inst = make(2, 3, "MFMFMF", incompatible=[("g0", "g2")], together=[("g0", "g1"), ("g1", "g2")])
    res = solve_instance(inst)
    assert res.status == UNSAT
    assert any("must also sit together" in r for r in res.unsat_reasons)


# --------------------------------------------------------------- generated UNSAT families
@pytest.mark.parametrize("factory", [too_many_men, oversized_group, conflicting_group])
def test_constructed_unsat_instances(factory):
    inst = factory()
    assert inst.metadata["expected"] == "UNSAT" and inst.n_guests == 100
    res = solve_instance(inst, time_limit=60)
    assert res.status == UNSAT
    assert obvious_conflicts(inst)


def test_pigeonhole_with_symmetry_breaking_is_unsat():
    res = solve_instance(pigeonhole(10, 10), symmetry_breaking=True, time_limit=60)
    assert res.status == UNSAT


def test_timeout_is_not_unsat():
    # Without symmetry breaking the solver cannot refute PHP(11,10) in 0.5 s.
    res = solve_instance(pigeonhole(10, 10), time_limit=0.5)
    assert res.status == TIMEOUT and res.assignment == {} and res.unsat_reasons == []


def test_implied_constraint_does_not_change_sat_answers():
    for seed in range(3):
        inst = planted(10, 10, n_incompatible=150, n_groups=10, seed=seed)
        a, b = solve_instance(inst, implied=True), solve_instance(inst, implied=False)
        assert a.status == b.status == SAT and a.valid and b.valid


@pytest.mark.parametrize("seed", range(5))
def test_planted_instances_are_sat(seed):
    inst = planted(10, 10, n_incompatible=200, n_groups=12, seed=seed)
    res = solve_instance(inst)
    assert res.status == SAT and res.valid


# --------------------------------------------------------------- 8: invalid input
VALID = json.loads((DATA / "sample_instance.json").read_text(encoding="utf-8"))


def mutated(**changes):
    data = json.loads(json.dumps(VALID))
    data.update(changes)
    return data


@pytest.mark.parametrize("data,fragment", [
    (mutated(guests=VALID["guests"][:-1]), "cannot fill"),
    (mutated(tables=0), "'tables' must be a positive integer"),
    (mutated(capacity="10"), "'capacity' must be a positive integer"),
    (mutated(max_gender_difference=-1), "non-negative"),
    (mutated(guests=VALID["guests"][:-1] + [dict(VALID["guests"][0])]), "duplicate guest id"),
    (mutated(guests=[{**g, "gender": "X"} if i == 0 else g for i, g in enumerate(VALID["guests"])]),
     "allowed values are 'M' and 'F'"),
    (mutated(incompatible=[["G001", "NOPE"]]), "unknown guest"),
    (mutated(incompatible=[["G001", "G001"]]), "same guest more than once"),
    (mutated(incompatible=[["G001", "G002", "G003"]]), "exactly 2 guests"),
    (mutated(together=[["G001"]]), "at least 2 guests"),
    (mutated(together="G001"), "'together' must be a list"),
    ({"tables": 1}, "missing required field 'capacity'"),
    ([], "top-level JSON value must be an object"),
])
def test_invalid_input_is_rejected_with_explanation(data, fragment):
    with pytest.raises(InvalidInstanceError) as exc:
        from_dict(data)
    assert any(fragment in e for e in exc.value.errors), exc.value.errors


def test_invalid_json_file(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidInstanceError):
        load_instance(p)


def test_duplicate_pairs_are_merged_not_rejected():
    inst = from_dict(mutated(incompatible=[["G001", "G002"], ["G002", "G001"]]))
    assert len(inst.incompatible) == 1


# --------------------------------------------------------------- 9: validator
def test_validator_detects_every_kind_of_violation():
    good = dict(FULL_RES.assignment)
    assert validate(FULL, good) == []
    a, b = FULL.incompatible[0]
    g0, g1 = FULL.together[0][:2]

    broken = dict(good)
    broken.pop(next(iter(broken)))
    assert any("without a table" in e for e in validate(FULL, broken))

    assert any("non-existent table" in e for e in validate(FULL, {**good, a: 11}))
    assert any("unknown guests" in e for e in validate(FULL, {**good, "ZZZ": 1}))

    moved = {**good, a: good[b]}          # breaks the pair, and two table sizes
    errs = validate(FULL, moved)
    assert any("incompatible" in e for e in errs) and any("has 11 guests" in e for e in errs)

    other = next(g for g, t in good.items() if t != good[g0] and g not in FULL.together[0])
    swapped = {**good, g1: good[other], other: good[g1]}   # sizes kept, group split
    assert any("is split" in e for e in validate(FULL, swapped))

    gender = {g.id: g.gender for g in FULL.guests}
    tables = tables_of(FULL_RES)
    t1, t2 = 1, 2
    w1 = sorted(g for g in tables[t1] if gender[g] == "F")
    m2 = sorted(g for g in tables[t2] if gender[g] == "M")
    shifted = dict(good)
    for k in range(min(len(w1), len(m2))):      # move all women of t1 against men of t2
        shifted[w1[k]], shifted[m2[k]] = t2, t1
    assert any("difference > 3" in e for e in validate(FULL, shifted))


def test_solver_claims_are_rechecked(monkeypatch):
    """SAT is not trusted blindly. Simulate a buggy encoder that forgets the
    incompatibility constraints: the solver then says SAT, but the pipeline's
    independent validation must flag the seating as invalid."""
    import src.solver as solver_mod
    from src.constraints import NotTogether

    real = solver_mod.build_constraints
    monkeypatch.setattr(solver_mod, "build_constraints",
                        lambda *a, **k: [c for c in real(*a, **k) if not isinstance(c, NotTogether)])
    inst = make(2, 2, "MFMF", incompatible=[("g0", "g1")], together=[("g0", "g1")], diff=2)
    res = solve_instance(inst)
    assert res.status == SAT and not res.valid
    assert any("incompatible guests g0 and g1" in e for e in res.validation_errors)


def test_run_solver_statuses():
    assert run_solver([[1], [-1]]).status == UNSAT
    out = run_solver([[1, 2], [-1]])
    assert out.status == SAT and 2 in out.model
    with pytest.raises(ValueError):
        run_solver([[1]], solver="cadical195", time_limit=1)


def test_sample_instance_is_marked_synthetic():
    assert FULL.metadata.get("synthetic") is True
