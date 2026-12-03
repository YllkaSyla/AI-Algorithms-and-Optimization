import math
import random

import pytest

from src.board import Instance
from src.heuristics import (
    HEURISTICS,
    h1_remaining_queens,
    h2_forward_checking,
    h3_domain_tightness,
    h_adm_matching,
    max_bipartite_matching,
)
from src.oracle import enumerate_reachable
from src.state import State

INF = math.inf


def test_h1_values():
    inst = Instance(6)
    assert h1_remaining_queens(State(), inst) == 6
    assert h1_remaining_queens(State((1, 3)), inst) == 4


def test_h2_detects_empty_domain():
    # Queen (0,1); row 1 has columns 0,1,2 attacked and column 3 blocked.
    inst = Instance(4, frozenset({(1, 3)}))
    assert h2_forward_checking(State((1,)), inst) == INF
    assert h2_forward_checking(State((1,)), Instance(4)) == 3


def test_h3_counterexample_overestimates():
    # N=4, block (0,0): h*(empty) = 4, but h3 = 4/3 + 1 + 1 + 1 > 4.
    inst = Instance(4, frozenset({(0, 0)}))
    assert h3_domain_tightness(State(), inst) == pytest.approx(4 / 3 + 3)
    assert h3_domain_tightness(State(), inst) > 4


def test_h3_equals_n_on_empty_unblocked_board():
    assert h3_domain_tightness(State(), Instance(7)) == pytest.approx(7)


def test_matching():
    assert max_bipartite_matching([0b011, 0b001, 0b100]) == 3
    assert max_bipartite_matching([0b001, 0b001]) == 1        # Hall violation
    assert max_bipartite_matching([0b110, 0b011, 0b101]) == 3  # needs augmenting
    assert max_bipartite_matching([]) == 0


def test_h_adm_catches_hall_violation_that_h2_misses():
    # 5x5. After placing nothing, rows 3 and 4 may only use column 0
    # (all other cells blocked). No domain is empty -> h2 is finite,
    # but the two rows compete for one column -> h_adm = inf.
    blocked = {(r, c) for r in (3, 4) for c in range(1, 5)}
    inst = Instance(5, frozenset(blocked))
    assert h2_forward_checking(State(), inst) == 5
    assert h_adm_matching(State(), inst) == INF


def _random_instances(seed, count, sizes=range(4, 8), densities=(0.0, 0.1, 0.2, 0.3)):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n = rng.choice(list(sizes))
        p = rng.choice(densities)
        blocked = {(r, c) for r in range(n) for c in range(n) if rng.random() < p}
        out.append(Instance(n, frozenset(blocked)))
    return out


INSTANCES = [Instance(4, frozenset({(0, 0), (1, 1), (3, 2)})), Instance(6), Instance(3)]
INSTANCES += _random_instances(seed=2026, count=25)
# Larger boards: classic 8x8 (2057 reachable states) and blocked 8x8 boards.
INSTANCES += [Instance(8)] + _random_instances(seed=88, count=4, sizes=[8], densities=(0.1, 0.2))


@pytest.mark.parametrize("name", list(HEURISTICS))
def test_goal_state_has_zero_heuristic(name):
    # A goal must have h = 0 (h*(goal) = 0); otherwise h is not admissible.
    inst = Instance(4, frozenset({(0, 0), (1, 1), (3, 2)}))
    assert HEURISTICS[name](State((2, 0, 3, 1)), inst) == 0


def test_root_values_on_fully_blocked_board():
    inst = Instance(4, frozenset((r, c) for r in range(4) for c in range(4)))
    assert h1_remaining_queens(State(), inst) == 4
    for h in (h2_forward_checking, h3_domain_tightness, h_adm_matching):
        assert h(State(), inst) == INF


@pytest.mark.parametrize("name", ["h1", "h2", "h_adm"])
def test_admissible_heuristics_never_overestimate(name):
    """h(s) <= h*(s) on EVERY reachable state, with h* from the independent oracle."""
    h = HEURISTICS[name]
    for inst in INSTANCES:
        for prefix, ok in enumerate_reachable(inst).items():
            hs = INF if not ok else inst.n - len(prefix)
            assert h(State(prefix), inst) <= hs, (name, inst, prefix)


@pytest.mark.parametrize("name", ["h1", "h2", "h_adm"])
def test_admissible_heuristics_are_consistent(name):
    """h(s) <= 1 + h(s') on every edge of the reachable search tree."""
    h = HEURISTICS[name]
    for inst in INSTANCES:
        for prefix in enumerate_reachable(inst):
            s = State(prefix)
            hs = h(s, inst)
            for child in s.successors(inst):
                assert hs <= 1 + h(child, inst), (name, inst, prefix)


def test_h3_is_not_admissible_but_never_wrongly_infinite():
    overestimates = 0
    for inst in INSTANCES:
        for prefix, ok in enumerate_reachable(inst).items():
            v = h3_domain_tightness(State(prefix), inst)
            if ok:
                assert v != INF  # never prunes a completable state
                overestimates += v > inst.n - len(prefix) + 1e-12
    assert overestimates > 0


def test_h_adm_dominates_h2():
    for inst in INSTANCES:
        for prefix in enumerate_reachable(inst):
            s = State(prefix)
            assert h_adm_matching(s, inst) >= h2_forward_checking(s, inst)
