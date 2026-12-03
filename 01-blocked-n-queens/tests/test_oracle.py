import math

import pytest

from src.board import Instance
from src.oracle import (
    completable,
    count_solutions,
    enumerate_reachable,
    h_star,
    is_consistent,
    solve_exact,
)
from src.validation import validate

# Known numbers of solutions of the classic N-Queens problem (OEIS A000170).
KNOWN = {1: 1, 2: 0, 3: 0, 4: 2, 5: 10, 6: 4, 7: 40, 8: 92}


@pytest.mark.parametrize("n,count", KNOWN.items())
def test_classic_solution_counts(n, count):
    assert count_solutions(Instance(n)) == count


def test_official_example():
    inst = Instance(4, frozenset({(0, 0), (1, 1), (3, 2)}))
    sol = solve_exact(inst)
    assert sol is not None
    assert validate(inst, list(enumerate(sol))) == []
    # Classic 4-queens has two solutions: (1,3,0,2) and (2,0,3,1).
    # (1,3,0,2) puts a queen on the blocked square (3,2), so exactly one remains,
    # and it is the solution published on the official page.
    assert count_solutions(inst) == 1 and sol == (2, 0, 3, 1)


def test_blocked_row_is_unsolvable():
    inst = Instance(5, frozenset((2, c) for c in range(5)))
    assert solve_exact(inst) is None and count_solutions(inst) == 0


def test_h_star_values():
    inst = Instance(4)
    assert h_star(inst, ()) == 4
    assert h_star(inst, (1,)) == 3          # extends to (1,3,0,2)
    assert h_star(inst, (0,)) == math.inf   # no 4-queens solution starts at col 0
    assert h_star(inst, (0, 0)) == math.inf  # inconsistent prefix


def test_enumerate_reachable_consistency():
    inst = Instance(5, frozenset({(0, 0), (3, 3)}))
    table = enumerate_reachable(inst)
    assert () in table
    for prefix, ok in table.items():
        assert is_consistent(inst, prefix)
        assert ok == completable(inst, prefix)
    full = [p for p in table if len(p) == inst.n]
    assert len(full) == count_solutions(inst)


def test_classic_8_reachable_state_count():
    # Number of consistent partial placements (incl. the empty board) for
    # classic 8-queens is 2057 - a well-known backtracking-tree size.
    assert len(enumerate_reachable(Instance(8))) == 2057
