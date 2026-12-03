"""Tests of the CNF building blocks: variables and the totalizer encoding."""
from itertools import product

import pytest
from pysat.solvers import Solver

from src.cnf_encoding import totalizer_range
from src.variables import DecodingError, Variables


def _counter(start):
    top = [start]

    def new_var():
        top[0] += 1
        return top[0]

    return new_var


@pytest.mark.parametrize("n", range(1, 8))
def test_totalizer_range_exhaustive(n):
    """For every bound pair and EVERY assignment of the inputs, the clauses are
    satisfiable exactly when lo <= (number of true inputs) <= hi."""
    lits = list(range(1, n + 1))
    for lo in range(0, n + 2):
        for hi in range(-1, n + 1):
            cls = totalizer_range(lits, lo, hi, _counter(n))
            with Solver(name="glucose4", bootstrap_with=cls) as s:
                for bits in product([0, 1], repeat=n):
                    assumptions = [v if b else -v for v, b in zip(lits, bits)]
                    assert s.solve(assumptions=assumptions) == (lo <= sum(bits) <= hi), (lo, hi, bits)


def test_totalizer_outputs_are_exact_unary_counts():
    """With `outputs`, out[j-1] must equal (count >= j) in every model."""
    n, lo, hi = 6, 1, 4
    lits = list(range(1, n + 1))
    outs: list[int] = []
    cls = totalizer_range(lits, lo, hi, _counter(n), outputs=outs)
    assert len(outs) == hi
    with Solver(name="glucose4", bootstrap_with=cls) as s:
        for bits in product([0, 1], repeat=n):
            if not lo <= sum(bits) <= hi:
                continue
            assert s.solve(assumptions=[v if b else -v for v, b in zip(lits, bits)])
            model = set(s.get_model())
            assert [o in model for o in outs] == [sum(bits) >= j for j in range(1, hi + 1)]


def test_totalizer_size_is_linear_in_the_bound():
    # n = 100, bound 10 (one table): clause count must stay far below n^2.
    cls = totalizer_range(list(range(1, 101)), 10, 10, _counter(100))
    assert len(cls) < 100 * 100 / 2


def test_variables_numbering_and_decoding():
    v = Variables(n_guests=3, n_tables=2)
    assert [v.x(0, 0), v.x(0, 1), v.x(2, 1)] == [1, 2, 6]
    assert v.meaning(6) == (2, 1) and v.meaning(7) is None
    aux = v.new_aux()
    assert aux == 7 and v.top == 7  # auxiliaries start after the primary block
    assert v.decode([1, -2, -3, 4, 5, -6]) == [0, 1, 0]
    with pytest.raises(DecodingError):
        v.decode([1, 2, -3, 4, 5, -6])   # guest 0 at two tables
    with pytest.raises(DecodingError):
        v.decode([-1, -2, -3, 4, 5, -6])  # guest 0 at no table
    with pytest.raises(IndexError):
        v.x(3, 0)
