import pytest

from src.generators import DISTRIBUTIONS, blocked_column, blocked_row, generate
from src.oracle import is_solvable
from src.visualization import render_board


@pytest.mark.parametrize("dist", DISTRIBUTIONS)
@pytest.mark.parametrize("n,p", [(6, 0.0), (8, 0.1), (10, 0.3), (5, 1.0)])
def test_exact_count_and_determinism(dist, n, p):
    a = generate(dist, n, p, seed=4)
    b = generate(dist, n, p, seed=4)
    assert a == b
    assert len(a.blocked) == round(p * n * n)


def test_different_seeds_differ():
    assert generate("uniform", 10, 0.2, 1) != generate("uniform", 10, 0.2, 2)


def test_diagonal_concentrates_on_bands():
    inst = generate("diagonal", 12, 0.1, 0)
    n = inst.n
    assert all(abs(r - c) <= 1 or abs(r + c - (n - 1)) <= 1 for r, c in inst.blocked)


def test_unsolvable_constructions():
    assert not is_solvable(blocked_row(5, 2))
    assert not is_solvable(blocked_column(5, 4))


def test_render_board():
    from src.board import Instance

    out = render_board(Instance(3, frozenset({(0, 0)})), [(1, 1)])
    assert out.splitlines() == ["  1 2 3", "1 X . .", "2 . Q .", "3 . . ."]
