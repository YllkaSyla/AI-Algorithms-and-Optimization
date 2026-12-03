from src.board import Instance
from src.validation import is_valid, validate

EX = Instance(4, frozenset({(0, 0), (1, 1), (3, 2)}))
# Official example solution queen(2,1) queen(4,2) queen(1,3) queen(3,4), 0-based:
EX_SOL = [(1, 0), (3, 1), (0, 2), (2, 3)]


def _has(errors, text):
    return any(text in e for e in errors)


def test_official_solution_is_valid():
    assert validate(EX, EX_SOL) == []
    assert is_valid(EX, EX_SOL)


def test_wrong_number_of_queens():
    assert _has(validate(EX, EX_SOL[:3]), "expected 4 queens")


def test_two_queens_in_a_row():
    errs = validate(Instance(4), [(0, 1), (0, 3), (2, 0), (3, 2)])
    assert _has(errs, "rows without exactly one queen")


def test_two_queens_in_a_column():
    errs = validate(Instance(4), [(0, 1), (1, 3), (2, 1), (3, 2)])
    assert _has(errs, "columns without exactly one queen")


def test_diagonal_attack():
    errs = validate(Instance(4), [(0, 0), (1, 2), (2, 3), (3, 1)])
    assert _has(errs, "diagonal attacks")
    assert not _has(errs, "rows") and not _has(errs, "columns")


def test_anti_diagonal_attack():
    errs = validate(Instance(4), [(0, 3), (1, 2), (2, 0), (3, 1)])
    assert _has(errs, "diagonal attacks")


def test_queen_on_blocked_square():
    # The 4-queens solution (1,3,0,2) with (0,1) blocked.
    inst = Instance(4, frozenset({(0, 1)}))
    errs = validate(inst, [(0, 1), (1, 3), (2, 0), (3, 2)])
    assert errs == ["queens on blocked squares: [(0, 1)]"]


def test_empty_placement_is_invalid():
    errs = validate(Instance(3), [])
    assert _has(errs, "expected 3 queens") and _has(errs, "rows") and _has(errs, "columns")


def test_two_queens_on_the_same_square():
    assert _has(validate(Instance(2), [(0, 0), (0, 0)]), "same square")


def test_no_placement_is_valid_for_n2():
    # Exhaustively: every placement of 2 queens on a 2x2 board violates something.
    inst = Instance(2)
    for a in range(2):
        for b in range(2):
            assert validate(inst, [(0, a), (1, b)]) != []


def test_outside_board():
    assert _has(validate(Instance(2), [(0, 0), (5, 5)]), "outside the board")
