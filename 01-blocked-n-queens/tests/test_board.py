from pathlib import Path

import pytest

from src.board import Instance, format_solution, parse_lp, read_lp, write_lp

DATA = Path(__file__).resolve().parent.parent / "data" / "instances"


def test_official_example_parses_to_zero_based():
    inst = read_lp(DATA / "official_example.lp")
    assert inst.n == 4
    assert inst.blocked == frozenset({(0, 0), (1, 1), (3, 2)})
    assert inst.name == "official_example"


def test_roundtrip(tmp_path):
    inst = Instance(6, frozenset({(0, 5), (2, 3), (5, 0)}), name="rt")
    write_lp(inst, tmp_path / "rt.lp")
    assert read_lp(tmp_path / "rt.lp") == inst


def test_masks():
    inst = Instance(4, frozenset({(1, 0), (1, 3)}))
    assert inst.blocked_mask(1) == 0b1001
    assert inst.free_mask(1) == 0b0110
    assert inst.free_mask(0) == 0b1111
    assert inst.is_blocked(1, 3) and not inst.is_blocked(0, 3)


@pytest.mark.parametrize("n", [0, -3])
def test_rejects_non_positive_size(n):
    with pytest.raises(ValueError):
        Instance(n)


def test_rejects_block_outside_board():
    with pytest.raises(ValueError):
        Instance(3, frozenset({(3, 0)}))
    with pytest.raises(ValueError):
        parse_lp("num(1). num(2). block(3,1).")


@pytest.mark.parametrize(
    "text",
    ["num(1). num(3).", "block(1,1).", "num(1). queen(1,1).", ""],
)
def test_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_lp(text)


def test_comments_and_whitespace():
    inst = parse_lp("% c\nnum( 1 ).num(2).\n block( 2 , 1 ). % trailing")
    assert inst.n == 2 and inst.blocked == frozenset({(1, 0)})


def test_large_and_fully_blocked_roundtrip(tmp_path):
    big = Instance(50, frozenset({(0, 49), (49, 0), (25, 25)}), name="big")
    full = Instance(7, frozenset((r, c) for r in range(7) for c in range(7)), name="full")
    for inst in (big, full):
        write_lp(inst, tmp_path / f"{inst.name}.lp")
        assert read_lp(tmp_path / f"{inst.name}.lp") == inst
    assert full.density == 1.0 and all(full.free_mask(r) == 0 for r in range(7))


def test_duplicate_block_facts_are_merged():
    inst = parse_lp("num(1). num(2). block(1,2). block(1,2).")
    assert inst.blocked == frozenset({(0, 1)})


def test_format_solution_is_one_based():
    assert format_solution([(1, 0), (0, 2)]) == "queen(1,3). queen(2,1)."
