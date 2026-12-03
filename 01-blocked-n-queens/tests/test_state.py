from src.board import Instance
from src.oracle import extensions
from src.state import State, iter_bits


def test_iter_bits():
    assert list(iter_bits(0)) == []
    assert list(iter_bits(0b101001)) == [0, 3, 5]


def test_initial_state():
    s = State()
    assert s.k == 0 and not s.is_goal(4) and s.queens() == []


def test_attacked_mask_hand_computed():
    # Queen at (0,1) on a 4x4 board. Row 2 (d=2): columns 1, 3 and -1 (off board).
    s = State((1,))
    assert sorted(iter_bits(s.attacked_mask(2, 4))) == [1, 3]
    # Row 1 (d=1): columns 1, 2, 0.
    assert sorted(iter_bits(s.attacked_mask(1, 4))) == [0, 1, 2]


def test_domain_respects_blocks():
    inst = Instance(4, frozenset({(1, 3)}))
    s = State((1,))
    assert s.domain(1, inst) == []  # 0,1,2 attacked, 3 blocked
    assert s.domain(2, inst) == [0, 2]


def test_successors_are_children_with_one_more_queen():
    inst = Instance(5)
    s = State((0,))
    kids = s.successors(inst)
    assert [c.cols for c in kids] == [(0, 2), (0, 3), (0, 4)]
    assert all(c.k == 2 for c in kids)


def test_goal_has_no_successors():
    inst = Instance(4)
    assert State((1, 3, 0, 2)).successors(inst) == []


def test_successors_agree_with_independent_oracle():
    # Cross-check the bitmask code against the plain-integer oracle on every
    # consistent prefix of several instances.
    instances = [
        Instance(6),
        Instance(6, frozenset({(0, 0), (2, 3), (4, 1), (5, 5)})),
        Instance(7, frozenset({(r, (2 * r) % 7) for r in range(7)})),
    ]
    for inst in instances:
        stack = [()]
        while stack:
            p = stack.pop()
            mine = [c.cols[-1] for c in State(p).successors(inst)]
            assert mine == extensions(inst, p), (inst, p)
            stack.extend(p + (c,) for c in mine)


def test_state_is_hashable_and_immutable():
    a, b = State((1, 3)), State((1, 3))
    assert a == b and hash(a) == hash(b) and len({a, b}) == 1
