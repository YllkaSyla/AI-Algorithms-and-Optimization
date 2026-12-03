"""Tests: graph loading, decision vectors, the elimination process and its
objectives (against hand-computed cases, the README example, an independent
validator and the unmodified official evaluator), Pareto tools, operators,
initial solutions and the metaheuristics."""
import random
import sys
from pathlib import Path

import pytest

from src.genetic_algorithm import Individual, crowding_distance, fast_non_dominated_sort, nsga2, order_crossover
from src.graph import Graph, InvalidGraphError, load_gr, parse_gr
from src.initialization import min_degree_order, min_fill_order, random_permutation
from src.local_search import heuristic_sampling, hill_climbing
from src.multiobjective import Archive, best_subset, dominates, hypervolume, nondominated
from src.neighborhood import bottleneck, bottleneck_positions, insert, mutate_t, random_neighbor, reverse, swap
from src.objective import BudgetExhausted, Evaluator
from src.simulated_annealing import simulated_annealing
from src.solution import InvalidSolutionError, Solution, chromosome_errors
from src.torso_evaluator import Profile, eliminate, fitness
from src import validation as V

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "instances"
README_EXAMPLE = "0 1\n0 2\n1 6\n2 8\n3 8\n3 9\n4 5\n4 6\n4 7\n"
EX = parse_gr(README_EXAMPLE)
EASY = load_gr(DATA / "easy.gr")


def random_graph(n, extra, rng):
    extra = min(extra, n * (n - 1) // 2 - (n - 1))  # cannot exceed the complete graph
    edges = {(rng.randrange(i), i) for i in range(1, n)}
    while len(edges) < n - 1 + extra:
        u, v = rng.sample(range(n), 2)
        if (u, v) not in edges and (v, u) not in edges:
            edges.add((u, v))
    return Graph(n, tuple(sorted(edges)))


# ------------------------------------------------------------------ graph
def test_official_instances_load_with_documented_sizes():
    sizes = {name: (g.n, g.m) for name in ("easy", "medium", "hard") for g in [load_gr(DATA / f"{name}.gr")]}
    assert sizes == {"easy": (1357, 2280), "medium": (1399, 13799), "hard": (2426, 253895)}


@pytest.mark.parametrize("text,fragment", [
    ("0 1\n1 1\n", "self-loop"),
    ("0 1\n1 0\n", "repeated edge"),
    ("0 1\n1 x\n", "expected two integers"),
    ("0 1 2\n", "expected two integers"),
    ("0 1\n3 4\n", "not consecutive"),
    ("0 1\n2 3\n", "not connected"),
    ("", "no edges"),
])
def test_invalid_graphs_are_rejected(text, fragment):
    with pytest.raises(InvalidGraphError) as exc:
        parse_gr(text)
    assert any(fragment in e for e in exc.value.errors), exc.value.errors


def test_wrong_extension(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("0 1\n", encoding="utf-8")
    with pytest.raises(InvalidGraphError):
        load_gr(p)


def test_adjacency_and_masks():
    assert EX.n == 10 and EX.m == 9
    assert EX.adjacency[4] == {5, 6, 7} and EX.masks[4] == (1 << 5) | (1 << 6) | (1 << 7)


# ------------------------------------------------------------------ decision vector
def test_chromosome_roundtrip_and_torso():
    s = Solution.from_chromosome([0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 6], 10)
    assert s.t == 6 and s.torso_size == 4 and s.torso == (6, 8, 9, 7)
    assert s.chromosome() == [0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 6]


@pytest.mark.parametrize("x,fragment", [
    ([0, 0, 2, 1], "not a permutation"),
    ([0, 1, 5, 1], "not a permutation"),
    ([0, 1, 2, 3], "outside 0..2"),
    ([0, 1, 2, -1], "outside 0..2"),
    ([0, 1, 2], "n + 1 = 4 entries"),
])
def test_invalid_chromosomes(x, fragment):
    assert any(fragment in e for e in chromosome_errors(x, 3))
    with pytest.raises(InvalidSolutionError):
        Solution.from_chromosome(x, 3)


# ------------------------------------------------------------------ elimination / objectives
def test_readme_example_size_4_width_2():
    x = [0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 6]
    assert fitness(EX, x) == [2, 6]
    assert V.width(EX, x[:-1], 6) == 2


def test_hand_computed_path_and_star():
    path = parse_gr("0 1\n1 2\n2 3\n")
    # eliminating the middle vertex 1 first connects 0 and 2
    assert eliminate(path, [1, 0, 2, 3]).degrees == (2, 1, 1, 0)
    star = parse_gr("0 1\n0 2\n0 3\n")
    # centre first: its 3 neighbours become a triangle
    assert eliminate(star, [0, 1, 2, 3]).degrees == (3, 2, 1, 0)
    assert eliminate(star, [1, 2, 3, 0]).degrees == (1, 1, 1, 0)


def test_profile_widths_are_suffix_maxima():
    prof = Profile((3, 1, 2, 2, 0, 1, 0), aborted=False)
    assert prof.widths() == [3, 2, 2, 2, 1, 1, 0]
    assert prof.front() == [(3, 0), (2, 1), (1, 4), (0, 6)]
    assert [prof.width(t) for t in range(7)] == prof.widths()


def test_abort_above_cap_applies_to_every_threshold():
    star = parse_gr("\n".join(f"0 {i}" for i in range(1, 8)))
    prof = eliminate(star, list(range(8)), max_tw=5)  # centre has degree 7 > 5
    assert prof.aborted and prof.widths() == [6] * 8
    assert fitness(star, list(range(8)) + [7], max_tw=5) == [6, 7]
    assert V.width(star, list(range(8)), 7, max_tw=5) == 6


def test_repeated_entries_follow_official_rule():
    assert fitness(EX, [0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 3]) == [501, 10]


@pytest.mark.parametrize("seed", range(30))
def test_evaluator_equals_independent_validator(seed):
    rng = random.Random(seed)
    g = random_graph(rng.randint(4, 40), rng.randint(0, 60), rng)
    perm = random_permutation(g, rng)
    assert list(eliminate(g, perm).degrees) == V.out_degrees(g, perm)


def test_evaluator_equals_validator_on_official_easy():
    rng = random.Random(7)
    for perm in (min_degree_order(EASY, rng), random_permutation(EASY, rng)):
        assert list(eliminate(EASY, perm).degrees) == V.out_degrees(EASY, perm)


sys.path.insert(0, str(ROOT / "reference"))


def test_matches_unmodified_official_evaluator(tmp_path):
    """Skipped when torch is not installed (needed only for this cross-check)."""
    pytest.importorskip("numpy")
    pytest.importorskip("torch", reason="torch is needed only for the official cross-check")
    from official_harness import official_udp
    from src.graph import write_gr

    rng = random.Random(11)
    checked = 0
    for k in range(8):
        g = EX if k == 0 else random_graph(rng.randint(5, 25), rng.randint(0, 40), rng)
        p = tmp_path / f"g{k}.gr"
        write_gr(g, p)
        udp = official_udp(p)
        for _ in range(6):
            perm = random_permutation(g, rng)
            x = perm + [rng.randrange(g.n)]
            assert [int(v) for v in udp.fitness(x)] == fitness(g, x)
            checked += 1
        dup = list(range(g.n))
        dup[-1] = dup[0]
        assert [int(v) for v in udp.fitness(dup + [0])] == fitness(g, dup + [0])
    assert checked == 48


# ------------------------------------------------------------------ Pareto tools
def test_dominance():
    assert dominates((1, 1), (1, 2)) and dominates((0, 5), (1, 5))
    assert not dominates((1, 1), (1, 1)) and not dominates((1, 3), (2, 2))


def test_nondominated_filter():
    pts = [(3, 0), (2, 5), (2, 7), (1, 8), (4, 0), (1, 8), (0, 9), (2, 4)]
    assert nondominated(pts) == [(0, 9), (1, 8), (2, 4), (3, 0)]


def test_hypervolume_hand_computed():
    # ref (10,10); points (2,6),(5,1): area = (5-2)*(10-6) + (10-5)*(10-1) = 12 + 45
    assert hypervolume([(2, 6), (5, 1)], (10, 10)) == 57
    assert hypervolume([(2, 6), (5, 1), (6, 6)], (10, 10)) == 57  # dominated point adds nothing
    assert hypervolume([], (10, 10)) == 0


def test_best_subset_is_optimal_by_brute_force():
    from itertools import combinations
    rng = random.Random(3)
    for _ in range(20):
        pts = nondominated([(rng.randrange(30), rng.randrange(30)) for _ in range(12)])
        k = rng.randint(1, 4)
        best = max((hypervolume(c, (30, 30)) for r in range(1, k + 1) for c in combinations(pts, r)), default=0)
        assert hypervolume(best_subset(pts, k, (30, 30)), (30, 30)) == best
        assert len(best_subset(pts, k, (30, 30))) <= k


def test_archive_keeps_only_nondominated_points():
    a = Archive(10)
    assert a.add((3, 2), [0])
    assert not a.add((3, 5), [1])          # dominated
    assert a.add((2, 2), [2])              # dominates (3, 2)
    assert a.points() == [(2, 2)]
    a.add((5, 0), [3])
    assert a.points() == [(2, 2), (5, 0)] and a.solutions() == [[2, 2], [3, 0]]


# ------------------------------------------------------------------ operators
OPS = [swap, insert, reverse]


@pytest.mark.parametrize("op", OPS)
def test_operators_keep_permutations(op):
    rng = random.Random(0)
    p = list(range(50))
    for _ in range(200):
        q = op(p, rng)
        assert sorted(q) == list(range(50)) and len(q) == 50
        p = q if rng.random() < 0.5 else p


def test_insert_and_swap_exact():
    rng = random.Random(0)
    assert swap([0, 1, 2, 3], rng, 0, 3) == [3, 1, 2, 0]
    assert insert([0, 1, 2, 3], rng, 3, 0) == [3, 0, 1, 2]


def test_bottleneck_moves_a_profile_step_earlier():
    rng = random.Random(1)
    perm = min_degree_order(EASY, rng)
    prof = eliminate(EASY, perm)
    steps = bottleneck_positions(prof)
    assert steps and all(prof.degrees[s] == prof.widths()[s] for s in steps)
    for _ in range(20):
        q = bottleneck(perm, rng, prof)
        assert sorted(q) == sorted(perm)
        moved = [i for i in range(len(perm)) if q[i] != perm[i]]
        if moved:
            v = q[moved[0]]
            assert perm.index(v) in steps and q.index(v) < perm.index(v)


def test_random_neighbor_and_t_mutation_are_valid():
    rng = random.Random(2)
    p = list(range(30))
    for _ in range(100):
        q, name = random_neighbor(p, rng)
        assert sorted(q) == p and name in ("swap", "insert", "reverse", "bottleneck")
        assert 0 <= mutate_t(rng.randrange(30), 30, rng) <= 29


def test_order_crossover_gives_permutations():
    rng = random.Random(4)
    for _ in range(100):
        a, b = rng.sample(range(40), 40), rng.sample(range(40), 40)
        c = order_crossover(a, b, rng)
        assert sorted(c) == list(range(40))


# ------------------------------------------------------------------ initial solutions
@pytest.mark.parametrize("init", [random_permutation, min_degree_order, min_fill_order])
def test_initial_solutions_are_permutations(init):
    p = init(EASY, random.Random(0))
    assert sorted(p) == list(range(EASY.n))


def test_min_degree_starts_valid_on_medium():
    g = load_gr(DATA / "medium.gr")
    prof = eliminate(g, min_degree_order(g, random.Random(0)))
    assert not prof.aborted and prof.width(0) <= 500
    assert eliminate(g, random_permutation(g, random.Random(0))).aborted


# ------------------------------------------------------------------ budget / algorithms
def test_budget_is_enforced():
    ev = Evaluator(EX, budget=3)
    for _ in range(3):
        ev.evaluate(list(range(10)))
    with pytest.raises(BudgetExhausted):
        ev.evaluate(list(range(10)))
    assert ev.evaluations == 3


SMALL = random_graph(40, 50, random.Random(5))
ALGOS = {
    "HC": lambda seed: hill_climbing(SMALL, min_degree_order, seed, 300, patience=50),
    "RRHC": lambda seed: hill_climbing(SMALL, min_degree_order, seed, 300, patience=50, restarts=True),
    "SA": lambda seed: simulated_annealing(SMALL, min_degree_order, seed, 300),
    "NSGA-II": lambda seed: nsga2(SMALL, min_degree_order, seed, 300, pop_size=12),
    "MD-sampling": lambda seed: heuristic_sampling(SMALL, min_degree_order, seed, 300),
}


@pytest.mark.parametrize("name", list(ALGOS))
def test_algorithms_respect_budget_and_return_valid_fronts(name):
    res = ALGOS[name](0)
    assert res.evaluations <= 300
    if name != "HC":
        assert res.evaluations == 300 and res.stopped_by == "budget"
    pts = res.archive.points()
    assert pts == nondominated(pts)
    assert V.validate_front(SMALL, res.archive.solutions(), pts) == []
    assert res.hv >= res.initial_hv > 0


@pytest.mark.parametrize("name", list(ALGOS))
def test_same_seed_same_result(name):
    a, b = ALGOS[name](3), ALGOS[name](3)
    assert a.archive.points() == b.archive.points() and a.evaluations == b.evaluations


def test_hc_stops_at_patience_before_budget():
    res = hill_climbing(SMALL, min_degree_order, 0, 100_000, patience=20)
    assert res.stopped_by == "patience" and res.evaluations < 100_000


def test_nsga2_sorting_and_crowding():
    pop = [Individual([0], 0, f) for f in [(1, 5), (2, 2), (3, 1), (2, 6), (4, 4)]]
    fronts = fast_non_dominated_sort(pop)
    assert sorted(p.f for p in fronts[0]) == [(1, 5), (2, 2), (3, 1)]
    assert sorted(p.f for p in fronts[1]) == [(2, 6), (4, 4)]
    crowding_distance(fronts[0])
    by_f = {p.f: p.crowd for p in fronts[0]}
    assert by_f[(1, 5)] == by_f[(3, 1)] == float("inf") and 0 < by_f[(2, 2)] < float("inf")


def test_validator_rejects_wrong_claims_and_dominated_sets():
    x = [0, 1, 2, 4, 5, 3, 6, 8, 9, 7, 6]
    assert V.validate_solution(EX, x, (2, 6)) == []
    assert any("recomputed" in e for e in V.validate_solution(EX, x, (1, 6)))
    errs = V.validate_front(EX, [x, x[:-1] + [7]], [(2, 6), (2, 7)])
    assert any("dominated" in e for e in errs)


def test_official_score_sign():
    assert V.official_score([(2, 6), (5, 1)], 10) == -57
