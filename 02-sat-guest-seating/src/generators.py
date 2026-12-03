"""Seeded generators of SYNTHETIC instances (demonstration and testing only).

No real guest lists were provided, so every instance here is generated and is
marked as synthetic in its metadata. Instances whose status is known by
construction record it in metadata["expected"]:

  planted          SAT    - a hidden valid seating is drawn first; incompatible
                            pairs are taken only across hidden tables and
                            together-groups only inside hidden tables
  too_many_men     UNSAT  - tables * hi + 1 men (gender bounds cannot hold)
  too_few_men      UNSAT  - tables * lo - 1 men
  oversized_group  UNSAT  - a together-group with capacity + 1 members
  conflicting_group UNSAT - an incompatible pair inside a together-group
  pigeonhole       UNSAT  - tables + 1 mutually incompatible guests
"""
from __future__ import annotations

import random
from itertools import combinations

from .instance import Guest, Instance


def _bounds(capacity: int, diff: int) -> tuple[int, int]:
    return max(0, -(-(capacity - diff) // 2)), min(capacity, (capacity + diff) // 2)


def _hidden_seating(tables: int, capacity: int, diff: int, rng: random.Random):
    """Guests with genders and a hidden valid table for each guest."""
    lo, hi = _bounds(capacity, diff)
    genders, hidden = [], []
    for t in range(tables):
        men = rng.randint(lo, hi)
        cell = ["M"] * men + ["F"] * (capacity - men)
        rng.shuffle(cell)
        genders += cell
        hidden += [t] * capacity
    order = list(range(tables * capacity))
    rng.shuffle(order)  # guest ids do not reveal the hidden tables
    width = len(str(tables * capacity))
    guests = [Guest(f"G{k + 1:0{width}d}", genders[j], f"Guest {k + 1}") for k, j in enumerate(order)]
    hidden_of = {guests[k].id: hidden[j] for k, j in enumerate(order)}
    return guests, hidden_of


def planted(tables: int = 10, capacity: int = 10, n_incompatible: int = 50, n_groups: int = 8,
            seed: int = 0, max_gender_difference: int = 3, group_sizes: tuple[int, int] = (2, 4),
            name: str | None = None) -> Instance:
    rng = random.Random(f"planted|{tables}|{capacity}|{n_incompatible}|{n_groups}|{seed}")
    guests, hidden = _hidden_seating(tables, capacity, max_gender_difference, rng)
    ids = [g.id for g in guests]

    cross = [(a, b) for a, b in combinations(ids, 2) if hidden[a] != hidden[b]]
    if n_incompatible > len(cross):
        raise ValueError(f"at most {len(cross)} cross-table pairs exist")
    incompatible = rng.sample(cross, n_incompatible)

    together, used = [], set()
    by_table = {t: [g for g in ids if hidden[g] == t] for t in range(tables)}
    for _ in range(n_groups):
        t = rng.randrange(tables)
        free = [g for g in by_table[t] if g not in used]
        size = rng.randint(*group_sizes)
        if len(free) < size:
            continue
        grp = rng.sample(free, size)
        used.update(grp)
        together.append(tuple(sorted(grp)))

    return Instance(
        tables=tables, capacity=capacity, guests=tuple(guests), incompatible=tuple(incompatible),
        together=tuple(together), max_gender_difference=max_gender_difference,
        name=name or f"planted_t{tables}_c{capacity}_i{n_incompatible}_g{n_groups}_s{seed}",
        metadata={"synthetic": True, "generator": "planted", "seed": seed, "expected": "SAT",
                  "note": "Synthetic instance generated for testing; not real guest data."},
    )


def _variant(base: Instance, name: str, generator: str, **changes) -> Instance:
    data = dict(base.__dict__)
    data.update(changes)
    data["name"] = name
    data["metadata"] = {**base.metadata, "generator": generator, "expected": "UNSAT"}
    return Instance(**data)


def too_many_men(tables: int = 10, capacity: int = 10, seed: int = 0) -> Instance:
    base = planted(tables, capacity, n_incompatible=0, n_groups=0, seed=seed)
    _, hi = base.gender_bounds()
    target = tables * hi + 1
    guests = [Guest(g.id, "M" if k < target else "F", g.name) for k, g in enumerate(base.guests)]
    return _variant(base, f"too_many_men_t{tables}_c{capacity}_s{seed}", "too_many_men", guests=tuple(guests))


def too_few_men(tables: int = 10, capacity: int = 10, seed: int = 0) -> Instance:
    base = planted(tables, capacity, n_incompatible=0, n_groups=0, seed=seed)
    lo, _ = base.gender_bounds()
    target = tables * lo - 1
    guests = [Guest(g.id, "M" if k < target else "F", g.name) for k, g in enumerate(base.guests)]
    return _variant(base, f"too_few_men_t{tables}_c{capacity}_s{seed}", "too_few_men", guests=tuple(guests))


def oversized_group(tables: int = 10, capacity: int = 10, seed: int = 0) -> Instance:
    base = planted(tables, capacity, n_incompatible=30, n_groups=0, seed=seed)
    rng = random.Random(f"oversized|{seed}")
    grp = tuple(sorted(rng.sample([g.id for g in base.guests], capacity + 1)))
    blocked = {frozenset(p) for p in combinations(grp, 2)}
    inc = tuple(p for p in base.incompatible if frozenset(p) not in blocked)
    return _variant(base, f"oversized_group_t{tables}_c{capacity}_s{seed}", "oversized_group",
                    together=(grp,), incompatible=inc)


def conflicting_group(tables: int = 10, capacity: int = 10, seed: int = 0) -> Instance:
    base = planted(tables, capacity, n_incompatible=30, n_groups=5, seed=seed)
    a, b = base.together[0][:2]
    return _variant(base, f"conflicting_group_t{tables}_c{capacity}_s{seed}", "conflicting_group",
                    incompatible=base.incompatible + ((a, b),))


def pigeonhole(tables: int = 10, capacity: int = 10, seed: int = 0) -> Instance:
    """tables + 1 guests that are pairwise incompatible: by the pigeonhole
    principle two of them must share a table, so the instance is UNSAT."""
    base = planted(tables, capacity, n_incompatible=0, n_groups=0, seed=seed)
    rng = random.Random(f"pigeonhole|{tables}|{seed}")
    clique = rng.sample([g.id for g in base.guests], tables + 1)
    return _variant(base, f"pigeonhole_t{tables}_c{capacity}_s{seed}", "pigeonhole",
                    incompatible=tuple(combinations(clique, 2)))
