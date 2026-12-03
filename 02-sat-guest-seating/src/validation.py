"""Independent validation of a seating.

The checks work directly on the problem statement - guest ids, table numbers,
the raw `together` groups and the rule |M - F| <= d - and share no code with
the SAT encoding (no variables, no clauses, no derived 4..6 bounds).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .instance import Instance


def validate(inst: Instance, assignment: dict[str, int]) -> list[str]:
    """Return the violated conditions (empty list <=> valid seating).

    `assignment` maps every guest id to a table number 1..tables."""
    errors: list[str] = []
    ids = [g.id for g in inst.guests]

    missing = [g for g in ids if g not in assignment]
    if missing:
        errors.append(f"guests without a table: {missing}")
    unknown = sorted(set(assignment) - set(ids))
    if unknown:
        errors.append(f"unknown guests in the seating: {unknown}")
    bad_table = {g: t for g, t in assignment.items()
                 if not isinstance(t, int) or isinstance(t, bool) or not 1 <= t <= inst.tables}
    if bad_table:
        errors.append(f"guests at a non-existent table: {bad_table}")

    seated = {g: t for g, t in assignment.items() if g in set(ids) and g not in bad_table}
    by_table: dict[int, list[str]] = defaultdict(list)
    for g, t in seated.items():
        by_table[t].append(g)

    for t in range(1, inst.tables + 1):
        if len(by_table[t]) != inst.capacity:
            errors.append(f"table {t} has {len(by_table[t])} guests, expected {inst.capacity}")

    for a, b in inst.incompatible:
        if a in seated and b in seated and seated[a] == seated[b]:
            errors.append(f"incompatible guests {a} and {b} share table {seated[a]}")

    for grp in inst.together:
        tables = {seated.get(g) for g in grp}
        if len(tables) != 1:
            errors.append(f"group {list(grp)} is split over tables {sorted(map(str, tables))}")

    gender = {g.id: g.gender for g in inst.guests}
    for t in range(1, inst.tables + 1):
        count = Counter(gender[g] for g in by_table[t])
        if abs(count["M"] - count["F"]) > inst.max_gender_difference:
            errors.append(f"table {t} has {count['M']} men and {count['F']} women "
                          f"(difference > {inst.max_gender_difference})")
    return errors


def is_valid(inst: Instance, assignment: dict[str, int]) -> bool:
    return not validate(inst, assignment)
