"""Human-readable and JSON presentation of a result."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .instance import Instance
from .solver import SAT, TIMEOUT, UNSAT, SeatingResult


def format_summary(inst: Instance, res: SeatingResult) -> str:
    lines = [
        f"Instance        : {inst.name or '(unnamed)'}",
        f"Guests / tables : {inst.n_guests} guests, {inst.tables} tables x {inst.capacity} seats",
        f"Constraints     : {len(inst.incompatible)} incompatible pairs, {len(inst.together)} together groups, "
        f"|M - F| <= {inst.max_gender_difference}",
        f"Formula         : {res.num_vars} variables, {res.num_clauses} clauses "
        f"(encoding={res.encoding}, implied constraint={'on' if res.implied else 'off'}, "
        f"symmetry breaking={'on' if res.symmetry_breaking else 'off'})",
        f"Times           : build {res.build_time_s * 1000:.1f} ms, solve {res.solve_time_s * 1000:.1f} ms "
        f"(solver={res.solver})",
        f"Result          : {res.status}",
    ]
    if res.status == SAT:
        lines.append("Validation      : " + ("OK - every condition holds" if not res.validation_errors
                                           else "FAILED: " + "; ".join(res.validation_errors)))
    elif res.status == UNSAT:
        lines.append("Meaning         : no seating satisfies all conditions (proved by the solver)")
        for r in res.unsat_reasons:
            lines.append(f"  obvious cause : {r}")
    elif res.status == TIMEOUT:
        lines.append("Meaning         : time limit reached - satisfiability is UNKNOWN")
    return "\n".join(lines)


def format_seating(inst: Instance, res: SeatingResult) -> str:
    if res.status != SAT:
        return ""
    gender = {g.id: g.gender for g in inst.guests}
    names = {g.id: g.name for g in inst.guests}
    by_table: dict[int, list[str]] = defaultdict(list)
    for gid, t in res.assignment.items():
        by_table[t].append(gid)
    out = []
    for t in range(1, inst.tables + 1):
        members = sorted(by_table[t])
        men = sum(gender[g] == "M" for g in members)
        label = ", ".join(f"{g}({gender[g]})" + (f" {names[g]}" if names[g] and names[g] != g else "")
                          for g in members)
        out.append(f"Table {t:>2} [{men}M/{len(members) - men}F]: {label}")
    return "\n".join(out)


def solution_to_dict(inst: Instance, res: SeatingResult) -> dict:
    by_table: dict[int, list[str]] = defaultdict(list)
    for gid, t in res.assignment.items():
        by_table[t].append(gid)
    return {
        "instance": inst.name,
        "status": res.status,
        "valid": res.valid if res.status == SAT else None,
        "validation_errors": res.validation_errors,
        "unsat_reasons": res.unsat_reasons,
        "formula": {"variables": res.num_vars, "clauses": res.num_clauses, "encoding": res.encoding,
                    "symmetry_breaking": res.symmetry_breaking, "clauses_by_kind": res.clauses_by_kind},
        "times_s": {"build": res.build_time_s, "solve": res.solve_time_s},
        "solver": res.solver,
        "tables": {str(t): sorted(by_table[t]) for t in range(1, inst.tables + 1)} if res.status == SAT else {},
        "assignment": res.assignment,
    }


def save_solution(inst: Instance, res: SeatingResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(solution_to_dict(inst, res), indent=2) + "\n", encoding="utf-8")
