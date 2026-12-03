"""Running the SAT solver and turning its answer into a seating.

Statuses
    SAT      the solver found a model; it is decoded and then checked by the
             independent validator (validation.py)
    UNSAT    the solver proved that no assignment satisfies the formula
    TIMEOUT  the time limit expired first - this is NOT a proof of anything and
             must never be reported as UNSAT

Time limits use PySAT's `solve_limited` + `interrupt`. Some solvers ignore the
interrupt (CaDiCaL in the PySAT build used here did, in a test on a hard
pigeonhole formula), so a time limit is only accepted for solvers that honour it.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from pysat.solvers import Solver

from .cnf_encoding import encode
from .constraints import build_constraints, obvious_conflicts
from .instance import Instance
from .validation import validate

SAT, UNSAT, TIMEOUT = "SAT", "UNSAT", "TIMEOUT"
DEFAULT_SOLVER = "glucose4"
INTERRUPTIBLE = {"glucose3", "glucose4", "glucose42", "minisat22", "minisat-gh",
                 "maplechrono", "maplecm", "maplesat", "mergesat3"}


@dataclass
class SolveOutcome:
    status: str
    model: Optional[list[int]]
    time_s: float


def run_solver(clauses: list[list[int]], solver: str = DEFAULT_SOLVER,
               time_limit: Optional[float] = None) -> SolveOutcome:
    if time_limit is not None and solver not in INTERRUPTIBLE:
        raise ValueError(f"solver {solver!r} cannot be interrupted; use one of "
                         f"{sorted(INTERRUPTIBLE)} with a time limit")
    t0 = time.perf_counter()
    with Solver(name=solver, bootstrap_with=clauses) as s:
        if time_limit is None:
            answer = s.solve()
        else:
            timer = threading.Timer(time_limit, s.interrupt)
            timer.start()
            try:
                answer = s.solve_limited(expect_interrupt=True)
            finally:
                timer.cancel()
        model = s.get_model() if answer is True else None
    elapsed = time.perf_counter() - t0
    status = SAT if answer is True else UNSAT if answer is False else TIMEOUT
    return SolveOutcome(status, model, elapsed)


@dataclass
class SeatingResult:
    instance: str
    status: str
    assignment: dict[str, int]          # guest id -> table number (1-based); empty unless SAT
    num_vars: int
    num_clauses: int
    build_time_s: float                 # constraints + CNF encoding
    solve_time_s: float                 # loading the clauses + solving
    encoding: str
    solver: str
    symmetry_breaking: bool
    implied: bool = True
    clauses_by_kind: dict = field(default_factory=dict)
    aux_by_kind: dict = field(default_factory=dict)
    validation_errors: list[str] = field(default_factory=list)
    unsat_reasons: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.status == SAT and not self.validation_errors


def solve_instance(inst: Instance, *, encoding: str = "totalizer", symmetry_breaking: bool = False,
                   implied: bool = True, solver: str = DEFAULT_SOLVER,
                   time_limit: Optional[float] = None) -> SeatingResult:
    t0 = time.perf_counter()
    constraints = build_constraints(inst, symmetry_breaking=symmetry_breaking, implied=implied)
    formula = encode(constraints, inst.n_guests, inst.tables, encoding=encoding)
    build = time.perf_counter() - t0

    outcome = run_solver(formula.clauses, solver=solver, time_limit=time_limit)
    result = SeatingResult(
        instance=inst.name, status=outcome.status, assignment={},
        num_vars=formula.num_vars, num_clauses=formula.num_clauses,
        build_time_s=build, solve_time_s=outcome.time_s, encoding=encoding, solver=solver,
        symmetry_breaking=symmetry_breaking,
        implied=implied and encoding == "totalizer",
        clauses_by_kind=dict(formula.clauses_by_kind),
        aux_by_kind=dict(formula.aux_by_kind),
    )
    if outcome.status == SAT:
        tables = formula.variables.decode(outcome.model)
        result.assignment = {g.id: t + 1 for g, t in zip(inst.guests, tables)}
        # SAT is the solver's claim about the formula; validity of the seating
        # is checked separately against the original problem statement.
        result.validation_errors = validate(inst, result.assignment)
    elif outcome.status == UNSAT:
        result.unsat_reasons = obvious_conflicts(inst)
    return result
