"""The official decision vector  x = [p_1, ..., p_n, t].

  * p is a permutation of the vertex set {0, ..., n-1} (hard constraint)
  * t is an integer threshold in {0, ..., n-1}           (hard constraint)
  * the torso is the last n - t vertices of p (size n - t)

The official fitness only checks for repeated entries. It does not check the
length, the value range or the bounds of t (those are left to pygmo's bounds).
Here every one of these conditions is a hard constraint: a vector that violates
one of them is never reported as a solution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


class InvalidSolutionError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid decision vector:\n  - " + "\n  - ".join(errors))


def chromosome_errors(x: Sequence[int], n: int) -> list[str]:
    """All hard-constraint violations of a decision vector (empty = feasible)."""
    errors: list[str] = []
    if len(x) != n + 1:
        return [f"decision vector must have n + 1 = {n + 1} entries, got {len(x)}"]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in x):
        return ["all entries must be integers"]
    perm, t = list(x[:-1]), x[-1]
    if sorted(perm) != list(range(n)):
        dup = len(perm) - len(set(perm))
        out = [v for v in perm if not 0 <= v < n]
        errors.append(f"first n entries are not a permutation of 0..{n - 1} "
                      f"({dup} repeated, {len(out)} out of range)")
    if not 0 <= t <= n - 1:
        errors.append(f"threshold t = {t} is outside 0..{n - 1}")
    return errors


@dataclass(frozen=True)
class Solution:
    perm: tuple[int, ...]
    t: int

    @classmethod
    def from_chromosome(cls, x: Sequence[int], n: int) -> "Solution":
        x = [int(v) for v in x]
        errors = chromosome_errors(x, n)
        if errors:
            raise InvalidSolutionError(errors)
        return cls(tuple(x[:-1]), x[-1])

    def chromosome(self) -> list[int]:
        return [*self.perm, self.t]

    @property
    def n(self) -> int:
        return len(self.perm)

    @property
    def torso_size(self) -> int:
        return self.n - self.t

    @property
    def torso(self) -> tuple[int, ...]:
        return self.perm[self.t:]
