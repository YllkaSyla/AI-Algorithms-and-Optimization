"""Creation and management of SAT variables.

Primary variables  x(i, t)  <=>  guest i sits at table t
    are numbered 1 .. G*T in a fixed block:  x(i, t) = i * T + t + 1.
Auxiliary variables (introduced by cardinality encodings) are allocated by a
PySAT IDPool that starts right after the primary block, so the two ranges can
never collide.
"""
from __future__ import annotations

from pysat.formula import IDPool


class DecodingError(RuntimeError):
    """The model does not place every guest at exactly one table (encoding bug)."""


class Variables:
    def __init__(self, n_guests: int, n_tables: int):
        self.n_guests = n_guests
        self.n_tables = n_tables
        self.num_primary = n_guests * n_tables
        self.pool = IDPool(start_from=self.num_primary + 1)
        self._aux = 0

    def x(self, guest: int, table: int) -> int:
        """Variable id of x(guest, table) (0-based guest and table indices)."""
        if not (0 <= guest < self.n_guests and 0 <= table < self.n_tables):
            raise IndexError(f"x({guest}, {table}) out of range")
        return guest * self.n_tables + table + 1

    def guest_vars(self, guest: int) -> list[int]:
        return [self.x(guest, t) for t in range(self.n_tables)]

    def table_vars(self, table: int, guests: list[int] | None = None) -> list[int]:
        guests = range(self.n_guests) if guests is None else guests
        return [self.x(i, table) for i in guests]

    def new_aux(self) -> int:
        self._aux += 1
        return self.pool.id(("aux", self._aux))

    @property
    def top(self) -> int:
        """Largest variable id in use."""
        return max(self.num_primary, self.pool.top)

    def meaning(self, var: int) -> tuple[int, int] | None:
        """(guest, table) of a primary variable, None for an auxiliary one."""
        if 1 <= var <= self.num_primary:
            return divmod(var - 1, self.n_tables)
        return None

    def decode(self, model: list[int]) -> list[int]:
        """Table index of every guest. Raises DecodingError unless each guest
        has exactly one true x(i, t)."""
        true = {lit for lit in model if lit > 0}
        tables = []
        for i in range(self.n_guests):
            at = [t for t in range(self.n_tables) if self.x(i, t) in true]
            if len(at) != 1:
                raise DecodingError(f"guest index {i} is at tables {at} in the model")
            tables.append(at[0])
        return tables
