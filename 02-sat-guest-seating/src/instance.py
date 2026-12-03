"""Problem instance: data model, JSON format and input validation.

JSON format (see data/instances/README.md):
{
  "name": "sample_instance",
  "tables": 10,
  "capacity": 10,
  "max_gender_difference": 3,
  "guests": [{"id": "G001", "name": "Guest 1", "gender": "M"}, ...],
  "incompatible": [["G001", "G017"], ...],
  "together": [["G003", "G004", "G010"], ["G005", "G006"], ...],
  "metadata": {...}            # optional, free form
}

Invalid input (malformed data, unknown ids, guests != tables * capacity, ...)
raises InvalidInstanceError BEFORE any formula is built. A well-formed instance
whose constraints contradict each other is NOT invalid: it is UNSAT, and that
is decided by the SAT solver.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

GENDERS = ("M", "F")


class InvalidInstanceError(ValueError):
    """Raised when the input data is malformed. `errors` lists every problem."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid instance:\n  - " + "\n  - ".join(errors))


@dataclass(frozen=True)
class Guest:
    id: str
    gender: str
    name: str = ""


@dataclass(frozen=True)
class Instance:
    tables: int
    capacity: int
    guests: tuple[Guest, ...]
    incompatible: tuple[tuple[str, str], ...] = ()
    together: tuple[tuple[str, ...], ...] = ()
    max_gender_difference: int = 3
    name: str = ""
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    # ------------------------------------------------------------ derived data
    @property
    def n_guests(self) -> int:
        return len(self.guests)

    @property
    def index(self) -> dict[str, int]:
        """Guest id -> 0-based guest index."""
        return {g.id: i for i, g in enumerate(self.guests)}

    def males(self) -> list[int]:
        return [i for i, g in enumerate(self.guests) if g.gender == "M"]

    def gender_bounds(self) -> tuple[int, int]:
        """Allowed number of men per table.

        With M + F = c and |M - F| <= d:  M in [ceil((c - d) / 2), floor((c + d) / 2)].
        For c = 10, d = 3 this gives [4, 6] (and therefore 4..6 women as well).
        The interval may be empty (e.g. c = 3, d = 0); that is UNSAT, not invalid.
        """
        c, d = self.capacity, self.max_gender_difference
        return max(0, math.ceil((c - d) / 2)), min(c, (c + d) // 2)

    # ------------------------------------------------------------ JSON
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "tables": self.tables,
            "capacity": self.capacity,
            "max_gender_difference": self.max_gender_difference,
            "guests": [{"id": g.id, "name": g.name, "gender": g.gender} for g in self.guests],
            "incompatible": [list(p) for p in self.incompatible],
            "together": [list(grp) for grp in self.together],
        }
        if self.metadata:
            out["metadata"] = self.metadata
        return out


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def from_dict(data: Any) -> Instance:
    """Build and validate an instance. Collects ALL problems before raising."""
    errors: list[str] = []
    if not isinstance(data, dict):
        raise InvalidInstanceError(["top-level JSON value must be an object"])

    for key in ("tables", "capacity", "guests"):
        if key not in data:
            errors.append(f"missing required field '{key}'")
    tables, capacity = data.get("tables"), data.get("capacity")
    if "tables" in data and (not _is_int(tables) or tables < 1):
        errors.append(f"'tables' must be a positive integer, got {tables!r}")
    if "capacity" in data and (not _is_int(capacity) or capacity < 1):
        errors.append(f"'capacity' must be a positive integer, got {capacity!r}")
    diff = data.get("max_gender_difference", 3)
    if not _is_int(diff) or diff < 0:
        errors.append(f"'max_gender_difference' must be a non-negative integer, got {diff!r}")

    guests: list[Guest] = []
    raw_guests = data.get("guests", [])
    if not isinstance(raw_guests, list) or (not raw_guests and "guests" in data):
        errors.append("'guests' must be a non-empty list")
        raw_guests = []
    seen: set[str] = set()
    for pos, g in enumerate(raw_guests):
        if not isinstance(g, dict):
            errors.append(f"guest #{pos} must be an object")
            continue
        gid, gender = g.get("id"), g.get("gender")
        if not isinstance(gid, str) or not gid.strip():
            errors.append(f"guest #{pos} has no valid 'id'")
            continue
        if gid in seen:
            errors.append(f"duplicate guest id '{gid}'")
        seen.add(gid)
        if gender not in GENDERS:
            errors.append(f"guest '{gid}' has gender {gender!r}; allowed values are 'M' and 'F'")
        guests.append(Guest(gid, gender if gender in GENDERS else "?", str(g.get("name", ""))))

    if _is_int(tables) and _is_int(capacity) and tables > 0 and capacity > 0 and raw_guests:
        if len(raw_guests) != tables * capacity:
            errors.append(
                f"{len(raw_guests)} guests cannot fill {tables} tables x {capacity} seats "
                f"= {tables * capacity} seats exactly; every table must have exactly "
                f"{capacity} guests, so the number of guests must equal tables * capacity")

    def check_ids(ids: Any, what: str, pos: int) -> list[str] | None:
        if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
            errors.append(f"{what} #{pos} must be a list of guest ids")
            return None
        unknown = [x for x in ids if x not in seen]
        if unknown:
            errors.append(f"{what} #{pos} refers to unknown guest(s) {unknown}")
            return None
        if len(set(ids)) != len(ids):
            errors.append(f"{what} #{pos} lists the same guest more than once: {ids}")
            return None
        return ids

    incompatible: list[tuple[str, str]] = []
    pair_set: set[frozenset] = set()
    raw_inc = data.get("incompatible", [])
    if not isinstance(raw_inc, list):
        errors.append("'incompatible' must be a list of pairs")
        raw_inc = []
    for pos, pair in enumerate(raw_inc):
        ids = check_ids(pair, "incompatible pair", pos)
        if ids is None:
            continue
        if len(ids) != 2:
            errors.append(f"incompatible pair #{pos} must contain exactly 2 guests, got {len(ids)}")
            continue
        key = frozenset(ids)
        if key not in pair_set:  # duplicates are harmless and merged
            pair_set.add(key)
            incompatible.append((ids[0], ids[1]))

    together: list[tuple[str, ...]] = []
    raw_tog = data.get("together", [])
    if not isinstance(raw_tog, list):
        errors.append("'together' must be a list of groups")
        raw_tog = []
    for pos, grp in enumerate(raw_tog):
        ids = check_ids(grp, "together group", pos)
        if ids is None:
            continue
        if len(ids) < 2:
            errors.append(f"together group #{pos} must contain at least 2 guests")
            continue
        together.append(tuple(ids))

    if errors:
        raise InvalidInstanceError(errors)
    meta = data.get("metadata", {})
    return Instance(
        tables=tables, capacity=capacity, guests=tuple(guests),
        incompatible=tuple(incompatible), together=tuple(together),
        max_gender_difference=diff, name=str(data.get("name", "")),
        metadata=meta if isinstance(meta, dict) else {},
    )


def load_instance(path: str | Path) -> Instance:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidInstanceError([f"{path.name} is not valid JSON: {exc}"]) from exc
    inst = from_dict(data)
    return inst if inst.name else replace(inst, name=path.stem)


def save_instance(inst: Instance, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inst.to_dict(), indent=2) + "\n", encoding="utf-8")
