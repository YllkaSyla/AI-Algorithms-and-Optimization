"""Undirected graph in the official SpOC-3 `.gr` edge-list format.

Format (official README): one edge "u v" per line, vertices 0..n-1, n-1 is the
largest id that appears, the graph is connected. The official statement calls
it a *simple* edge list, so self-loops and repeated edges are rejected here
(the three official instances contain none). Every problem is reported at once
through InvalidGraphError.

Adjacency is stored twice: as Python sets (readable, used by the validator) and
as integer bitmasks (bit u of masks[v] set <=> {u, v} is an edge), which make
the elimination process in torso_evaluator.py fast.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class InvalidGraphError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid graph:\n  - " + "\n  - ".join(errors))


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple[tuple[int, int], ...]
    name: str = ""

    def __post_init__(self) -> None:
        adj: list[set[int]] = [set() for _ in range(self.n)]
        for u, v in self.edges:
            adj[u].add(v)
            adj[v].add(u)
        object.__setattr__(self, "_adj", tuple(frozenset(a) for a in adj))
        object.__setattr__(self, "_masks", tuple(sum(1 << u for u in a) for a in adj))

    @property
    def m(self) -> int:
        return len(self.edges)

    @property
    def adjacency(self) -> tuple[frozenset[int], ...]:
        return self._adj  # type: ignore[attr-defined]

    @property
    def masks(self) -> tuple[int, ...]:
        return self._masks  # type: ignore[attr-defined]

    def degree(self, v: int) -> int:
        return len(self.adjacency[v])

    def is_connected(self) -> bool:
        if self.n == 0:
            return False
        seen, stack = {0}, [0]
        while stack:
            for u in self.adjacency[stack.pop()]:
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        return len(seen) == self.n


def parse_gr(text: str, name: str = "") -> Graph:
    errors: list[str] = []
    edges: list[tuple[int, int]] = []
    seen: set[frozenset[int]] = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not all(p.lstrip("-").isdigit() for p in parts):
            errors.append(f"line {lineno}: expected two integers 'u v', got {line!r}")
            continue
        u, v = int(parts[0]), int(parts[1])
        if u < 0 or v < 0:
            errors.append(f"line {lineno}: negative vertex id in {line!r}")
            continue
        if u == v:
            errors.append(f"line {lineno}: self-loop on vertex {u}")
            continue
        key = frozenset((u, v))
        if key in seen:
            errors.append(f"line {lineno}: repeated edge {{{u}, {v}}}")
            continue
        seen.add(key)
        edges.append((u, v))
    if not edges and not errors:
        errors.append("the file contains no edges")
    if errors:
        raise InvalidGraphError(errors[:20] + ([f"... {len(errors) - 20} more"] if len(errors) > 20 else []))
    n = max(max(e) for e in edges) + 1
    present = {x for e in edges for x in e}
    if len(present) != n:
        missing = sorted(set(range(n)) - present)
        errors.append(f"vertex ids are not consecutive: {len(missing)} id(s) in 0..{n - 1} never appear, "
                      f"e.g. {missing[:5]}")
    g = Graph(n, tuple(edges), name)
    if not errors and not g.is_connected():
        errors.append("the graph is not connected (the official statement guarantees connectivity)")
    if errors:
        raise InvalidGraphError(errors)
    return g


def load_gr(path: str | Path) -> Graph:
    path = Path(path)
    if path.suffix != ".gr":
        raise InvalidGraphError([f"{path.name}: graph files must have the extension .gr"])
    return parse_gr(path.read_text(encoding="utf-8"), name=path.stem)


def write_gr(g: Graph, path: str | Path) -> None:
    Path(path).write_text("\n".join(f"{u} {v}" for u, v in g.edges) + "\n", encoding="utf-8")
