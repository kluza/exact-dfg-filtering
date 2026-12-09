"""Directly-follows graph (DFG) data model.

The model is immutable: a :class:`DFG` holds an insertion-ordered set of vertices and a
tuple of edges, and its adjacency lists are built once. Methods that "change" a graph
return a new one.

Order matters. The heuristics of Chapela-Campa et al. [1] break ties by list order, and
their Kotlin code iterates ``LinkedHashSet`` and ``List`` in insertion order. To reproduce
their models edge by edge, this module never reorders anything on its own:

* vertices keep the order in which they are given (:class:`OrderedSet`);
* edges keep the order in which they are given (no sorting in the constructor).

The only sort that [1] applies is when a TGF file is read; :func:`ref1_edge_order`
implements it and :mod:`dfgx.io.tgf` applies it.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, MutableSet
from dataclasses import dataclass


class OrderedSet(MutableSet):
    """Insertion-ordered set with the semantics of Kotlin's ``LinkedHashSet``.

    Kotlin's ``mutableSetOf()``, ``toSet()``, ``minus``, ``plus`` and ``intersect`` all
    return ``LinkedHashSet``, so their iteration order is the insertion order. Python's
    ``set`` iterates in hash order, which for strings depends on ``PYTHONHASHSEED``.

    * ``a - b`` keeps the order of ``a`` (Kotlin ``Set.minus``);
    * ``a | b`` keeps the order of ``a``, then the new elements of ``b`` (``Set.plus``);
    * ``a & b`` keeps the order of ``a`` (``Iterable.intersect``).

    Equality with any set is order-insensitive.
    """

    __slots__ = ("_d",)

    def __init__(self, iterable: Iterable = ()):
        self._d = dict.fromkeys(iterable)

    def __contains__(self, x) -> bool:
        return x in self._d

    def __iter__(self) -> Iterator:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def add(self, x) -> None:
        self._d[x] = None

    def discard(self, x) -> None:
        self._d.pop(x, None)

    @staticmethod
    def _as_set(other):
        return other if isinstance(other, (set, frozenset, OrderedSet)) else set(other)

    def __and__(self, other) -> OrderedSet:  # keep *self* order (abc.Set would iterate `other`)
        other = self._as_set(other)
        return OrderedSet(x for x in self if x in other)

    def __sub__(self, other) -> OrderedSet:  # keep *self* order
        other = self._as_set(other)
        return OrderedSet(x for x in self if x not in other)

    def __or__(self, other) -> OrderedSet:
        return OrderedSet((*self, *other))

    def intersection(self, other) -> OrderedSet:
        return self & other

    def difference(self, *others) -> OrderedSet:
        r = OrderedSet(self)
        for o in others:
            r -= o
        return r

    def union(self, *others) -> OrderedSet:
        r = OrderedSet(self)
        for o in others:
            r |= o
        return r

    def update(self, *others) -> None:
        for o in others:
            for x in o:
                self.add(x)

    def difference_update(self, *others) -> None:
        for o in others:
            for x in o:
                self.discard(x)

    def issubset(self, other) -> bool:
        return self <= self._as_set(other)

    def issuperset(self, other) -> bool:
        return self >= self._as_set(other)

    def copy(self) -> OrderedSet:
        return OrderedSet(self)

    def __repr__(self) -> str:
        return f"OrderedSet({list(self._d)!r})"


@dataclass(frozen=True, slots=True)
class Vertex:
    """A DFG vertex (an activity or a terminal). Identity is the name, as in [1]."""

    name: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"vertex name must be a non-empty string, got {self.name!r}")

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, slots=True)
class Edge:
    """A weighted directed edge. Two edges are equal when endpoints and weight are equal."""

    from_vertex: Vertex
    to_vertex: Vertex
    weight: int

    def __post_init__(self):
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise TypeError(f"edge weight must be an int, got {self.weight!r}")
        if self.weight < 0:
            raise ValueError(f"edge weight must be non-negative, got {self.weight}")

    @property
    def u(self) -> Vertex:
        return self.from_vertex

    @property
    def v(self) -> Vertex:
        return self.to_vertex

    @property
    def is_self_loop(self) -> bool:
        return self.from_vertex == self.to_vertex

    def reversed(self) -> Edge:
        return Edge(self.to_vertex, self.from_vertex, self.weight)

    def __repr__(self) -> str:
        return f"({self.from_vertex} -> {self.to_vertex}, w={self.weight})"


def kotlin_string_key(s: str) -> bytes:
    """Sort key that orders strings like Kotlin/Java ``String.compareTo``.

    Java compares UTF-16 code units; Python compares code points. The two orders differ
    only for characters outside the Basic Multilingual Plane. Big-endian UTF-16 bytes
    compare exactly like UTF-16 code units.
    """
    return s.encode("utf-16-be")


def ref1_edge_order(edges: Iterable[Edge]) -> list[Edge]:
    """Edges in the order in which [1] holds them after reading a TGF file.

    ``TGFFileReader.kt`` returns ``edges.sortedBy { it.to.id }.sortedBy { it.from.id }``:
    two stable sorts, i.e. a stable sort by (source name, target name) in Kotlin string
    order. Ties (repeated lines) keep their file order.
    """
    return sorted(edges, key=lambda e: (kotlin_string_key(e.from_vertex.name),
                                        kotlin_string_key(e.to_vertex.name)))


class DFG:
    """Directly-follows graph ``(V, E, w)`` with fixed vertex and edge order.

    ``vertices`` is an :class:`OrderedSet`; ``edges`` is a tuple. Every edge endpoint must
    be a vertex. Repeated edges are allowed (some outputs of [1] contain them); use
    :meth:`distinct_edges` to drop repeats.
    """

    __slots__ = ("_vertices", "_edges", "_adj_out", "_adj_in", "_by_name")

    def __init__(self, vertices: Iterable[Vertex], edges: Iterable[Edge]):
        self._vertices = OrderedSet(vertices)
        self._edges = tuple(edges)
        self._by_name = {v.name: v for v in self._vertices}
        if len(self._by_name) != len(self._vertices):  # pragma: no cover - Vertex identity is its name
            raise ValueError("two vertices share a name")
        self._adj_out: dict[Vertex, list[Edge]] = {v: [] for v in self._vertices}
        self._adj_in: dict[Vertex, list[Edge]] = {v: [] for v in self._vertices}
        for e in self._edges:
            if not isinstance(e, Edge):
                raise TypeError(f"not an Edge: {e!r}")
            if e.from_vertex not in self._adj_out or e.to_vertex not in self._adj_in:
                raise ValueError(f"edge {e} has an endpoint that is not a vertex of the DFG")
            self._adj_out[e.from_vertex].append(e)
            self._adj_in[e.to_vertex].append(e)

    # --- construction ---------------------------------------------------------------
    @classmethod
    def from_tuples(cls, edges: Iterable[tuple[str, str, int]],
                    vertices: Iterable[str] | None = None) -> DFG:
        """Build a DFG from ``(source name, target name, weight)`` tuples.

        Vertices are created in the order given in ``vertices``, then in order of first
        appearance in ``edges``. Edge order is kept.
        """
        by_name: dict[str, Vertex] = {}

        def vertex(name: str) -> Vertex:
            if name not in by_name:
                by_name[name] = Vertex(name)
            return by_name[name]

        for name in vertices or ():
            vertex(name)
        edge_list = [Edge(vertex(u), vertex(v), w) for u, v, w in edges]
        return cls(by_name.values(), edge_list)

    def with_edges(self, edges: Iterable[Edge]) -> DFG:
        """A DFG on the same vertices (same order) with the given edges."""
        return DFG(self._vertices, edges)

    # --- read access ----------------------------------------------------------------
    @property
    def vertices(self) -> OrderedSet:
        return self._vertices.copy()

    @property
    def edges(self) -> tuple[Edge, ...]:
        return self._edges

    @property
    def vertex_count(self) -> int:
        return len(self._vertices)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def vertex(self, name: str) -> Vertex:
        """The vertex with the given name (``KeyError`` if there is none)."""
        return self._by_name[name]

    def has_vertex(self, name: str) -> bool:
        return name in self._by_name

    def out_edges(self, v: Vertex) -> tuple[Edge, ...]:
        return tuple(self._adj_out[v])

    def in_edges(self, v: Vertex) -> tuple[Edge, ...]:
        return tuple(self._adj_in[v])

    def out_degree(self, v: Vertex) -> int:
        return len(self._adj_out[v])

    def in_degree(self, v: Vertex) -> int:
        return len(self._adj_in[v])

    def successors(self, v: Vertex) -> OrderedSet:
        return OrderedSet(e.to_vertex for e in self._adj_out[v])

    def predecessors(self, v: Vertex) -> OrderedSet:
        return OrderedSet(e.from_vertex for e in self._adj_in[v])

    def total_weight(self) -> int:
        return sum(e.weight for e in self._edges)

    def self_loops(self) -> tuple[Edge, ...]:
        return tuple(e for e in self._edges if e.is_self_loop)

    def edge_keys(self) -> frozenset[tuple[str, str]]:
        """The set of ``(source name, target name)`` pairs."""
        return frozenset((e.from_vertex.name, e.to_vertex.name) for e in self._edges)

    # --- derived graphs -------------------------------------------------------------
    def without_self_loops(self) -> DFG:
        """Same vertices; self-loops removed, order of the other edges kept (``removeSelfCycles`` in [1])."""
        return self.with_edges(e for e in self._edges if not e.is_self_loop)

    def distinct_edges(self) -> DFG:
        """Same vertices; repeated edges removed, first occurrence kept."""
        return self.with_edges(dict.fromkeys(self._edges))

    def reversed(self) -> DFG:
        """Same vertices; every edge reversed, order kept."""
        return self.with_edges(e.reversed() for e in self._edges)

    def reachable_from(self, start: Vertex) -> OrderedSet:
        """Vertices reachable from ``start`` (breadth-first, in visiting order)."""
        seen = OrderedSet([start])
        queue = deque([start])
        while queue:
            for e in self._adj_out[queue.popleft()]:
                if e.to_vertex not in seen:
                    seen.add(e.to_vertex)
                    queue.append(e.to_vertex)
        return seen

    def co_reachable_to(self, end: Vertex) -> OrderedSet:
        """Vertices from which ``end`` is reachable (backward breadth-first)."""
        seen = OrderedSet([end])
        queue = deque([end])
        while queue:
            for e in self._adj_in[queue.popleft()]:
                if e.from_vertex not in seen:
                    seen.add(e.from_vertex)
                    queue.append(e.from_vertex)
        return seen

    # --- comparison -----------------------------------------------------------------
    def same_graph(self, other: DFG) -> bool:
        """Equal vertex sets and equal edge multisets, ignoring order."""
        from collections import Counter
        return set(self._vertices) == set(other._vertices) and Counter(self._edges) == Counter(other._edges)

    def __repr__(self) -> str:
        return f"DFG(|V|={self.vertex_count}, |E|={self.edge_count}, W={self.total_weight()})"
