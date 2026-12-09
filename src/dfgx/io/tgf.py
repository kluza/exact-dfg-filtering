"""Reading and writing DFGs in the TGF format of Chapela-Campa et al. [1].

File format (``TGFFileReader.kt`` / ``TGFFileWriter.kt`` in [1])::

    <vertex id> <vertex name>
    ...
    #
    <source id> <target id> <weight>
    ...

Reading follows [1]:

* each non-blank line is trimmed; a vertex line is split at the first space, so the name
  keeps inner spaces (and a leading space if the id is followed by two spaces);
* the vertex identity is its name; the numeric id is only a key inside the file;
* after reading, edges are sorted stably by (source name, target name)
  (:func:`dfgx.model.ref1_edge_order`).

It is stricter than [1] where [1] would silently accept bad input: duplicate ids, two ids
with the same name, unknown ids, malformed lines, non-integer or negative weights and an
edge listed twice with different weights are errors. An edge listed twice with the *same*
weight (the TWE files of [1] concatenate two arborescences) is kept once and counted in the
:class:`ReadReport`.

Writing uses one canonical format: vertices sorted by name with ids ``1..n``, edges sorted
by (source name, target name), integer weights, ``\\n`` line ends and a final newline. The
same graph always gives the same bytes, so :func:`model_hash` (SHA-256 of these bytes)
identifies a model independently of how it was produced.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from ..model import DFG, Edge, Vertex, kotlin_string_key, ref1_edge_order

_LINE_BREAK = re.compile(r"\r\n|\r|\n")  # the line terminators of Kotlin's readLines()


class TGFError(ValueError):
    """Malformed or inconsistent TGF content."""


@dataclass(frozen=True)
class ReadReport:
    """What :func:`read_tgf` found besides the graph itself."""

    origin: str
    n_vertex_lines: int
    n_edge_lines: int                                    # edge lines in the file, repeats included
    duplicate_lines: tuple[tuple[str, str, int], ...]    # repeated (u, v, w) lines, one entry per repeat
    self_loops: tuple[tuple[str, str, int], ...]         # (a, a, w), once per distinct loop
    start_names: tuple[str, ...]                         # vertices without incoming edges
    end_names: tuple[str, ...]                           # vertices without outgoing edges

    @property
    def n_duplicate_lines(self) -> int:
        return len(self.duplicate_lines)

    @property
    def n_self_loops(self) -> int:
        return len(self.self_loops)


def _parse_weight(text: str, where: str) -> int:
    try:
        d = Decimal(text)
    except InvalidOperation:
        raise TGFError(f"{where}: weight {text!r} is not a number") from None
    if not d.is_finite() or d != d.to_integral_value():
        raise TGFError(f"{where}: weight {text!r} is not an integer")
    w = int(d)
    if w < 0:
        raise TGFError(f"{where}: weight {text!r} is negative")
    return w


def _scan(text: str, origin: str):
    """Yield ('v', id, name, lineno) and ('e', u_id, v_id, w, lineno) records in file order."""
    state = 0
    for lineno, raw in enumerate(_LINE_BREAK.split(text), start=1):
        line = raw.strip()
        if not line:
            continue
        where = f"{origin}:{lineno}"
        if state == 0:
            if line == "#":
                state = 1
                continue
            vid, sep, name = line.partition(" ")
            if not sep or not name:
                raise TGFError(f"{where}: vertex line without a name: {raw!r}")
            yield ("v", vid, name, lineno)
        else:
            parts = line.split()
            if len(parts) != 3:
                raise TGFError(f"{where}: expected '<source id> <target id> <weight>', got {raw!r}")
            yield ("e", parts[0], parts[1], _parse_weight(parts[2], where), lineno)
    if state == 0:
        raise TGFError(f"{origin}: no '#' line separating vertices from edges")


def _vertices_by_id(records, origin: str) -> dict[str, Vertex]:
    by_id: dict[str, Vertex] = {}
    id_of_name: dict[str, str] = {}
    for rec in records:
        if rec[0] != "v":
            continue
        _, vid, name, lineno = rec
        if vid in by_id:
            raise TGFError(f"{origin}:{lineno}: vertex id {vid!r} defined twice")
        if name in id_of_name:
            raise TGFError(f"{origin}:{lineno}: ids {id_of_name[name]!r} and {vid!r} both name {name!r}")
        by_id[vid] = Vertex(name)
        id_of_name[name] = vid
    return by_id


def parse_tgf_sequence(text: str, origin: str = "<string>") -> list[tuple[str, str, int]]:
    """Edges as ``(source name, target name, weight)`` in file order, repeats included.

    For tests that compare edge lists with the files of [1]; analyses use :func:`parse_tgf`.
    """
    records = list(_scan(text, origin))
    by_id = _vertices_by_id(records, origin)
    out = []
    for rec in records:
        if rec[0] == "e":
            _, u, v, w, lineno = rec
            if u not in by_id or v not in by_id:
                raise TGFError(f"{origin}:{lineno}: unknown vertex id in edge {u} -> {v}")
            out.append((by_id[u].name, by_id[v].name, w))
    return out


def parse_tgf(text: str, origin: str = "<string>") -> tuple[DFG, ReadReport]:
    """Parse TGF text into a :class:`DFG` (edge order as in [1]) and a :class:`ReadReport`."""
    records = list(_scan(text, origin))
    by_id = _vertices_by_id(records, origin)
    vertices = list(by_id.values())                  # [1]: vertexMap.values.toSet(), file order
    edges: list[Edge] = []
    weight_of: dict[tuple[str, str], int] = {}
    duplicates: list[tuple[str, str, int]] = []
    n_edge_lines = 0
    for rec in records:
        if rec[0] != "e":
            continue
        _, u_id, v_id, w, lineno = rec
        n_edge_lines += 1
        if u_id not in by_id or v_id not in by_id:
            raise TGFError(f"{origin}:{lineno}: unknown vertex id in edge {u_id} -> {v_id}")
        u, v = by_id[u_id], by_id[v_id]
        key = (u.name, v.name)
        if key in weight_of:
            if weight_of[key] != w:
                raise TGFError(f"{origin}:{lineno}: edge {u} -> {v} listed with weights "
                               f"{weight_of[key]} and {w}")
            duplicates.append((u.name, v.name, w))
            continue
        weight_of[key] = w
        edges.append(Edge(u, v, w))
    dfg = DFG(vertices, ref1_edge_order(edges))
    report = ReadReport(
        origin=origin,
        n_vertex_lines=len(vertices),
        n_edge_lines=n_edge_lines,
        duplicate_lines=tuple(duplicates),
        self_loops=tuple((e.from_vertex.name, e.to_vertex.name, e.weight) for e in dfg.self_loops()),
        start_names=tuple(v.name for v in dfg.vertices if dfg.in_degree(v) == 0),
        end_names=tuple(v.name for v in dfg.vertices if dfg.out_degree(v) == 0),
    )
    return dfg, report


def _read_text(path: str | os.PathLike) -> str:
    # utf-8-sig: tolerate a byte-order mark; [1] reads files as UTF-8.
    return Path(path).read_text(encoding="utf-8-sig")


def read_tgf(path: str | os.PathLike) -> tuple[DFG, ReadReport]:
    """Read a TGF file of [1] (or one written by :func:`write_tgf`)."""
    return parse_tgf(_read_text(path), origin=str(path))


def read_tgf_sequence(path: str | os.PathLike) -> list[tuple[str, str, int]]:
    """Edges of a TGF file in file order, repeats included (see :func:`parse_tgf_sequence`)."""
    return parse_tgf_sequence(_read_text(path), origin=str(path))


def _check_writable_name(name: str) -> None:
    if name != name.rstrip() or any(c in name for c in "\r\n\x0b\x0c\x85  "):
        raise TGFError(f"vertex name {name!r} cannot be written to TGF and read back unchanged")
    if name.strip() == "#":
        raise TGFError("a vertex cannot be named '#'")


def canonical_tgf(dfg: DFG) -> str:
    """The canonical TGF text of a DFG (see the module docstring).

    Repeated edges are written once only if they are equal; a DFG with two different
    weights on the same pair cannot be written.
    """
    vertices = sorted(dfg.vertices, key=lambda v: kotlin_string_key(v.name))
    vid = {v: i for i, v in enumerate(vertices, start=1)}
    weight: dict[tuple[Vertex, Vertex], int] = {}
    for e in dfg.edges:
        key = (e.from_vertex, e.to_vertex)
        if weight.setdefault(key, e.weight) != e.weight:
            raise TGFError(f"edge {e.from_vertex} -> {e.to_vertex} has two weights")
    lines = []
    for v in vertices:
        _check_writable_name(v.name)
        lines.append(f"{vid[v]} {v.name}")
    lines.append("#")
    for (u, v), w in sorted(weight.items(), key=lambda kv: (vid[kv[0][0]], vid[kv[0][1]])):
        lines.append(f"{vid[u]} {vid[v]} {w}")
    return "\n".join(lines) + "\n"


def model_hash(dfg: DFG) -> str:
    """SHA-256 (hex) of :func:`canonical_tgf` encoded as UTF-8."""
    return hashlib.sha256(canonical_tgf(dfg).encode("utf-8")).hexdigest()


def write_tgf(dfg: DFG, path: str | os.PathLike) -> str:
    """Write the canonical TGF atomically (temporary file + rename); return the model hash."""
    data = canonical_tgf(dfg).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | os.PathLike) -> str:
    """SHA-256 (hex) of a file's bytes, e.g. to pin the input files of [1]."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edge_multiset(edges) -> Counter:
    """``Counter`` of ``(u, v, w)`` tuples; handy for comparing edge lists with repeats."""
    return Counter((e.from_vertex.name, e.to_vertex.name, e.weight) if isinstance(e, Edge) else tuple(e)
                   for e in edges)
