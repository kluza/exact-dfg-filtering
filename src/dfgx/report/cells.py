"""Table data, the cells that render it, and the record of every number written.

A table generator has two parts: ``data(...)`` computes every number of the table into a
plain dict (ints, floats, strings, ``None`` and exact fractions), and ``render(cells)``
writes LaTeX taking numbers only through :class:`Cells`. ``Cells`` looks a value up by its
path in the data (``"rows/3/k_min"``), formats it with :mod:`dfgx.report.fmt` and records
(path, value, format, text). Text that contains digits but is not data (a log name such as
``BPIC 2012``, a window such as ``k_min + 5``) goes through :meth:`Cells.lit`, so the
round-trip check can tell that every other digit in the output is data.

The data dict is stored next to the ``.tex`` file as JSON; fractions are written as
``{"fraction": "62/53"}`` and read back exactly, floats with :data:`FLOAT_DIGITS` significant
digits (:func:`dumps`, :func:`loads`). The ``.tex`` file is rendered from the stored data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from . import fmt


def lookup(data: Any, path: str) -> Any:
    """Value at ``path`` ("a/b/3/c"; list indices as integers)."""
    node = data
    for part in path.split("/"):
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict):
            if part not in node:
                raise KeyError(f"{path}: no key {part!r}")
            node = node[part]
        else:
            raise KeyError(f"{path}: cannot descend into {type(node).__name__}")
    return node


@dataclass(frozen=True)
class Record:
    kind: str                       # a key of fmt.FORMATS, "literal" or "missing"
    text: str
    path: str | None = None
    value: Any = None
    options: dict = field(default_factory=dict)


class Cells:
    """Formats values of ``data`` by path and records them (see the module docstring).

    With ``template=True`` every recorded piece is replaced by a marker ``⟦i⟧``; the
    round-trip check uses this to find digits that did not come through ``Cells``.
    """

    def __init__(self, data: dict, template: bool = False):
        self.data = data
        self.template = template
        self.records: list[Record] = []

    def get(self, path: str) -> Any:
        return lookup(self.data, path)

    def _out(self, rec: Record) -> str:
        self.records.append(rec)
        return f"⟦{len(self.records) - 1}⟧" if self.template else rec.text

    def num(self, path: str, kind: str = "decimal", prefix: str = "", **options) -> str:
        """Formatted value at ``path``; ``None`` gives :data:`fmt.MISSING`."""
        value = self.get(path)
        if value is None:
            return self._out(Record("missing", fmt.MISSING, path, None, options))
        text = fmt.FORMATS[kind](value, **options)
        return self._out(Record(kind, prefix + text, path, value, dict(options, prefix=prefix)))

    def lit(self, text: str) -> str:
        """Text that may contain digits but is not data (names, parameters of a method)."""
        return self._out(Record("literal", text))


FLOAT_DIGITS = 10        # significant digits of the floats stored: their last bits differ between machines


def _encode(obj):
    if isinstance(obj, Fraction):
        return {"fraction": f"{obj.numerator}/{obj.denominator}"}
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            raise ValueError("NaN or infinity in table data")
        return float(f"{obj:.{FLOAT_DIGITS}g}")
    return obj


def _decode(obj):
    if isinstance(obj, dict):
        if set(obj) == {"fraction"}:
            return Fraction(obj["fraction"])
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


def dumps(data: dict) -> str:
    return json.dumps(_encode(data), indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def loads(text: str) -> dict:
    return _decode(json.loads(text))
