"""Writing generated LaTeX with its data, and the round-trip check (gate 7 of the pipeline).

:func:`write` renders a generator (a module or object with ``FILE`` and ``render(cells)``) on
its data, refuses output with digits that did not come through :class:`~.cells.Cells`, and
writes ``FILE.tex`` and ``FILE.json`` atomically. :func:`check` reads both files back and
confirms

1. rendering the stored data again gives the stored ``.tex`` byte for byte;
2. the template has no digits outside the recorded cells, apart from LaTeX structure
   (``\\multicolumn{3}``, ``\\cmidrule(lr){2-4}``, column specifications, labels);
3. every recorded number is its value formatted again, and parses back to within half a
   unit of its last written digit of that value.

So every number in the article's tables and macros is a rounded value of the stored data,
and the data is what the generator computed.
"""
from __future__ import annotations

import os
import re
from decimal import Decimal
from pathlib import Path

from . import fmt
from .cells import Cells, Record, dumps, loads

_STRUCTURE = [r"\\multicolumn\{\d+\}", r"\\multirow\{\d+\}", r"\\cmidrule(\([lr]+\))?\{\d+-\d+\}", r"\\begin\{tabular\*?\}\{(?:[^{}]|\{[^{}]*\})*\}",
              r"\\begin\{table\*?\}\[[^\]]*\]", r"\\label\{[^{}]*\}", r"\\ref\{[^{}]*\}", r"\\cite[pt]?\{[^{}]*\}",
              r"\\\\\[\d+pt\]", r"⟦\d+⟧"]


class RoundTripError(ValueError):
    pass


def stray_digits(template: str) -> list[str]:
    """Snippets of ``template`` with digits outside cells and LaTeX structure."""
    text = "\n".join(ln for ln in template.splitlines() if not ln.lstrip().startswith("%"))
    for pat in _STRUCTURE:
        text = re.sub(pat, " ", text)
    return [text[max(0, m.start() - 20):m.end() + 20].replace("\n", " ") for m in re.finditer(r"\d+", text)]


def _half_unit(text: str) -> Decimal:
    s = text.replace(fmt.THOUSANDS, "").replace("$", "").replace(" ", "")
    unit = Decimal(1).scaleb(-fmt.places_of(text))
    m = re.search(r"\\times10\^\{(-?\d+)\}", s)
    if m:
        unit = unit.scaleb(int(m.group(1)))
    if s.endswith(r"\%"):
        unit = unit / 100
    return unit / 2


def check_record(rec: Record) -> str | None:
    """None if the record is consistent, otherwise a description of the problem."""
    if rec.kind in ("literal", "missing"):
        return None
    options = {k: v for k, v in rec.options.items() if k != "prefix"}
    prefix = rec.options.get("prefix", "")
    again = prefix + fmt.FORMATS[rec.kind](rec.value, **options)
    if again != rec.text:
        return f"{rec.path}: {rec.text!r} is not the value formatted again ({again!r})"
    body = rec.text[len(prefix):]
    scale = fmt.SCALE.get(rec.kind, 1)
    if abs(fmt.parse(body) / scale - fmt.to_decimal(rec.value)) > _half_unit(body) / scale:
        return f"{rec.path}: {rec.text!r} is not {rec.value!r} rounded"
    return None


def render(gen, data: dict) -> tuple[str, list[Record], str]:
    """(LaTeX, records, template) of ``gen`` on ``data``."""
    cells = Cells(data)
    tex = gen.render(cells)
    tcells = Cells(data, template=True)
    template = gen.render(tcells)
    return tex, cells.records, template


def problems(gen, data: dict) -> list[str]:
    tex, records, template = render(gen, data)
    out = [f"digits outside cells: ...{s}..." for s in stray_digits(template)]
    out += [p for p in (check_record(r) for r in records) if p]
    return out


def _atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write(gen, data: dict, out_dir: str | os.PathLike) -> tuple[Path, Path]:
    """Write ``FILE.tex`` and ``FILE.json`` of ``gen`` into ``out_dir``."""
    found = problems(gen, data)
    if found:
        raise RoundTripError(f"{gen.FILE}: " + "; ".join(found[:5]))
    # the stored data must render to the same text after a JSON round trip
    stored = dumps(data)
    tex, _, _ = render(gen, loads(stored))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _atomic(out / f"{gen.FILE}.json", stored)
    _atomic(out / f"{gen.FILE}.tex", tex)
    return out / f"{gen.FILE}.tex", out / f"{gen.FILE}.json"


def check(gen, out_dir: str | os.PathLike) -> list[str]:
    """Problems of the stored ``FILE.tex`` against ``FILE.json`` (empty list: round trip passes)."""
    out = Path(out_dir)
    data = loads((out / f"{gen.FILE}.json").read_text(encoding="utf-8"))
    tex = (out / f"{gen.FILE}.tex").read_text(encoding="utf-8")
    found = problems(gen, data)
    if render(gen, data)[0] != tex:
        found.insert(0, f"{gen.FILE}.tex differs from its data rendered again")
    return found
