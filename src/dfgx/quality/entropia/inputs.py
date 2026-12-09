"""Inputs for Entropia: a variant log in plain XES and a Petri net in PNML with blank silent labels.

* Entropia reads only files ending in ``.xes`` and takes every event's ``concept:name``
  without a lifecycle filter. Its measures are language-based (the log becomes an automaton
  of distinct traces), so one trace per variant gives the same result as the full log.
* jbpt treats a transition as silent only when its label is empty; the ProM/pm4py marks
  (``toolspecific`` with ``activity="$invisible$"`` or ``invisible="true"``) are ignored.
  Without blank labels, silent transitions such as ``|>``, ``[]`` or ``A->B`` become visible
  symbols (:func:`blank_silent_labels` repairs such files, e.g. the published nets of [1]).
* :func:`dfg_pnml` writes the net of a DFG directly, as the same state machine that pm4py's
  ``convert_to_petri_net`` builds: a place per activity plus a start and an end place, a
  transition per edge labelled with its target activity, and a silent transition (empty
  label) from every end activity into the end place. Its language is the language of the
  DFG. Unlike pm4py's output (element order and arc ids depend on the Python run), the file
  is the same for the same DFG. Entropia's measures depend only on the language: on a test
  log this net, pm4py's net and the published net of [1] (both with blank silent labels)
  gave the same precision to 1e-14.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import quoteattr

from ..xes import Variants

TRANSLATION = "dfgx state machine v1 (place per activity, transition per edge, silent end transitions)"


def write_variant_xes(variants: Variants, path: str | os.PathLike) -> Path:
    """One trace per variant (most frequent first, then by activities), ``concept:name`` only."""
    path = Path(path)
    if path.suffix != ".xes":
        raise ValueError("Entropia reads only files ending in .xes")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8" ?>\n<log xes.version="1.0" xmlns="http://www.xes-standard.org/">\n')
        for i, v in enumerate(sorted(variants, key=lambda x: (-variants[x], x))):
            fh.write(f'<trace><string key="concept:name" value="v{i}"/>')
            for a in v:
                fh.write(f'<event><string key="concept:name" value={quoteattr(a)}/></event>')
            fh.write("</trace>\n")
        fh.write("</log>\n")
    tmp.replace(path)
    return path


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def silent_transition_ids(pnml_text: str) -> set[str]:
    ids = set()
    for t in ET.fromstring(pnml_text.encode("utf-8")).iter():
        if _local(t.tag) != "transition":
            continue
        for ts in t:
            if _local(ts.tag) == "toolspecific" and (ts.get("activity") == "$invisible$"
                                                       or ts.get("invisible") == "true"):
                ids.add(t.get("id"))
    return ids


def blank_silent_labels(pnml_text: str) -> tuple[str, int]:
    """The PNML with empty ``<name><text>`` for every silent transition, and their number."""
    silent = silent_transition_ids(pnml_text)
    done: set[str] = set()

    def fix(m: re.Match) -> str:
        block = m.group(0)
        tid = ET.fromstring(re.sub(r'\sxmlns(:\w+)?="[^"]*"', "", block)).get("id")
        if tid in silent:
            block, k = re.subn(r"(<name>\s*<text>).*?(</text>)", r"\1\2", block, count=1, flags=re.S)
            if k or "<text>" not in block:
                done.add(tid)
        return block

    out = re.sub(r"<transition\b.*?</transition>", fix, pnml_text, flags=re.S)
    if done != silent:
        raise RuntimeError(f"could not blank the labels of {sorted(silent - done)}")
    return out, len(done)


def dfg_pnml(model) -> str:
    """PNML text of the state machine of a DFG model (see the module docstring)."""
    from ...soundness import terminals
    from xml.sax.saxutils import escape

    source, sink = terminals(model)
    acts = sorted(v.name for v in model.vertices if v not in (source, sink))
    place = {a: f"p{i}" for i, a in enumerate(acts, start=1)}
    place[source.name], place[sink.name] = "p_start", "p_end"
    edges = sorted({(e.from_vertex.name, e.to_vertex.name) for e in model.edges})   # self-loops included
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<pnml>",
             '  <net id="net" type="http://www.pnml.org/version-2009/grammar/pnmlcoremodel">',
             "    <name><text></text></name>", '    <page id="page">']
    for name, pid in sorted(place.items(), key=lambda kv: kv[1]):
        marking = "<initialMarking><text>1</text></initialMarking>" if name == source.name else ""
        lines.append(f'      <place id="{pid}"><name><text>{escape(name)}</text></name>{marking}</place>')
    arcs = []
    for i, (u, v) in enumerate(edges, start=1):
        if u == source.name and v == sink.name:
            raise ValueError("an edge from the start to the end (empty trace) cannot be written")
        label = "" if v == sink.name else escape(v)
        lines.append(f'      <transition id="t{i}"><name><text>{label}</text></name></transition>')
        arcs += [(place[u], f"t{i}"), (f"t{i}", place[v])]
    for j, (a, b) in enumerate(arcs, start=1):
        lines.append(f'      <arc id="a{j}" source="{a}" target="{b}"/>')
    lines += ["    </page>", "  </net>", "</pnml>", ""]
    return "\n".join(lines)


def write_model_pnml(model, path: str | os.PathLike) -> dict:
    """Write :func:`dfg_pnml` atomically; returns the numbers of places, transitions and silent ones."""
    path = Path(path)
    text = dfg_pnml(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return {"places": text.count("<place "), "transitions": text.count("<transition "),
            "silent": text.count("<text></text></name></transition>")}
