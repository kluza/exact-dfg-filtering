"""Trace variants from an XES event log, read as a stream.

Only the activity names matter for the DFG and for the alignments, so the log is reduced to
its trace variants (sequences of ``concept:name`` values) with their counts. The reader
streams the file and clears the document root after every trace, so memory stays bounded
on large logs (BPIC 2018, 2 GB). Nothing is dropped silently: events without
``concept:name``, events removed by the lifecycle filter, empty traces and events outside a
trace are counted in the :class:`XesReport`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

Variants = Counter            # tuple[str, ...] -> number of traces


@dataclass
class XesReport:
    path: str
    traces: int = 0
    events: int = 0                          # events kept in the variants
    events_without_name: int = 0
    events_filtered_lifecycle: int = 0
    empty_traces: int = 0                    # traces with no kept event (not in the variants)
    events_outside_traces: int = 0
    lifecycle_filter: str | None = None
    lifecycle_values: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["lifecycle_values"] = dict(sorted(self.lifecycle_values.items(), key=lambda kv: str(kv[0])))
        return d


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_variants(path: str | os.PathLike, keep_lifecycle: str | None = None) -> tuple[Variants, XesReport]:
    """Variants (``Counter`` of activity tuples) and a report of what was read.

    ``keep_lifecycle`` (e.g. ``"complete"``) keeps only events with that
    ``lifecycle:transition`` (case-insensitive) and events without the attribute. Activity
    names are stripped of surrounding whitespace, as vertex names in the TGF files of [1].
    """
    path = Path(path)
    keep = keep_lifecycle.lower() if keep_lifecycle else None
    report = XesReport(path=str(path), lifecycle_filter=keep)
    variants: Variants = Counter()
    opener = gzip.open if path.suffix == ".gz" else open
    depth_trace = False
    current: list[str] = []
    root = None
    with opener(path, "rb") as fh:
        for event, elem in ET.iterparse(fh, events=("start", "end")):
            tag = _local(elem.tag)
            if event == "start":
                if root is None:
                    root = elem
                if tag == "trace":
                    depth_trace = True
                    current = []
                continue
            if tag == "event":
                name = life = None
                for child in elem:
                    key = child.attrib.get("key")
                    if key == "concept:name":
                        name = child.attrib.get("value", "").strip()
                    elif key == "lifecycle:transition":
                        life = child.attrib.get("value", "").lower()
                report.lifecycle_values[life] += 1
                if not depth_trace:
                    report.events_outside_traces += 1
                elif name is None:
                    report.events_without_name += 1
                elif keep is not None and life is not None and life != keep:
                    report.events_filtered_lifecycle += 1
                else:
                    current.append(name)
                elem.clear()
            elif tag == "trace":
                report.traces += 1
                if current:
                    variants[tuple(current)] += 1
                    report.events += len(current)
                else:
                    report.empty_traces += 1
                depth_trace = False
                current = []
                elem.clear()
                if root is not None:
                    root.clear()
    return variants, report


def variants_hash(variants: Variants) -> str:
    """SHA-256 of the variants and their counts (independent of order)."""
    payload = json.dumps(sorted([list(v), c] for v, c in variants.items()), ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
