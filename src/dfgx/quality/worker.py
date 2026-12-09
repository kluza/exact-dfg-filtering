"""Subprocess entry point of :func:`dfgx.quality.runner.compute_in_subprocess`.

Usage: ``python -m dfgx.quality.worker INPUT.json OUTPUT.json``. The input holds the model
as canonical TGF and the variants as ``[[activities...], count]`` pairs; the output is
the :class:`~dfgx.quality.fitness.Fitness` as JSON.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from ..io.tgf import parse_tgf
from .fitness import alignment_fitness


def main(argv: list[str]) -> int:
    inp, out = Path(argv[0]), Path(argv[1])
    data = json.loads(inp.read_text(encoding="utf-8"))
    model, _ = parse_tgf(data["model_tgf"])
    variants = Counter({tuple(v): int(c) for v, c in data["variants"]})
    result = alignment_fitness(variants, model)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result.as_dict()), encoding="utf-8")
    tmp.replace(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
