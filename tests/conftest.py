import os
import shutil
import subprocess
from pathlib import Path

import pytest

from dfgx.io.tgf import parse_tgf
from dfgx.pipeline.config import event_logs_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = event_logs_dir(REPO_ROOT)            # data/event_logs or $DFGX_EVENT_LOGS
ILLUSTRATIVE = REPO_ROOT / "tests" / "data" / "illustrative_example"
LATEX_PACKAGES = ("booktabs", "multirow", "graphicx", "amsmath", "amssymb", "geometry")

# A small DFG for the exact models: 6 vertices, 7 edges, W = 26; k_min = 5 with W* = 20, two
# optima at k = 6 (W* = 23) and one at k = 7 (the full DFG).
SMALL_DFG_TGF = "0 source\n1 A\n2 B\n3 C\n4 D\n5 sink\n#\n0 1 7\n1 2 4\n1 3 3\n2 3 3\n2 4 1\n4 3 1\n3 5 7\n"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


def pm4py_trace_fitness(variants, model) -> float:
    """Mean fitness of the traces as pm4py itself reports it: the ``fitness`` of pm4py's DFG
    alignment of each variant, weighted by the number of its traces (independent of the cost
    and ``bwc`` arithmetic of :mod:`dfgx.quality.fitness`)."""
    import pm4py
    from pm4py.objects.log.obj import Event, EventLog, Trace

    from dfgx.quality.fitness import to_pm4py
    dfg, start, end = to_pm4py(model)
    items = list(variants.items())
    log = EventLog([Trace([Event({"concept:name": a}) for a in v]) for v, _ in items])
    aligned = pm4py.conformance_diagnostics_alignments(log, dfg, start, end, multi_processing=False)
    return sum(n * a["fitness"] for (_, n), a in zip(items, aligned)) / sum(n for _, n in items)


@pytest.fixture(scope="session")
def small_dfg():
    return parse_tgf(SMALL_DFG_TGF, "small DFG")[0]


def latex_engine() -> tuple[list[str] | None, str]:
    """(command, "") for pdflatex with all packages, else tectonic, else (None, why not).

    tectonic: ``DFGX_TECTONIC``, the PATH or Homebrew; it fetches missing packages itself. No path
    outside this repository is searched.
    """
    why = "pdflatex not installed"
    if shutil.which("pdflatex"):
        missing = [p for p in LATEX_PACKAGES if shutil.which("kpsewhich") and not subprocess.run(
            ["kpsewhich", f"{p}.sty"], capture_output=True, text=True).stdout.strip()]
        if not missing:
            return ["pdflatex", "-interaction=nonstopmode", "-halt-on-error"], ""
        why = f"LaTeX packages missing: {', '.join(missing)} (tlmgr install {' '.join(missing)})"
    for cand in (os.environ.get("DFGX_TECTONIC"), shutil.which("tectonic"), "/opt/homebrew/bin/tectonic"):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return [cand, "--chatter", "minimal"], ""
    return None, why + "; no tectonic either"


ENGINE, WHY_NO_LATEX = latex_engine()


@pytest.fixture(scope="session")
def compile_tables():
    """A function (folder with FILE.tex and numbers.tex, table FILE names, workdir) that compiles a
    document with the tables and every macro; skips when no LaTeX engine is available."""
    if ENGINE is None:
        pytest.skip(WHY_NO_LATEX)

    def run(folder: Path, files, workdir: Path, macro_names=()) -> Path:
        for f in Path(folder).glob("*.tex"):
            shutil.copy(f, workdir / f.name)
        uses = " ".join(rf"\{name}{{}}" for name in macro_names)
        tables = "\n".join(rf"\input{{{f}}}\clearpage" for f in files)
        (workdir / "doc.tex").write_text(
            "\\documentclass{article}\n\\usepackage{booktabs,multirow,graphicx,amsmath,amssymb}\n"
            "\\usepackage[margin=1cm,landscape]{geometry}\n\\begin{document}\n\\input{numbers}\n"
            f"{tables}\n{uses}\n\\end{{document}}\n")
        p = subprocess.run([*ENGINE, "doc.tex"], cwd=workdir, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
        assert (workdir / "doc.pdf").stat().st_size > 0
        return workdir / "doc.pdf"
    return run
