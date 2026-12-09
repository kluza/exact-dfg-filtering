"""Running Entropia 1.7 (jbpt) for entropy-based precision with controlled partial matching.

Measure: ``-cpmp`` (Kalenkova and Polyvyanyy, ICSOC 2020), skips in log and model traces
(``-srel``, ``-sret``), no boundedness check (``-t``: nets from DFGs are state machines).
Entropia builds the automaton RET of the model and the intersection INT with the log,
and reports precision = λ_INT / λ_RET, the ratio of the largest eigenvalues of their
adjacency matrices (``org.processmining.eigenvalue.MetricsCalculator``). The dense
eigenvalue patch (``tools/entropia``, v3) replaces ARPACK, whose randomly started runs are
not reproducible, by a dense eigendecomposition checked against Perron and Collatz–Wielandt
bounds.

The run is verbose, so both eigenvalues are read from Entropia's own output and the
precision is recomputed from them as a check. Statuses:

* ``ok``; ``empty_intersection`` (λ_INT = 0, precision 0: no log trace matches a model
  trace within the skips);
* ``timeout``; ``too_large`` (an automaton above ``maxn`` states, exit code 3 of the patch);
  ``eig_failed`` (no eigenvalue inside the bounds, exit code 4);
* ``invalid`` (a value outside [0, 1]); ``check_failed`` (λ_INT / λ_RET differs from the
  printed precision); ``error`` (anything else).

The value used is ``precision``: the printed value capped at 1 and rounded to
:data:`PRECISION_DIGITS` decimals, so that differences in the last bits between runs and
machines (about 1e-15) do not separate equal values; ``precision_raw`` is the printed value.

Results are appended to a JSON-lines cache keyed by the model, the variants, the PNML
translation, the patch jar, the jbpt commit, the Entropia jar, ``maxn``, the skips and the
measure; :func:`write_csv` writes the table with a fixed schema, atomically.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

from ...io.tgf import model_hash
from ...model import DFG
from ..xes import Variants, variants_hash
from .inputs import TRANSLATION, write_model_pnml, write_variant_xes

MAIN_CLASS = "org.jbpt.pm.tools.QualityMeasuresCLI"
ENTROPIA_JAR = "jbpt-pm-entropia-1.7.jar"
DEFAULT_MAXN = 6000
DEFAULT_XMX = "8g"                  # Java heap of one Entropia process (config: [entropia] xmx)
PRECISION_TOLERANCE = 1e-9          # values in (1, 1 + tol] are rounding (λ_INT = λ_RET): precision 1
PRECISION_DIGITS = 9                # decimals of the precision used (far above the run-to-run noise)
CHECK_TOLERANCE = 1e-12
COLUMNS = ["status", "precision", "precision_raw", "lambda_ret", "lambda_int", "precision_check", "states_ret", "transitions_ret",
           "states_int", "transitions_int", "states_rel", "eig_sizes", "eig_methods", "cw_width_max", "seconds",
           "model_hash", "log_hash", "skips", "maxn", "measure", "dense_jar_sha256", "jbpt_commit",
           "entropia_jar_sha256", "translation", "timeout_s", "timestamp", "detail"]


class EntropiaSetupError(RuntimeError):
    pass


@dataclass(frozen=True)
class EntropiaSetup:
    entropia_dir: Path
    dense_jar: Path
    build_info: dict = field(repr=False)
    java: str
    xmx: str = DEFAULT_XMX

    @classmethod
    def locate(cls, entropia_dir: str | os.PathLike | None = None, build_dir: str | os.PathLike | None = None,
               java: str | None = None, xmx: str = DEFAULT_XMX) -> EntropiaSetup:
        """Find Entropia, the built patch and Java (arguments, else ``DFGX_ENTROPIA_DIR``,
        ``DFGX_ENTROPIA_BUILD`` and ``DFGX_JAVA``, else ``java`` on the PATH) and check them."""
        e = entropia_dir or os.environ.get("DFGX_ENTROPIA_DIR")
        b = build_dir or os.environ.get("DFGX_ENTROPIA_BUILD") or "tools/entropia/build"
        j = java or os.environ.get("DFGX_JAVA") or shutil.which("java")
        if not e:
            raise EntropiaSetupError("Entropia folder not given (argument or DFGX_ENTROPIA_DIR)")
        if not j:
            raise EntropiaSetupError("no java on the PATH (or give DFGX_JAVA)")
        e, b = Path(e).resolve(), Path(b).resolve()
        info_path = b / "build_info.json"
        if not info_path.exists():
            raise EntropiaSetupError(f"{info_path} missing: build the patch with tools/entropia/build.py")
        info = json.loads(info_path.read_text())
        jar = b / info["jar"]
        if _sha256(jar) != info["jar_sha256"]:
            raise EntropiaSetupError(f"{jar} does not match {info_path}")
        for rel, sha in info["entropia_files_sha256"].items():
            if _sha256(e / rel) != sha:
                raise EntropiaSetupError(f"{e / rel} differs from the build (rebuild the patch)")
        return cls(entropia_dir=e, dense_jar=jar, build_info=info, java=j, xmx=xmx)

    def classpath(self) -> str:
        return os.pathsep.join([str(self.dense_jar), str(self.entropia_dir / ENTROPIA_JAR),
                                str(self.entropia_dir / "lib" / "*")])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_NUM = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|NaN|Infinity))"
_EIG = re.compile(r"A largest eigenvalue of the adjacency matrix of (\w+) is " + _NUM + r"\.?\s*$", re.M)
_SIZE = re.compile(r"Automaton (\w+) has (\d+) states and (\d+) transitions", re.M)
_PREC = re.compile(r"^Precision: " + _NUM + r"\.?\s*$", re.M)
_DENSE = re.compile(r"\[dense-eig\] n=(\d+) lambda=(\S+) method=(\S+)(?: perron=\[\S+\] cw=\[\S+\] cw_iterations=\d+"
                    r" width=(\S+))?")


def parse_output(stdout: str, stderr: str, returncode: int) -> dict:
    """Status and values from one Entropia run (see the module docstring for the statuses)."""
    out: dict = {}
    sizes = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in _SIZE.finditer(stdout)}
    for name, key in (("RET", "ret"), ("INT", "int")):
        if name in sizes:
            out[f"states_{key}"], out[f"transitions_{key}"] = sizes[name]
    m_rel = re.search(r"Number of states in : REL is (\d+)", stdout)
    if m_rel:
        out["states_rel"] = int(m_rel.group(1))
    eig = {m.group(1): float(m.group(2)) for m in _EIG.finditer(stdout)}
    dense = [m.groups() for m in _DENSE.finditer(stderr)]
    out["eig_sizes"] = [int(d[0]) for d in dense]
    out["eig_methods"] = [d[2] for d in dense]
    widths = [float(d[3]) for d in dense if d[3] is not None]
    out["cw_width_max"] = max(widths) if widths else None
    if returncode == 3 and "exceeds entropia.dense.maxn" in stderr:
        return dict(out, status="too_large", detail=_tail(stderr))
    if returncode == 4 and "[dense-eig] FAILED" in stderr:
        return dict(out, status="eig_failed", detail=[ln for ln in stderr.splitlines() if "FAILED" in ln][-1][-800:])
    prec = _PREC.findall(stdout)
    if returncode != 0 or not prec or "Debug this" in stdout or "RET" not in eig or "INT" not in eig:
        return dict(out, status="error", detail=_tail(stderr or stdout))
    p, l_ret, l_int = float(prec[-1]), eig["RET"], eig["INT"]
    out.update(precision=p, lambda_ret=l_ret, lambda_int=l_int)
    if not (l_ret > 0) or l_int != l_int or l_int < 0:
        return dict(out, status="invalid", detail=f"eigenvalues RET={l_ret}, INT={l_int}")
    out["precision_check"] = l_int / l_ret
    if p != p or p < 0 or p > 1 + PRECISION_TOLERANCE:
        return dict(out, status="invalid", detail=f"precision {p} outside [0, 1]")
    if abs(out["precision_check"] - p) > CHECK_TOLERANCE * max(1.0, abs(p)):
        return dict(out, status="check_failed", detail=f"λ_INT/λ_RET = {out['precision_check']} but precision {p}")
    if l_int == 0:
        return dict(out, status="empty_intersection")
    return dict(out, status="ok")


def _tail(text: str) -> str:
    return " | ".join((text or "").strip().splitlines()[-4:])[-800:]


def run_entropia(setup: EntropiaSetup, log_xes: str | os.PathLike, model_pnml: str | os.PathLike, *,
                 skips: int = 3, maxn: int = DEFAULT_MAXN, timeout: float | None = 14400.0,
                 measure: str = "cpmp") -> dict:
    """One Entropia run; returns the parsed row (status, values, sizes, seconds)."""
    log_xes, model_pnml = Path(log_xes).resolve(), Path(model_pnml).resolve()
    if log_xes.suffix != ".xes":
        raise ValueError("Entropia reads only files ending in .xes")
    if measure != "cpmp":
        raise ValueError("only -cpmp (precision) is supported")
    cmd = [setup.java, f"-Xmx{setup.xmx}", f"-Dentropia.dense.maxn={int(maxn)}", "-cp", setup.classpath(),
           MAIN_CLASS, f"-{measure}", f"-srel={int(skips)}", f"-sret={int(skips)}", "-t",
           f"-rel={log_xes}", f"-ret={model_pnml}"]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=setup.entropia_dir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": time.perf_counter() - t0}
    row = parse_output(p.stdout, p.stderr, p.returncode)
    row["seconds"] = time.perf_counter() - t0
    return row


def cache_key(setup: EntropiaSetup, model: DFG, log_hash: str, skips: int, maxn: int, measure: str = "cpmp") -> dict:
    return {"model_hash": model_hash(model), "log_hash": log_hash, "skips": int(skips), "maxn": int(maxn),
            "measure": measure, "dense_jar_sha256": setup.build_info["jar_sha256"],
            "jbpt_commit": setup.build_info["jbpt_commit"],
            "entropia_jar_sha256": setup.build_info["entropia_files_sha256"][ENTROPIA_JAR],
            "translation": f"{TRANSLATION}, pm4py {version('pm4py')}"}


_TRANSLATION_ID = hashlib.sha256(TRANSLATION.encode()).hexdigest()[:8]    # in the PNML file names
REUSABLE = {"ok", "empty_intersection", "too_large", "eig_failed", "invalid", "check_failed"}


def read_rows(path: str | os.PathLike) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {no}: damaged row ({exc})") from None
    return rows


def lookup(rows: list[dict], key: dict, timeout: float | None) -> dict | None:
    """Newest row for ``key`` that a new run would repeat: any final status, or a time-out with at
    least the same limit."""
    for r in reversed([r for r in rows if all(r.get(k) == v for k, v in key.items())]):
        if r["status"] in REUSABLE:
            return r
        if r["status"] == "timeout" and timeout is not None and (r.get("timeout_s") or 0) >= timeout:
            return r
    return None


def precision(setup: EntropiaSetup, model: DFG, variants: Variants, workdir: str | os.PathLike, *,
              cache: str | os.PathLike | None = None, log_hash: str | None = None, skips: int = 3,
              maxn: int = DEFAULT_MAXN, timeout: float | None = 14400.0, labels: dict | None = None,
              force: bool = False) -> dict:
    """Entropia precision of ``model`` on the log given by ``variants`` (cached)."""
    return precision_many(setup, [(labels or {}, model)], variants, workdir, cache=cache, log_hash=log_hash,
                          skips=skips, maxn=maxn, timeout=timeout, force=force)[0]


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def precision_many(setup: EntropiaSetup, models: list[tuple[dict, DFG]], variants: Variants,
                   workdir: str | os.PathLike, *, cache: str | os.PathLike | None = None, log_hash: str | None = None,
                   skips: int = 3, maxn: int = DEFAULT_MAXN, timeout: float | None = 14400.0, workers: int = 1,
                   force: bool = False, report=None) -> list[dict]:
    """Entropia rows for several models of one log, in the order given (cached).

    Cached rows are reused (:func:`lookup`); the others run in up to ``workers`` Java
    processes at a time (each with ``setup.xmx`` of heap), and each new row is appended to
    the cache as soon as it is done. ``report(done, total, row)`` after every new row.
    """
    log_hash = log_hash or variants_hash(variants)
    path = Path(cache) if cache is not None else None
    rows = read_rows(path) if path is not None and not force else []
    work = Path(workdir)
    log_xes = work / "logs" / f"{log_hash}.xes"
    out: list[dict | None] = [None] * len(models)
    todo = []
    for i, (labels, model) in enumerate(models):
        key = cache_key(setup, model, log_hash, skips, maxn)
        hit = lookup(rows, key, timeout) if path is not None and not force else None
        if hit is not None:
            out[i] = dict(hit, cached=True)
            continue
        pnml = work / "models" / f"{key['model_hash']}-{_TRANSLATION_ID}.pnml"
        if not pnml.exists():
            write_model_pnml(model, pnml)
        todo.append((i, labels, key, pnml))
    if todo and not log_xes.exists():
        write_variant_xes(variants, log_xes)

    def one(pnml: Path) -> dict:
        return run_entropia(setup, log_xes, pnml, skips=skips, maxn=maxn, timeout=timeout)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futures = {ex.submit(one, pnml): (i, labels, key) for i, labels, key, pnml in todo}
        for n, fut in enumerate(as_completed(futures), start=1):
            i, labels, key = futures[fut]
            row = dict(key, **fut.result(), labels=labels or {}, timeout_s=timeout,
                       timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
            if path is not None:
                _append(path, row)
            out[i] = dict(row, cached=False)
            if report is not None:
                report(n, len(todo), rounded(out[i]))
    return [rounded(r) for r in out]


def rounded(row: dict) -> dict:
    """``row`` with ``precision`` capped at 1 and rounded to :data:`PRECISION_DIGITS` decimals and
    the printed value in ``precision_raw`` (rows of the cache keep the printed value only)."""
    p = row.get("precision_raw", row.get("precision"))
    if not isinstance(p, float) or p != p:
        return row
    return dict(row, precision_raw=p, precision=round(min(p, 1.0), PRECISION_DIGITS))


def write_csv(rows: list[dict], path: str | os.PathLike, label_columns: tuple[str, ...] = ()) -> Path:
    """The rows as CSV with a fixed schema (labels first, then :data:`COLUMNS`), written atomically.

    A column of :data:`COLUMNS` with the name of a label column is written as ``eval_<name>``
    (e.g. the label ``model_hash`` is the filtered model, ``eval_model_hash`` the evaluated one,
    which may have the self-loops of the full DFG restored)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(label_columns) + [f"eval_{c}" if c in label_columns else c for c in COLUMNS])
        for r in rows:
            labels = r.get("labels", {})
            vals = []
            for c in COLUMNS:
                v = r.get(c)
                vals.append("" if v is None else json.dumps(v) if isinstance(v, (list, dict)) else v)
            w.writerow([labels.get(c, "") for c in label_columns] + vals)
    tmp.replace(path)
    return path
