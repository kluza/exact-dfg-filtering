"""Stage manifests: what a stage used and produced, and whether its outputs are current.

A stage's *key* is the SHA-256 of: the stage name and version, the hash of the ``dfgx``
sources the stage uses (:func:`code_hash`: its module and what it imports; comments and
docstrings do not count), the
configuration sections the stage reads, the datasets of the mode, the output digests of the
stages it depends on, and the SHA-256 of its data inputs (files of [1], logs).
The manifest (``manifest.json`` in the stage's folder) records the key and its parts, the
SHA-256 of every output, the versions of Python and the libraries (and of Java and the
Entropia jar when used), the code commit, the machine, and the times. A stage is current when
its manifest has the key it would have now and every output still has its recorded hash.
"""
from __future__ import annotations

import datetime
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .. import provenance
from ..io.tgf import file_sha256
from .config import digest

PACKAGES = ("highspy", "numpy", "scipy", "pandas", "matplotlib", "pm4py")


def code_files(stage) -> list[Path]:
    """The ``dfgx`` sources a stage depends on: its module and every module it imports, directly
    or through other modules (:func:`dfgx.provenance.closure`), and the sources under the folders
    or files named in its ``CODE_EXTRA`` (code that is loaded by name or run as a subprocess, which
    the imports do not show), with what those import."""
    start = [Path(stage.__file__)]
    start += provenance.package_files(*getattr(stage, "CODE_EXTRA", ()))
    return provenance.closure(start)


def code_hash(stage) -> str:
    """SHA-256 over the code (without comments and docstrings) of :func:`code_files` of a stage:
    a stage is run again when the code it uses changes, and only then."""
    return provenance.files_hash(code_files(stage))


def git_info(root: Path) -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        # the results are in the repository too: their changes during a run do not count
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "--",
                                     ".", ":(exclude)results"], capture_output=True, text=True,
                                    check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def versions() -> dict:
    from .. import __version__
    from ..exact import highs_version

    out = {"python": platform.python_version(), "dfgx": __version__, "highs": highs_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def machine() -> dict:
    return provenance.machine()


def stage_key(parts: dict) -> str:
    return digest(parts)


def output_hashes(stage_dir: Path) -> dict[str, str]:
    return {p.relative_to(stage_dir).as_posix(): file_sha256(p) for p in sorted(stage_dir.rglob("*"))
            if p.is_file() and p.name != "manifest.json"}


def write(stage_dir: Path, record: dict) -> Path:
    outputs = output_hashes(stage_dir)
    record = dict(record, outputs=outputs, outputs_digest=digest(outputs))
    path = stage_dir / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=False, default=str) + "\n")
    tmp.replace(path)
    return path


def read(stage_dir: Path) -> dict | None:
    p = stage_dir / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def is_current(stage_dir: Path, key: str) -> bool:
    m = read(stage_dir)
    if not m or m.get("key") != key or m.get("status") != "ok":
        return False
    for rel, sha in m.get("outputs", {}).items():
        p = stage_dir / rel
        if not p.is_file() or file_sha256(p) != sha:
            return False
    return True


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
