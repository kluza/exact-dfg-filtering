"""Build the dense eigenvalue patch for Entropia (entropia-dense-eig.jar, v3) from source.

usage: python tools/entropia/build.py ENTROPIA_DIR [--out tools/entropia/build]

ENTROPIA_DIR is the folder jbpt-pm/entropia of a jbpt clone at the pinned commit
(tools/entropia/fetch_jbpt.sh). The script
  1. checks the SHA-256 of the Entropia jar and of the two libraries the patch compiles
     against (tools/entropia/pinned.json), and the jbpt commit of the clone;
  2. compiles dense_eig/src/.../ArpackGen.java with ``javac --release 11``;
  3. writes the jar with fixed timestamps and sorted entries, so the same javac gives the
     same bytes;
  4. writes build_info.json: SHA-256 of jar and source, javac version, jbpt commit, pinned
     file hashes. The runner reads it and puts these values in its cache key.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dense_eig" / "src" / "no" / "uib" / "cipr" / "matrix" / "sparse" / "ArpackGen.java"
JAR_NAME = "entropia-dense-eig.jar"
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jbpt_commit(entropia_dir: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(entropia_dir), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_entropia(entropia_dir: Path, pinned: dict) -> dict:
    found = {}
    for rel, expected in pinned["files_sha256"].items():
        p = entropia_dir / rel
        if not p.exists():
            raise SystemExit(f"{p} missing: ENTROPIA_DIR must be the folder jbpt-pm/entropia of jbpt")
        found[rel] = sha256(p)
        if found[rel] != expected:
            raise SystemExit(f"{p}: SHA-256 {found[rel]} differs from the pinned {expected}")
    return found


def write_jar(classes: Path, jar: Path) -> None:
    entries = sorted(p for p in classes.rglob("*") if p.is_file())
    tmp = jar.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("META-INF/MANIFEST.MF", FIXED_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, "Manifest-Version: 1.0\r\nCreated-By: dfgx tools/entropia/build.py\r\n\r\n")
        for p in entries:
            info = zipfile.ZipInfo(p.relative_to(classes).as_posix(), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, p.read_bytes())
    tmp.replace(jar)


def build(entropia_dir: Path, out_dir: Path, javac: str = "javac") -> dict:
    pinned = json.loads((HERE / "pinned.json").read_text())
    hashes = check_entropia(entropia_dir, pinned)
    commit = jbpt_commit(entropia_dir)
    if commit != pinned["jbpt_commit"]:
        print(f"warning: jbpt commit {commit} differs from the pinned {pinned['jbpt_commit']} "
              "(the pinned file hashes match)", file=sys.stderr)
    version = subprocess.run([javac, "-version"], capture_output=True, text=True, check=True)
    javac_version = (version.stdout or version.stderr).strip().splitlines()[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dense-eig-") as tmp:
        classes = Path(tmp) / "classes"
        cp = [str(entropia_dir / "lib" / "eigenvalue-0.1.1.jar"), str(entropia_dir / "lib" / "commons-math3-3.6.1.jar")]
        subprocess.run([javac, "--release", pinned["javac_release"], "-encoding", "UTF-8", "-nowarn",
                        "-cp", ":".join(cp) if sys.platform != "win32" else ";".join(cp), "-d", str(classes),
                        str(SOURCE)], check=True)
        jar = out_dir / JAR_NAME
        write_jar(classes, jar)
    info = {"jar": JAR_NAME, "jar_sha256": sha256(jar), "source_sha256": sha256(SOURCE), "patch_version": "v3",
            "javac": javac_version, "javac_release": pinned["javac_release"], "jbpt_commit": commit,
            "jbpt_commit_pinned": pinned["jbpt_commit"], "entropia_files_sha256": hashes}
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("entropia_dir", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "build")
    ap.add_argument("--javac", default=shutil.which("javac") or "javac")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.entropia_dir.resolve(), a.out.resolve(), a.javac), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
