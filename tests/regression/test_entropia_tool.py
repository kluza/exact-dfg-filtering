"""Entropia with the dense eigenvalue patch v3: build, certificate, precision on the real logs.

Needs Java (javac for the build) and the Entropia folder of jbpt at the pinned commit
(``tools/entropia/fetch_jbpt.sh``) named by ``DFGX_ENTROPIA_DIR``. Skipped otherwise. Golden
data: ``data/entropia_legacy.csv`` (see ``data/README.md``), the precision computed by the code
that preceded dfgx (patch v2, PNML from pm4py).
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

from dfgx.io.tgf import model_hash, read_tgf
from dfgx.quality import load_log
from dfgx.quality.entropia import EntropiaSetup, precision, run_entropia, write_model_pnml, write_variant_xes

REPO = Path(__file__).resolve().parents[2]
ENTROPIA = Path(os.environ["DFGX_ENTROPIA_DIR"]) if os.environ.get("DFGX_ENTROPIA_DIR") else None


def _tools() -> str | None:
    """None if the tools are usable, otherwise why not (the reason of the skip)."""
    if ENTROPIA is None:
        return "DFGX_ENTROPIA_DIR is not set (the Entropia folder of jbpt, see tools/entropia/README.md)"
    if not (ENTROPIA / "jbpt-pm-entropia-1.7.jar").exists():
        return f"Entropia folder of jbpt not found ({ENTROPIA}; set DFGX_ENTROPIA_DIR)"
    for tool in ("javac", "java"):
        path = shutil.which(tool)
        if not path:
            return f"{tool} not on the PATH"
        # macOS has /usr/bin/javac and /usr/bin/java even without a JDK; they fail when run
        p = subprocess.run([path, "-version"], capture_output=True, text=True)
        if p.returncode:
            return f"{path} -version fails: {(p.stderr or p.stdout).strip().splitlines()[0]}"
    return None


WHY_NOT = _tools()
pytestmark = pytest.mark.skipif(WHY_NOT is not None, reason=WHY_NOT or "")

ROWS = list(csv.DictReader(open(Path(__file__).parent / "data/entropia_legacy.csv", newline="")))
BY_LOG = defaultdict(list)
for r in ROWS:
    BY_LOG[r["dataset"]].append(r)
SLOW = {"CCC_2019", "Road_Traffic", "Sepsis_Cases", "Hospital_Billing", "BPIC_2020"}


def build(out: Path) -> dict:
    p = subprocess.run([sys.executable, str(REPO / "tools/entropia/build.py"), str(ENTROPIA), "--out", str(out)],
                       capture_output=True, text=True)
    if p.returncode:
        pytest.fail(f"tools/entropia/build.py failed (exit {p.returncode}):\n{p.stderr or p.stdout}", pytrace=False)
    return json.loads((out / "build_info.json").read_text())


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    out = tmp_path_factory.mktemp("dense_eig")
    build(out)
    return EntropiaSetup.locate(ENTROPIA, out, xmx="4g")      # small test logs: less heap than the pipeline


def test_build_is_reproducible(setup, tmp_path):
    info = build(tmp_path)
    assert info["jar_sha256"] == setup.build_info["jar_sha256"]
    pinned = json.loads((REPO / "tools/entropia/pinned.json").read_text())
    assert info["patch_version"] == "v3" and info["javac_release"] == "11"
    assert info["entropia_files_sha256"] == pinned["files_sha256"]


HARNESS = """
package no.uib.cipr.matrix.sparse;
public class CwCheck {
    public static void main(String[] args) {
        int[][] rows = {{0, 0, 1, 1}, {0, 1}, {0, 1, 2}, {0, 1}};
        int[][] cols = {{0, 1, 0, 1}, {1, 0}, {1, 2, 0}, {0, 1}};
        double[][] vals = {{2, 1, 1, 2}, {1, 1}, {2, 3, 1}, {1, 2}};
        int[] n = {2, 2, 3, 2};
        for (int t = 0; t < n.length; t++) {
            double[] cw = ArpackGen.collatzWielandt(n[t], rows[t], cols[t], vals[t]);
            System.out.println(cw[0] + " " + cw[1] + " " + (int) cw[2]);
        }
        no.uib.cipr.matrix.DenseMatrix m = new no.uib.cipr.matrix.DenseMatrix(new double[][] {{0, 2, 0}, {0, 0, 3}, {1, 0, 0}});
        System.out.println(new ArpackGen(m).solve(1, ArpackGen.Ritz.LM).keySet().iterator().next());
    }
}
"""


def test_collatz_wielandt_certificate(setup, tmp_path):
    src = tmp_path / "no/uib/cipr/matrix/sparse/CwCheck.java"
    src.parent.mkdir(parents=True)
    src.write_text(HARNESS)
    cp = os.pathsep.join([str(setup.dense_jar), str(ENTROPIA / "lib/eigenvalue-0.1.1.jar"),
                          str(ENTROPIA / "lib/commons-math3-3.6.1.jar")])
    subprocess.run(["javac", "-cp", cp, "-d", str(tmp_path / "classes"), str(src)], check=True, capture_output=True)
    p = subprocess.run(["java", "-cp", os.pathsep.join([str(tmp_path / "classes"), cp]),
                        "no.uib.cipr.matrix.sparse.CwCheck"], check=True, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln and not ln.startswith("Picked up")]
    bounds = [tuple(map(float, ln.split()[:2])) for ln in lines[:4]]
    assert bounds[0] == pytest.approx((3.0, 3.0))                         # [[2,1],[1,2]]: rho = 3
    assert bounds[1] == pytest.approx((1.0, 1.0))                         # periodic [[0,1],[1,0]]: rho = 1
    rho3 = 6 ** (1 / 3)                                                   # 3-cycle with weights 2, 3, 1
    assert bounds[2][0] <= rho3 <= bounds[2][1] and bounds[2][1] - bounds[2][0] < 1e-9
    assert bounds[3][0] <= 2.0 <= bounds[3][1] and bounds[3][1] == pytest.approx(2.0)   # reducible diag(1, 2)
    assert float(lines[4]) == pytest.approx(rho3, rel=1e-12)
    assert "[dense-eig] n=3" in p.stderr and "cw=[" in p.stderr


@cache
def log(name):
    r = BY_LOG[name][0]
    return load_log(REPO / "data/event_logs" / r["log_file"], REPO / f"data/dfgs/real-life/{r['dfg']}-full.tgf",
                    keep_lifecycle=r["keep_lifecycle"] or None)


def needs_log(name):
    return pytest.mark.skipif(not (REPO / "data/event_logs" / BY_LOG[name][0]["log_file"]).exists(),
                              reason=f"event log of {name} not in data/event_logs")


PARAMS = [pytest.param(n, marks=[needs_log(n)] + ([pytest.mark.slow] if n in SLOW else [])) for n in BY_LOG]


@pytest.mark.parametrize("name", PARAMS)
def test_precision_equals_the_legacy_pipeline(name, setup, tmp_path):
    variants, _, _, h = log(name)
    seen = {}
    for r in BY_LOG[name]:
        model, _ = read_tgf(REPO / r["model_file"])
        assert model_hash(model) == r["model_hash"]
        if r["model_hash"] not in seen:
            seen[r["model_hash"]] = precision(setup, model, variants, tmp_path, cache=tmp_path / "cache.jsonl",
                                              log_hash=h, labels={"algorithm": r["algorithm"]})
        res = seen[r["model_hash"]]
        old = float(r["precision_legacy"])
        assert res["status"] == ("empty_intersection" if old == 0.0 else "ok"), (r["algorithm"], res)
        assert res["precision_raw"] == pytest.approx(old, abs=1e-12), r["algorithm"]
        assert res["precision_check"] == pytest.approx(res["precision_raw"], abs=1e-12)
        assert res["precision"] == round(min(res["precision_raw"], 1.0), 9)
        assert res["eig_sizes"] and set(res["eig_methods"]) <= {"commons-math", "lapack-dgeev"}
        assert res["cw_width_max"] < 1e-5


@needs_log("UTI_Cases")
def test_limits(setup, tmp_path):
    variants, _, _, h = log("UTI_Cases")
    model, _ = read_tgf(REPO / "tests/regression/data/models_legacy/UTI_Cases_optimal_rho.tgf")
    xes = write_variant_xes(variants, tmp_path / "log.xes")
    pnml = tmp_path / "m.pnml"
    write_model_pnml(model, pnml)
    assert run_entropia(setup, xes, pnml, maxn=100)["status"] == "too_large"    # INT has 418 states
    assert run_entropia(setup, xes, pnml, timeout=0.01)["status"] == "timeout"
    ok = run_entropia(setup, xes, pnml)
    assert ok["status"] == "ok" and ok["states_int"] == 418 and ok["eig_sizes"] == [18, 418]
