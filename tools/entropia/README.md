# Entropia with the dense eigenvalue patch (v3)

Entropy-based precision with controlled partial matching (Kalenkova and Polyvyanyy, ICSOC 2020)
is computed with **Entropia 1.7** from jbpt (`jbpt-pm/entropia` of
<https://github.com/jbpt/codebase>), as in [1], with one change: the largest eigenvalue of an
automaton's adjacency matrix comes from a dense eigendecomposition instead of ARPACK.

## Why the patch

Entropia's ARPACK call starts from an unseeded `java.util.Random` vector and, when it does not
converge, relaxes the tolerance by ×1.5 and retries. The same command then gives different
values (on one test net 0.762–0.906 in 11 runs, exact value 0.8413). The patch replaces only
`no.uib.cipr.matrix.sparse.ArpackGen.solve`; the rest of the tool is unchanged. Entropia
reports precision = λ_INT / λ_RET, the ratio of the largest eigenvalues of the intersection
automaton and of the model automaton.

v3 (`dense_eig/src/.../ArpackGen.java`):
- Apache Commons Math eigendecomposition; LAPACK `dgeev` (bundled netlib) when Commons Math
  throws or gives a value outside the enclosure below;
- every value is checked against the Perron bounds and the **Collatz–Wielandt** bounds
  min_i (Ax)_i/x_i ≤ ρ(A) ≤ max_i (Ax)_i/x_i (any positive x; x from power iteration on A + I);
  the width of the enclosure is written to stderr;
- exit code 3 above `-Dentropia.dense.maxn` (default **6000**, as in the runner), exit code 4
  when no value lies inside the enclosure; Entropia's sentinel −1 is never returned.

Earlier versions: v1 dense Commons Math only; v2 LAPACK fallback and
Perron bounds.

## Setup

```
tools/entropia/fetch_jbpt.sh ../jbpt          # sparse checkout at the pinned commit, ~180 MB
python tools/entropia/build.py ../jbpt/codebase/jbpt-pm/entropia
```

`pinned.json` holds the jbpt commit and the SHA-256 of the Entropia jar and of the two
libraries the patch is compiled against; `build.py` refuses other files. The build writes
`build/entropia-dense-eig.jar` (fixed timestamps: the same javac gives the same bytes) and
`build/build_info.json` (SHA-256 of jar and source, javac version, jbpt commit). Java 11 or
newer; `java` from the PATH or `DFGX_JAVA`.

## Running

`dfgx.quality.entropia` writes the variant log (`.xes`, one trace per variant) and the net
(PNML, the state machine of the DFG with empty labels on silent transitions), runs
`QualityMeasuresCLI -cpmp -srel=3 -sret=3 -t` verbosely, reads λ_RET, λ_INT and the
precision, and recomputes λ_INT / λ_RET as a check. Statuses: `ok`, `empty_intersection`
(λ_INT = 0, precision 0), `timeout`, `too_large`, `eig_failed`, `invalid`, `check_failed`,
`error`. The cache key is (model hash, variants hash, PNML translation, patch jar SHA-256,
jbpt commit, Entropia jar SHA-256, maxn, skips, measure); the CSV export has a fixed schema
and is written atomically.

Reproducibility: the dense solver gives the same value to about 1e-15 in every run (Entropia
builds its automata with hash-ordered sets, so the matrix rows can come in another order).
