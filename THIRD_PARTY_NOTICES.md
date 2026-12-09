# Third-party material

The code of this repository is licensed under the GNU Affero General Public License v3.0
(`LICENSE`). The following parts come from or depend on other projects under their own licences.

| Part | Source | Licence |
|---|---|---|
| `data/dfgs/`, `data/paper-results/dfg/` | D. Chapela-Campa, <https://github.com/david-chapela/dfg-edge-filtering>, commit `d73d1f3`, unchanged (the two synthetic examples moved from `dfgs/` to `dfgs/synthetic/`) | MIT (`data/LICENSE-dfg-edge-filtering.txt`) |
| `src/dfgx/figures/fonts/dfgxroman-*.ttf` | TrueType conversions of Latin Modern Roman 10 (GUST e-foundry), renamed "DFGX Roman" as the licence requests for derived fonts | GUST Font License (`src/dfgx/figures/fonts/GUST-FONT-LICENSE.txt`) |
| Entropia 1.7 (jbpt-pm), used for precision | <https://github.com/jbpt/codebase>, fetched at a pinned commit by `tools/entropia/fetch_jbpt.sh`; not included here | LGPL-3.0 |
| `tools/entropia/dense_eig/` | written for this project; replaces one class (`no.uib.cipr.matrix.sparse.ArpackGen`) of the matrix library that Entropia uses, so that the largest eigenvalue is computed deterministically | AGPL-3.0 (this repository) |

Python dependencies (installed, not included): HiGHS/highspy (MIT), NumPy and SciPy (BSD),
pandas (BSD), matplotlib (matplotlib licence), pm4py (AGPL-3.0) with its own dependencies (among
them cvxopt, GPL-3.0, and NetworkX, BSD, which the tests use too); for the tests only: pytest
(MIT). `uv.lock` lists every installed package with its version.
