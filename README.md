# exact-dfg-filtering

Exact models for filtering directly-follows graphs (DFGs), and the pipeline that reproduces
every number, table and figure of the article

> K. Kluza. *Exact sound edge filtering of directly-follows graphs for process mining: heuristic
> gaps and the budget–frequency frontier.* Preprint, arXiv:2612.40797, 2026, submitted for
> publication. https://arxiv.org/abs/2612.40797

The article compares the five filtering heuristics of Chapela-Campa et al. [1] with certified
optima of the same problem: the smallest sound DFG that keeps every activity on a path from the
start to the end of the process and, among those, the largest retained directly-follows weight
(MWMF-DFG), and its variant with a fixed edge budget. The package `dfgx` contains

- the DFG model, TGF/DGF input and the soundness check;
- the heuristics of [1]: ports of G, TWE and TWE+G, checked edge by edge against the models
  published with [1]; SMf is taken from those models, and SMf+G is the Greedy step applied to
  them;
- the exact model: a mixed-integer linear program with two flows and degree cuts, solved with
  HiGHS, with every solution checked independently of the solver, the enumeration of alternative
  optima and a canonical choice among them;
- the exact budget–frequency frontier and its two knees, each found with Kneedle in its own window
  and checked by a bisection over the gains that needs only a few fixed-budget solves: k\*_3 in
  the window of sparse DFGs, from k_min up to mean degree 3 (⌊1.5|V|⌋ edges; at least k_min + 5
  and at most |E|), and k\*_4 in the window up to 2(|V| − 1) edges, which contains every
  inclusion-minimal sound DFG; the knee DFGs, named OKnee3 (at k\*_3) and OKnee4 (at k\*_4) in
  the results, are the canonical optima at these budgets;
- fitness (alignments on the DFG, pm4py) and entropy-based precision (Entropia), on the DFGs
  without self-loops, as in [1] (and, as a check, with the self-loops of the full DFG restored);
- the statistics, the tables, the numbers quoted in the text and the figures.

[1] D. Chapela-Campa, M. Dumas, M. Mucientes, M. Lama. *Efficient edge filtering of
directly-follows graphs for process mining.* Information Sciences 610 (2022) 830–846.
doi:10.1016/j.ins.2022.07.170

## Installation

Python 3.14 (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/):

```
uv sync                      # creates .venv with Python 3.14 and the locked versions (uv.lock)
uv run pytest                # unit, regression and pipeline tests (a few minutes)
uv run pytest -m slow        # only the long regression tests (fronts of the large logs; about an hour)
uv run pytest -m ""          # all tests
```

The tests need no event log of [1]: the tests of the quality measures on those logs are skipped
when the logs are missing, and the illustrative example of the article
(`tests/data/illustrative_example/`, the only log in the repository) is checked end to end in
every run.

Without uv: `python3.14 -m venv .venv && .venv/bin/pip install -e . pytest networkx` (unlocked
versions; pytest and networkx for the tests).

The pipeline decides whether a stage is current from, among other things, a hash of the code the
stage uses, taken from Python's syntax tree. That tree can change between Python versions (it does
from 3.14 to 3.15), so with another Python version the stages of the published run can count as
changed and be computed again.

Precision additionally needs Java 11 or newer and Entropia 1.7 with the patch in
`tools/entropia` (deterministic largest eigenvalue; see `tools/entropia/README.md`):

```
tools/entropia/fetch_jbpt.sh ../jbpt
python tools/entropia/build.py ../jbpt/codebase/jbpt-pm/entropia
export DFGX_ENTROPIA_DIR=../jbpt/codebase/jbpt-pm/entropia
```

Without Entropia, run with `--set entropia.enabled=false`: precision is left out (in the quick
mode a missing Entropia is only a note of the gates, stage `s15_verify`; in the full mode it is
an error).

## Data

The DFGs of the 13 real-life logs and the heuristic models of [1] are in `data/` (MIT, from the
repository of [1]). The event logs are not redistributed: put them in `data/event_logs/` (or in
any folder, named by the environment variable `DFGX_EVENT_LOGS`) under the names listed in
`data/README.md`, which also gives their SHA-256 sums and the preparation of two of them. Only
fitness and precision need the logs; everything structural is computed from the DFGs of [1].
Without the logs the pipeline still runs: it reports the missing logs and leaves out fitness,
precision and the figures that show them (in the `full` mode `s15_verify` then fails, because the
results of the article are incomplete).

## Running the pipeline

```
uv run python -m dfgx.pipeline run --mode quick     # the illustrative example, two examples of [1] and two small logs; a minute
uv run python -m dfgx.pipeline run --mode full      # everything in the article
uv run python -m dfgx.pipeline status --mode full   # which stages are current
uv run python -m dfgx.pipeline logs --mode full     # check the event logs only
```

Results go to `results/pipeline/<mode>/`, one folder per stage with a `manifest.json` (inputs,
code, configuration, versions, machine, time). The stages run in the order of their numbers. A
stage whose inputs, code and parameters have not changed is not run again; its code is the
modules it imports, without comments and docstrings, so a change in the tables or the figures
does not repeat the computations; `--stages` selects stages (with their dependencies), `--force` reruns
them, `--set section.key=value` overrides a parameter of `config/experiment.toml`.

From scratch the full run takes many hours on a laptop: mostly the frontiers (BPIC 2015 alone
about two hours), the timing benchmark (stage `s13_runtime`, about four hours, best run on an
otherwise idle machine) and Entropia (up to 4 h per model). The fronts, the quality values and
the solve times are kept in `results/pipeline/<mode>/cache/` and reused when the stages run
again; each cache is keyed by what its values depend on (the solve times also by the code of the
exact model and the machine, because they are reported). A file of front points
(`cache/fronts/<dataset>.jsonl`) starts with a header that names the DFG, the version of `dfgx`,
HiGHS and its settings, the code of the exact model and the machine (the solve time of every point
is kept too); a file whose header differs is refused, and `s05_frontier` stops until the file is
deleted. On another machine, `s05_frontier` of the published run can therefore be run again only
after the files in `results/pipeline/full/cache/fronts/` are deleted.

The repository contains `results/pipeline/full/`, the run of the article: every stage with its
manifest, the models, the certified fronts, the quality values, the tables, the numbers and
the figures. Left out are what is built from the event logs (their trace variants, Entropia's
work files) and the local file hashes. Rerunning the full mode without the event logs or without
Entropia would replace the quality results; `--results <folder>` writes a run elsewhere.

| Stage | What it computes |
|---|---|
| `s01_data` | checks the files of [1] against `config/checksums.sha256`; reports the event logs that are missing |
| `s02_facts` | facts of the full DFGs: \|V\|, \|E\| with and without self-loops, W_full (self-loops are left out of all computations) |
| `s03_heuristics` | G, TWE, TWE+G (ports of [1]), SMf (published models of [1]) and SMf+G (Greedy on SMf); each compared with the model of [1] |
| `s04_kmin` | the minimum sound DFG: k_min and W\*(k_min) from the lexicographic model, confirmed by the fixed-budget model; the optima at k_min and the canonical optimum |
| `s04_kmin` (also) | the LP bound of the minimum-size model with and without the degree cuts |
| `s05_frontier` | the certified frontier W\*(k) from k_min up to the end of the wide knee window and the largest heuristic model; the knees k\*_3 (main window) and k\*_4 (wide window) with Kneedle, and the knee and the budgets solved by the bisection (`knees.csv`) |
| `s06_knee` | the knee DFGs OKnee3 (at k\*_3) and OKnee4 (at k\*_4): the canonical optimum at each knee and its optima |
| `s07_equal_budget` | the exact model at the edge count of every heuristic and its optima |
| `s08_fitness` | checks that every log induces its full DFG of [1]; counts the traces with directly repeated activities; fitness of every model and of the alternative optima, without the self-loops, the setting of the article (`fitness.csv`), and with them restored (`fitness_alt.csv`) |
| `s09_entropia` | entropy-based precision P_ent of the same models on the logs configured for it, in both settings |
| `s10_nesting` | the canonical optimum at every budget of the main knee window and whether consecutive optima are nested |
| `s11_analysis` | values per model, Wilcoxon–Holm comparisons of both knee DFGs with the heuristics (Holm over the five of each and over all ten), equal sizes, decomposition, dominance, robustness checks |
| `s12_fig_inputs` | the input files of the figures, checked for consistency |
| `s13_runtime` | solve times with and without the degree cuts at gap 0: Λ, the first stage of the two-stage alternative (Σx), the fixed budgets k_min and k\*_3; the heuristics G, TWE, TWE+G and SMf+G |
| `s14_tables_figures` | tables, numbers and figures, each table stored with its data |
| `s15_verify` | the gates below |

`s15_verify` checks: (1) the files of [1] against their SHA-256; (2) that every evaluated log induces
exactly its full DFG; (3) that G, TWE, TWE+G and SMf+G equal the models published with [1];
(4) that every exact model and every optimum found has the edge count of its budget and the
certified weight W\*(k), and is a sound spanning sub-DFG, and that the reported model is the
canonical one among the optima listed and no other optimum has its score; (5) that every frontier is consecutive,
strictly increasing and certified and starts at k_min; (6) that every quality value comes from
the current models and tool versions; (7) that every table and the file of numbers is its stored data
rendered again, that this data is what the results give when computed again, and that
every number listed in `config/article_macros.txt` is there; (8) the
consistency of the figure inputs; (9) that every timed run at gap 0 reached the certified W\*;
(10) that each knee DFG lies at the knee of its window of the frontier and that every window with
a knee has its knee DFG.

## Tables, numbers and figures

Stage `s14_tables_figures` writes to `results/pipeline/full/s14_tables_figures/`:

| Files | Content |
|---|---|
| `table_runtime` | solve times |
| `table_optima_comparison` | sizes of the heuristic DFGs and the minimum sound DFG |
| `table_equal_size` | optimal DFGs of equal size against the heuristics |
| `table_pareto_summary` | the frontiers, both knees, the windows and the bisection |
| `table_knee_comparison` | both knee DFGs against the heuristics |
| `numbers` | the single numbers quoted in the text, by name |
| `figures/fig_decomposition.pdf` | selection and budget shift |
| `figures/fig_equal_budget_a.pdf`, `_b.pdf` | equal sizes per log: (a) logs with P_ent, (b) the others (one file `fig_equal_budget.pdf` if all or none have P_ent) |
| `figures/fig_pareto_grid.pdf` | the exact frontiers and their knees |
| `figures/fig_knee_box.pdf` | the knee DFGs against the heuristics (box plots) |

Every table and the numbers are stored as data (`.json`) and typeset (`.tex`); the figures are
PDF files. `s15_verify` checks that every printed number is its stored value, rounded, and that
the stored data is what the results give.

The figure and the numbers of the illustrative example come from
`tests/data/illustrative_example/` (see its README): `tests/regression/test_illustrative_example.py`
recomputes them from the log, the quick mode of the pipeline computes them too (dataset
`illustrative-example`), `tools/illustrative_example/draw_figure.py` draws the panels.

One robustness check is a separate tool, run on the results of the full mode:
`tools/classifier_check/` evaluates the models of BPIC 2012 and BPIC 2017 with a second event
classifier (activity name plus lifecycle transition) and repeats the tests with those values.
The two scripts describe their use and their output; the output (`results/classifier/`) needs
the two event logs, is not stored in the repository and is not covered by the gates.

Where the enumeration of optima stops at its limit (BPIC 2011 and BPIC 2015), which optima are
listed follows the search path of the solver and can differ between machines. W\*(k) and the
canonical optimum do not depend on it, so only the bracketed ranges over the optima can differ.
The results of the article were computed on macOS (arm64).

## Configuration

`config/datasets.toml` lists the datasets, `config/experiment.toml` all parameters (solver
settings, limits of the enumeration of optima, the self-loops in the evaluated DFGs, Entropia
limits, seeds, timing protocol),
`config/checksums.sha256` the SHA-256 sums of the files of [1], `config/article_macros.txt` the
names of the numbers that stage `s14_tables_figures` must produce.

## Licence

GNU Affero General Public License v3.0 (`LICENSE`). Third-party material and its licences:
`THIRD_PARTY_NOTICES.md`. To cite this software, see `CITATION.cff`.
