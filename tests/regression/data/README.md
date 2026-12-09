# Golden data for the regression tests

Several files below were produced by the code that preceded `dfgx` (the author's earlier
implementation, called "legacy" here; it is not part of this repository). The values are
fixed in these files, and the tests compare `dfgx` against them; how each file was made is
described below.

## `ref1_dfg_facts.csv`

Facts of the 13 real-life DFGs and the 2 synthetic examples of Chapela-Campa et al. [1]
(`data/dfgs/real-life/*-full.tgf`, `data/dfgs/synthetic/*.dgf`), as read by `dfgx.io.tgf`:

- `file_sha256`: SHA-256 of the input file; pins the files of [1].
- `n_vertices` (|V|, incl. the two terminals), `n_activities` (|V| − 2).
- `n_edges_with_loops` (|E| as in [1]), `n_self_loops`, `n_edges` (|E| without self-loops).
- `w_full_with_loops`, `w_full` (total weight without self-loops), `w_self_loops`.
- `n_edge_lines`, `n_duplicate_lines`: edge lines in the file and repeated lines.
- `source`, `sink`: terminal names; `sound`: soundness of the DFG without self-loops.
- `model_hash`, `model_hash_noloop`: SHA-256 of the canonical TGF (with and without loops).

Cross-checked independently of the reader of `dfgx`:

- the legacy reader gives the same vertex order and the same edge list (names, weights,
  order) for all files;
- `n_edges_with_loops` equals Table 2 of [1] for BPIC 2011 (4 295), BPIC 2015 (4 821),
  Sepsis (135) and Road Traffic (78);
- `w_self_loops` / `w_full_with_loops` were checked by hand for BPIC 2017
  (448 205 / 1 233 776) and Sepsis (1 034 / 16 264).

## `ref1_heuristic_models.csv`

The 65 heuristic models published by [1] (`data/paper-results/dfg/<algorithm>/<log>.tgf`,
5 algorithms × 13 logs): file SHA-256, edge lines, repeated lines, distinct edges,
self-loops, total weight and model hash. All 65 are sound, spanning subgraphs of the full
DFG and loop-free; only the 13 TWE files repeat lines (the two arborescences are
concatenated), e.g. 25 repeats for CCC 2019.

## `exact_fronts.csv`

Certified optima W*(k) (maximum total weight of a sound spanning sub-DFG with exactly k
edges, self-loops removed) for the 13 real-life DFGs, 1 161 budgets: every k from k_min
to min(2|V|, |E|). This covers the main knee window k_max = min(|E|, max(⌊1.5|V|⌋,
k_min + 5)) and the wide window 2(|V| − 1) on every log.

Computed with the legacy two-flow model (HiGHS, gap 0, every point certified
by the dual bound). Checks when the file was made:

- k runs without gaps from k_min, W* grows strictly with k, and the first row equals the
  k_min and W*(k_min) of the lexicographic model;
- 60 values of W* computed independently (at the heuristic sizes and at two further budgets
  per log) agree with the fronts.

The model of `dfgx` (`dfgx.exact.milp`) is tested against this file; the counts of optima
and the canonical optima quoted in `test_exact_fronts.py` were computed with `dfgx` and agree
with the counts found with the legacy model.

## `reported_optima.csv`

The model reported at k_min of each of the 13 logs, 13 rows. Computed with
`ExactModel.reported_optimum` and its default limits (at most 10 optima listed, 600 s of
enumeration), HiGHS 1.15.1, one thread:

- `w_star`: W*(k), equal to `exact_fronts.csv`;
- `n_optima`, `optima_complete`, `route`: exact count and `enumeration` where the listing
  finished; otherwise `second_stage` and `n_optima` = 10 listed (an eleventh optimum exists);
- `model_hash`: canonical TGF hash of the reported (canonical) model; the same on both
  routes (checked against complete enumeration in the unit tests);
- `n_optima_lower_bound`: only where the listing did not finish, a proven lower bound by
  construction (single swaps of equal-weight edges at independent positions of one
  optimum, every combination checked for size, weight and soundness). Not recomputed by the
  tests.

## `log_sizes.csv`

Sizes of the 13 logs, from sources older than `dfgx.frontier`: `V` (|V| with the terminals) and
`E` (|E| without self-loops) from `ref1_dfg_facts.csv`; `k_min`, the first budget of
`exact_fronts.csv`; `h_max`, the largest heuristic model of [1] (distinct edges; equal to the
maximum in `ref1_heuristic_models.csv`). The knee windows of `dfgx.frontier` are computed from
them; their half cases (1.5·|V| with odd |V|) are unit tests (`tests/unit/test_windows.py`).

## `quality_fitness_legacy.csv`

Fitness of the whole log of legacy models, computed by the legacy evaluator (pm4py
2.7.23.7, Python 3.9): 70 models on 9 logs (UTI, CCC 2019, Sepsis, BPIC 2020, BPIC 2012,
Hospital Billing, Road Traffic, BPIC 2015, BPIC 2011). `model_hash` is the canonical-TGF
hash of `dfgx`. The 52 legacy model files are in `models_legacy/`; the other 18 rows use the
models of [1] in `data/paper-results/dfg/`.

The evaluator of `dfgx` (`dfgx.quality`, pm4py 2.7.23.11, Python 3.14) gives the same fitness
of the whole log on all 70 within 1e-12; the tests also compare the mean fitness of the
traces (the measure of the article) with pm4py's own fitness of each trace. The event logs
are never committed; the tests skip a log that is missing from `data/event_logs` (or the
folder named by `DFGX_EVENT_LOGS`). CCC 2019 needs the lifecycle filter `complete` (its log
has a start and a complete event per activity instance).

## `entropia_legacy.csv`

Entropia precision (controlled partial matching, 3 skips) of legacy models, computed with
patch v2 of the eigenvalue solver and PNML written by pm4py: 47 models on the 6 logs whose
precision takes seconds to minutes (UTI, CCC 2019, Road Traffic, Sepsis, Hospital Billing,
BPIC 2020). Rows are matched to model files by model hash, as for
`quality_fitness_legacy.csv`.

With patch v3 and the deterministic PNML of `dfgx.quality.entropia` (and also with pm4py's
PNML) all 47 agree within 1e-12. The two values 0.0 in this set (the minimal optima of
Sepsis and Hospital Billing) are empty intersections (λ_INT = 0), reported with the status
`empty_intersection`.

## `stats_legacy_fitness.csv` and `stats_legacy_result.json`

Input and output of the legacy statistics script: the alignment fitness of the 8 legacy
models (the minimal optimum OM, two exact models at larger budgets that the script calls OK
and OR, and G, TWE, TWE+G, SMf, SMf+G) on the 13 logs (`old_pipeline_model_hash` is the
legacy model hash), and the script's JSON result (Friedman on 7 models without G, Nemenyi CD
with q typed in as 2.9487, OR vs 5 models with SciPy's Wilcoxon test, Holm, Cliff's delta).

`dfgx.stats` gives the same χ²_F (to 1e-13), mean ranks, Wilcoxon statistics, p-values and
Holm p-values (equal to the bit, all exact dyadic fractions) and median differences. The
critical difference differs by 3·10⁻⁴ because q now comes from the studentized range
distribution (2.94832). Cliff's delta and its intervals are not reproduced: the article uses
the rank-biserial correlation with a bootstrap over logs instead. The values come from the
legacy models and serve only this check.

## `models_legacy/`

The 52 legacy model files of `quality_fitness_legacy.csv` and `entropia_legacy.csv` (TGF).

## `figures_demo/`

Demo inputs of the figures: `datasets.csv`, `models.csv`, `equal_budget.csv` and
`pareto/<log>.csv` for 8 logs (UTI, Road Traffic, Sepsis, Hospital Billing, BPIC 2012,
BPIC 2017, CCC 2019, BPIC 2020); BPIC 2017 has no equal-budget rows, so the equal-budget
figures show 7. The values are legacy values (the solver's default optimum) with fronts from
an independent MILP; empty cells are deliberate. The reference model ``OPT_knee`` and its budget
``k_star`` are a legacy model at the budget ⌊1.18·k_min + ½⌋, not the knee of these fronts;
``k_max`` is a stand-in. They serve only the smoke
test of `dfgx.figures`: the figures and their CSV files equal those of the earlier figure
scripts on these data. The figures of the article are drawn from the inputs written by the
pipeline.
