# `dfgx.report`: tables and numbers of the article

Every table and every number in the running text is generated. A generator computes the
table's data from the results (`data(...)`), writes LaTeX taking numbers only through
`Cells` (`render(cells)`), and `roundtrip.write` stores both `FILE.tex` and `FILE.json`.
`roundtrip.check` (gate 7 of the pipeline) confirms that the `.tex` is its data rendered
again, that no digit in it bypassed `Cells`, and that every number is its value rounded;
the gate also computes the data again from the results and compares it with the stored data.

## Tables

| Table | Generator | File | Input |
|---|---|---|---|
| minimum `tab:mwm_dfg_comparison` | `tables.optima` | `table_optima_comparison` | facts, heuristic sizes, k_min and the number of optima, ΔE and ΔE/k_min |
| runtime `tab:runtime_benchmark` | `tables.runtime` | `table_runtime` | solve times (s13, medians): Λ, Σx (first stage), k_min, the two-stage sum, k\*_3 with cuts at gap 0, speed-up of the cuts; LP gaps of the minimum-size model (s04) |
| equal size `tab:equal_size` | `tables.equal_size` | `table_equal_size` | OPT(k_H) against each heuristic: weight gap, fitness with Wilcoxon–Holm tests, precision described |
| knee `tab:knee_comparison` | `tables.comparison` | `table_knee_comparison` | the knee DFGs OPT(k\*_3) and OPT(k\*_4) against each heuristic: size, fitness with Wilcoxon–Holm tests (Holm over all ten), precision described |
| fronts `tab:pareto_summary` | `tables.pareto` | `table_pareto_summary` | certified fronts (`frontier.FrontInfo`), the knees k\*_3 and k\*_4, the budgets solved and the time for each window and for the bisection (s05) |

The pipeline (`python -m dfgx.pipeline`, stage `s14_tables_figures`) writes them with their data.

## Number formats (`fmt`)

Halves rounded away from zero on the exact value; thin-space digit groups from 1 000 (`525\,510`);
explicit signs in math mode (`$+3.2$`, `$-5.8$`); percentages from fractions (0.0349 with two places: `3.49\%`);
p-values with two significant digits, below 0.001 as `$2.4 \times 10^{-4}$`; solve times in the
text with two significant digits (`sig`);
percentage points (`pp`) as signed hundredths. A missing value is `---`.

## Macros (`numbers.tex`)

The builders compute complete families of numbers; `numbers.tex` keeps the macros listed in
`config/article_macros.txt`, the ones the text of the article uses (in the full mode every listed
macro must be computed). One `\newcommand` per number; names are letters only, CamelCase,
prefixed by the source. Tables and figures call the exact models OPT(k_min), OPT(k\*_3) and OPT(k\*_4)
(the knee DFGs) and OPT(k_H); macro names keep the short identifiers OM, OKnee3 and OKneeFour
(`\FitOKneeThreevsGPHolm`: Holm-corrected p of OPT(k\*_3) against G). Prefixes:

* `Front…`: fronts and knees (s05), e.g. `\FrontBudgetsTotal`, `\FrontMedianDkRel`; the frontier time
  (`\FrontWindowTotalMedian`, per log `\FrontWindowTotalBpicFifteen`; slugs in `datasets.py`);
* `Knee…`: position and prominence of the knee (`\KneePromMin`, `\KneePosMedian`);
* `Fit…`, `Prec…`: the comparisons with the heuristics for fitness and Entropia precision (s11):
  `\Fit<Control>vs<Model><Quantity>` (`\FitOKneeThreevsTWEGPHolm`, `\FitOKneeThreevsGWins`,
  `\FitOKneeThreevsGMedianDiff`); models without "+": `TWEG`, `SMfG`; descriptive values per model
  (`\FitOKneeThreeMean`, `\FitOMMedian`, `\FitOMMin`, `\FitOMMax`);
* `Eqb…`: equal sizes (s11), per metric and family (`\EqbFitTWEGWins`, `\EqbFitSMfMedianDiff`,
  `\EqbFitGPHolm` when testable, `\EqbPrecAllLosses`) and the relative weight gap
  (`\EqbWGapTWEMedian`);
* `Decomp…`: the decomposition F(OPT(k\*)) − F(H) into budget shift and selection per group of
  families (`Greedy` = G, TWE+G, SMf+G; `Plain` = TWE, SMf; `All`), e.g.
  `\DecompGreedySelectionMedian`, `\DecompPlainBudgetShiftMean`, and the gain OPT(k\*) − OPT(k_min)
  (`\DecompKminToKneeMedian`, `\DecompKminToKneeP`);
* `Dom…`: dominance of the heuristics by OPT(k_min), OPT(k\*) or either, on size and fitness (`Fit`) or
  also precision (`Prec`), e.g. `\DomPrecEitherDominated` of `\DomPrecEitherCases`;
* `Time…`: solve times (s13), e.g. `\TimeLexMax`, `\TimeLexUnderOne`, `\TimeCutsSpeedupMedian`,
  `\TimeCutsP`, `\TimeTwoStageRatioMax`, `\TimeHeurMax`; `Lp…`: LP bounds (s04);
* `Nest…`: non-nested consecutive optima (s10); `Loop…`: directly repeated activities and the
  other setting of the self-loops (in the article: with the self-loops of the full DFG restored); `Alt…`: the log-level fitness.

Macros expand to text-mode material: write `$k^* - k_{\min}$ = \FrontMedianDk{}`, not inside
math. A duplicate name stops LaTeX (`\newcommand`), which keeps names unique.
