# Illustrative example of the article

A small synthetic event log (36 traces, 6 variants, 9 activities), written for this repository,
whose DFG shows on one page what the article measures on the real-life logs: no heuristic
reaches the minimum, each keeps less weight than the optimum with as many edges, and the two
knees of the exact frontier are one edge apart.

| File | Content |
|---|---|
| `illustrative_example_log.xes` | the event log; the only log in the repository |
| `illustrative_example.tgf` | its DFG (written from the log), the input of the pipeline |
| `illustrative_example.json` | its DFG, the exact frontier, the budgets (k_min = 11; the knees k\*_3 = 13 in the window [11, 16] and k\*_4 = 14 in the window [11, 20]), the models of the five heuristics and the canonical optima with their weight, fitness and P_ent, and the layout of the drawing |

`tests/regression/test_illustrative_example.py` recomputes every value of the JSON file with
`dfgx` from the log (P_ent only when Entropia is installed, see the main README), so the example
is also a quick end-to-end test that needs no other event log:

```
uv run pytest tests/regression/test_illustrative_example.py
```

The quick mode of the pipeline has the example as the dataset `illustrative-example` (group
`example`): every stage computes it like a log of [1], without the comparison with the models of
[1] and outside the statistics; `tests/pipeline/test_quick.py` checks its values against the JSON
file. The tables of the article show the real-life logs only, so the example is not in them.

`tools/illustrative_example/draw_figure.py` draws the ten panels of the figure from the JSON
file (into `results/illustrative/`). It sets the text with LaTeX (packages `amssymb` and
`cm-super`); `--no-tex` draws without LaTeX, with similar fonts.

The numbers in the text of the example and in the captions of the figure (W, F, P_ent of every
panel) are the values of `illustrative_example.json`, rounded to three decimals.
