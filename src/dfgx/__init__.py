"""dfgx: exact filtering of sound directly-follows graphs (DFGs).

Library for the article on exact MILP filtering of sound DFGs and for reproducing its
results. Layers: :mod:`dfgx.model` (data model), :mod:`dfgx.io` (file formats),
:mod:`dfgx.soundness`, :mod:`dfgx.heuristics` (baselines of [1]), :mod:`dfgx.exact`
(MILP on HiGHS), :mod:`dfgx.frontier` (certified front W*(k), the knee windows
and the knees), :mod:`dfgx.quality` (alignment fitness and Entropia precision on the
logs), :mod:`dfgx.stats` (Friedman, exact Wilcoxon, Holm, effect sizes and the comparisons of
the exact models with the heuristics), :mod:`dfgx.report` (tables and numbers of the article
with a round-trip check), :mod:`dfgx.figures` (the figures of the experimental section) and
:mod:`dfgx.pipeline` (the stages that produce the results, with manifests and gates).
"""

__version__ = "1.0.0"
