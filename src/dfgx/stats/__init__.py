"""Statistics of the comparisons of the exact models with the heuristics of [1].

* :mod:`~dfgx.stats.friedman`: Friedman test with tie correction, Iman–Davenport F,
  Kendall's W, Nemenyi's critical difference;
* :mod:`~dfgx.stats.posthoc`: exact Wilcoxon signed-rank test (ties and zeros allowed, exact
  fractions), Holm's step-down correction;
* :mod:`~dfgx.stats.effect_sizes`: wins / ties / losses, median difference, matched-pairs
  rank-biserial correlation;
* :mod:`~dfgx.stats.bootstrap`: percentile intervals from resampling logs (pairs together)
  with a stable random stream;
* :mod:`~dfgx.stats.analysis`: a control model (a knee DFG) against the five heuristics of [1],
  as a JSON-ready dict;
* :mod:`~dfgx.stats.quality`: equal-budget comparisons, the cardinality/selection
  decomposition and dominance.
"""
from .analysis import CONTROLS, HEURISTICS, analysis, complete_blocks, knee_comparisons, write_json
from .bootstrap import Interval, bootstrap_indices, paired_bootstrap, percentile_interval
from .effect_sizes import PairedSummary, paired_summary, rank_biserial
from .friedman import FriedmanResult, friedman, nemenyi_cd
from .posthoc import SignedRankResult, holm, null_counts, signed_rank
from .quality import decomposition, dominance, equal_budget_stats, paired_gain
from .ranks import exact, median, midranks

__all__ = ["CONTROLS", "FriedmanResult", "HEURISTICS", "Interval", "PairedSummary", "SignedRankResult", "analysis",
           "bootstrap_indices", "complete_blocks", "knee_comparisons", "decomposition", "dominance", "equal_budget_stats", "exact", "friedman", "holm", "median", "midranks",
           "nemenyi_cd", "null_counts", "paired_bootstrap", "paired_gain", "paired_summary", "percentile_interval", "rank_biserial",
           "signed_rank", "write_json"]
