"""The stages of the pipeline, in their order (the order of their numbers).

Each stage module has ``NAME``, ``DEPENDS`` (stages whose outputs it reads), ``CONFIG``
(sections of ``experiment.toml`` it reads), ``VERSION``, ``inputs(ctx)`` (data files whose
hashes enter its key), ``run(ctx, out)`` and optionally ``key_extra(ctx)`` (more parts of
its key, e.g. the Entropia installation) and ``CODE_EXTRA`` (code it uses without importing
it, see :func:`dfgx.pipeline.manifest.code_files`). The solve times (s13) come last before the
tables and figures, to be measured on a quiet machine.
"""
from . import (
    s01_data,
    s02_facts,
    s03_heuristics,
    s04_kmin,
    s05_frontier,
    s06_knee,
    s07_equal_budget,
    s08_fitness,
    s09_entropia,
    s10_nesting,
    s11_analysis,
    s12_fig_inputs,
    s13_runtime,
    s14_tables_figures,
    s15_verify,
)

_MODULES = (s01_data, s02_facts, s03_heuristics, s04_kmin, s05_frontier, s06_knee, s07_equal_budget, s08_fitness,
            s09_entropia, s10_nesting, s11_analysis, s12_fig_inputs, s13_runtime, s14_tables_figures, s15_verify)
STAGES = {m.NAME: m for m in _MODULES}
ORDER = [m.NAME for m in _MODULES]

for _m in _MODULES:
    for _d in _m.DEPENDS:
        assert ORDER.index(_d) < ORDER.index(_m.NAME), f"{_m.NAME} depends on the later stage {_d}"
