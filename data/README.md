# Data

## Files of [1] (in this repository)

[1] D. Chapela-Campa, M. Dumas, M. Mucientes, M. Lama. *Efficient edge filtering of
directly-follows graphs for process mining.* Information Sciences 610 (2022) 830–846.

| Folder | Content |
|---|---|
| `dfgs/real-life/` | the full directly-follows graphs (DFGs) of the 13 real-life event logs used in [1] (TGF) |
| `dfgs/synthetic/` | the two synthetic examples of [1] (DGF; in [1] they are directly in `dfgs/`) |
| `paper-results/dfg/` | the models of the five heuristics of [1] for the 13 logs (TGF), one folder per heuristic |

These files are copied unchanged from <https://github.com/david-chapela/dfg-edge-filtering>,
commit `d73d1f3`, under the MIT licence of that repository (`LICENSE-dfg-edge-filtering.txt`).
Their SHA-256 sums are pinned in `config/checksums.sha256`; stage `s01_data` of the pipeline
checks them before anything else runs.

All structural results (minimum sound DFGs, fronts, budgets, heuristic models) are computed from
these DFGs. The TWE files of [1] list some edges twice; the pipeline counts every edge once.

## Event logs (not in this repository)

The event logs are needed only for the quality measures (fitness and precision; stages
`s08_fitness` and `s09_entropia`). They are not redistributed here. Put them in
`data/event_logs/` (a folder or a symbolic link; it is not tracked by git), or in any folder
named by the environment variable `DFGX_EVENT_LOGS`, under the names that
`config/datasets.toml` expects:

| Dataset (id in `config/datasets.toml`) | Expected file |
|---|---|
| `Logboek-3-casus-UWI` (UTI Cases) | `UTI_Cases.xes` |
| `Road-Traffic-Fine-Management-Process` | `Road_Traffic.xes` |
| `Sepsis-Cases-Event-Log` | `Sepsis_Cases.xes` |
| `Hospital-Billing-Event-Log` | `Hospital_Billing.xes` |
| `BPIC-2012` | `BPIC_2012.xes` |
| `BPIC-2017-Application-log` | `BPIC_2017.xes.gz` |
| `Conformance-Checking-Challenge-2019` | `CCC_2019.xes` |
| `BPIC-2014-Detail-Incident-Activity` | `BPIC_2014.xes` |
| `BPIC-2018` | `BPIC_2018.xes` |
| `BPIC-2019` | `BPIC_2019.xes` |
| `BPIC-2020-Permit-Log` | `BPIC_2020.xes` |
| `BPIC-2015-municipality-1` | `BPIC_2015_Mun1.xes` |
| `BPIC-2011` | `Hospital_Log_2011.xes` |

Without the logs the pipeline still runs: the structural stages are computed, the quality
stages report the missing logs and leave them out, and `s15_verify` lists them (in the `full` mode
the results are then incomplete and `s15_verify` fails).

`event_logs.sha256` lists the SHA-256 sums of the files used for the article:

```
cd data/event_logs && shasum -a 256 -c ../event_logs.sha256
```

Before computing any measure, the pipeline checks that each log induces exactly the full DFG of
[1] (same edges, same weights); a log that does not is reported and left out.

Two logs need preparation so that they induce the DFG of [1]:

- **UTI Cases** (`Logboek-3-casus-UWI`, 4TU.ResearchData, doi:10.4121/12826727): in [1] a case is
  a patient, not an admission; re-admissions of a patient form one trace.
- **CCC 2019**: only `complete` events (`lifecycle = "complete"` in `config/datasets.toml`), and
  within a trace the events ordered by their end time with seconds (column `END` of the CSV
  release of the log), ties in the order of the file. The XES release has minute timestamps,
  which leave the order of many events undefined.

The prepared logs of UTI Cases and CCC 2019 are available from the author on request.

The only event log in the repository is the small synthetic log of the illustrative example of
the article (`tests/data/illustrative_example/`), written for this repository; the tests use it
when the logs above are not available.
