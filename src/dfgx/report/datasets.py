"""Display names, domains and order of the datasets in the tables (keys: DFG file stems of [1]).

The 13 real-life logs are listed by increasing |V|, after the two synthetic examples of [1]; the
illustrative example of the article (quick mode only) comes first.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    key: str
    label: str
    domain: str
    group: str            # "example", "synthetic" or "real"
    slug: str = ""        # letters only, for the names of per-log macros (e.g. ``FrontWindowTotalBpicFifteen``)


DATASETS: dict[str, Dataset] = {d.key: d for d in [
    Dataset("illustrative-example", "Illustrative example", "Synthetic", "example", "Example"),
    Dataset("example-01", "Example 1", "Synthetic", "synthetic", "ExampleOne"),
    Dataset("example-02", "Example 2", "Synthetic", "synthetic", "ExampleTwo"),
    Dataset("Logboek-3-casus-UWI", "UTI Cases", "Healthcare", "real", "Uti"),
    Dataset("Road-Traffic-Fine-Management-Process", "Road Traffic Fines", "Public administration", "real", "Road"),
    Dataset("Sepsis-Cases-Event-Log", "Sepsis Cases", "Healthcare", "real", "Sepsis"),
    Dataset("Hospital-Billing-Event-Log", "Hospital Billing", "Healthcare", "real", "HospitalBilling"),
    Dataset("BPIC-2012", "BPIC 2012", "Finance", "real", "BpicTwelve"),
    Dataset("BPIC-2017-Application-log", "BPIC 2017", "Finance", "real", "BpicSeventeen"),
    Dataset("Conformance-Checking-Challenge-2019", "CCC 2019", "Medical training", "real", "Ccc"),
    Dataset("BPIC-2014-Detail-Incident-Activity", "BPIC 2014", "IT service management", "real", "BpicFourteen"),
    Dataset("BPIC-2018", "BPIC 2018", "Public administration", "real", "BpicEighteen"),
    Dataset("BPIC-2019", "BPIC 2019", "Procurement", "real", "BpicNineteen"),
    Dataset("BPIC-2020-Permit-Log", "BPIC 2020", "Travel administration", "real", "BpicTwenty"),
    Dataset("BPIC-2015-municipality-1", "BPIC 2015 (Mun.\\ 1)", "Public administration", "real", "BpicFifteen"),
    Dataset("BPIC-2011", "BPIC 2011 (Hospital Log)", "Healthcare", "real", "BpicEleven"),
]}
ORDER = list(DATASETS)
GROUP_TITLES = {"example": "Illustrative example of the article", "synthetic": "Synthetic examples of [1]",
                "real": "Real-life event logs"}


def ordered(keys) -> list[str]:
    """``keys`` in table order; unknown keys are refused."""
    keys = list(keys)
    unknown = [k for k in keys if k not in DATASETS]
    if unknown:
        raise KeyError(f"no display data for {unknown}")
    return sorted(keys, key=ORDER.index)
