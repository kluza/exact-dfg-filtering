"""Configuration of the pipeline: ``config/datasets.toml`` and ``config/experiment.toml``.

TOML, read with the standard library (``tomllib``). A mode (``quick`` or ``full``) selects the
datasets and may override parameters (``[modes.quick.analysis]`` and the like); ``overrides``
(command line ``--set section.key=value``) come last. Paths are relative to the repository root.

Event logs: a ``log`` that is a bare file name is looked up in the event-log folder, which is
``data/event_logs`` or the folder named by the environment variable ``DFGX_EVENT_LOGS``; a
``log`` with a ``/`` is a path relative to the repository root.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

MODES = ("quick", "full")
GROUPS = ("real", "synthetic", "example")
LOGS_ENV = "DFGX_EVENT_LOGS"
LOGS_DEFAULT = "data/event_logs"


def event_logs_dir(root: str | Path) -> Path:
    """The folder of the event logs: ``$DFGX_EVENT_LOGS`` if set, else ``<root>/data/event_logs``."""
    env = os.environ.get(LOGS_ENV)
    return Path(env).expanduser().resolve() if env else Path(root) / LOGS_DEFAULT


SELF_LOOPS = ("none", "restore")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    id: str
    group: str                    # "real", "synthetic" or "example" (see config/datasets.toml)
    dfg: str                      # path of the full DFG
    smf: str                      # "published" or "ours"
    log: str | None = None        # file name in the event-log folder, or a path with "/"
    lifecycle: str | None = None

    def as_dict(self) -> dict:
        return {"id": self.id, "group": self.group, "dfg": self.dfg, "smf": self.smf, "log": self.log,
                "lifecycle": self.lifecycle}


@dataclass
class Config:
    root: Path
    mode: str
    datasets: list[Dataset]               # of the mode, in file order
    experiment: dict                      # with the mode's overrides applied
    checksums: dict[str, str] = field(default_factory=dict)   # relative path -> SHA-256
    overrides: dict = field(default_factory=dict)             # from the command line (--set)
    logs_dir: Path | None = None                              # folder of the event logs

    def __post_init__(self):
        if self.logs_dir is None:
            self.logs_dir = event_logs_dir(self.root)

    def section(self, name: str) -> dict:
        return self.experiment.get(name, {})

    def section_hash(self, *names: str) -> str:
        return digest({n: self.section(n) for n in names})

    def datasets_hash(self) -> str:
        return digest([d.as_dict() for d in self.datasets])

    def path(self, rel: str | Path) -> Path:
        return self.root / rel

    def log_path(self, ds: Dataset) -> Path | None:
        """The event log of ``ds`` (None if it has none); it need not exist."""
        if not ds.log:
            return None
        return self.root / ds.log if "/" in ds.log else self.logs_dir / ds.log

    def real(self) -> list[Dataset]:
        """The real-life logs: the statistics and the tables of the article."""
        return [d for d in self.datasets if d.group == "real"]

    def evaluated(self) -> list[Dataset]:
        """The datasets with an event log, whose models get fitness and precision: the real-life
        logs and the illustrative example."""
        return [d for d in self.datasets if d.log]


def digest(obj) -> str:
    """SHA-256 of the canonical JSON of ``obj``."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def parse_value(text: str):
    """A TOML value (``10``, ``1e-4``, ``true``, ``["a", "b"]``, ``"1.17"``); anything else as a string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def parse_overrides(items) -> dict:
    """``["entropia.enabled=false", ...]`` -> ``{"entropia.enabled": False, ...}``."""
    out = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or "." not in key:
            raise ConfigError(f"--set {item!r}: expected section.key=value")
        out[key.strip()] = parse_value(value.strip())
    return out


def _apply(experiment: dict, overrides: dict) -> dict:
    out = copy.deepcopy(experiment)
    for dotted, value in overrides.items():
        *path, key = dotted.split(".")
        node = out
        for part in path:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"--set {dotted}: {part} is not a section")
        node[key] = value
    return out


def read_checksums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            sha, rel = line.split(None, 1)
            out[rel.strip().lstrip("*")] = sha
    return out


def load(root: str | Path, mode: str = "full", config_dir: str = "config", overrides: dict | None = None) -> Config:
    root = Path(root).resolve()
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}")
    cdir = root / config_dir
    with open(cdir / "datasets.toml", "rb") as f:
        raw = tomllib.load(f)
    with open(cdir / "experiment.toml", "rb") as f:
        exp = tomllib.load(f)
    datasets = []
    for d in raw.get("dataset", []):
        unknown = set(d) - {"id", "group", "dfg", "smf", "log", "lifecycle"}
        if unknown:
            raise ConfigError(f"dataset {d.get('id')}: unknown keys {sorted(unknown)}")
        if d.get("group") not in GROUPS or d.get("smf") not in ("published", "ours"):
            raise ConfigError(f"dataset {d.get('id')}: group must be one of {GROUPS} and smf published/ours")
        if d.get("group") == "synthetic" and d.get("log"):
            raise ConfigError(f"dataset {d.get('id')}: the synthetic examples of [1] have no log")
        datasets.append(Dataset(d["id"], d["group"], d["dfg"], d["smf"], d.get("log"), d.get("lifecycle") or None))
    ids = [d.id for d in datasets]
    if len(set(ids)) != len(ids):
        raise ConfigError("duplicate dataset ids")
    modes = exp.pop("modes", {})
    m = modes.get(mode, {})
    sel = m.get("datasets", "all")
    if sel == "all":                      # the datasets of [1]; the illustrative example only when listed
        datasets = [d for d in datasets if d.group != "example"]
    else:
        missing = set(sel) - set(ids)
        if missing:
            raise ConfigError(f"mode {mode}: unknown datasets {sorted(missing)}")
        datasets = [d for d in datasets if d.id in set(sel)]
    experiment = _apply(_merge(exp, {k: v for k, v in m.items() if k != "datasets"}), overrides or {})
    sl = experiment.setdefault("evaluation", {}).setdefault("self_loops", "none")
    if sl not in SELF_LOOPS:
        raise ConfigError(f"evaluation.self_loops must be one of {SELF_LOOPS}")
    checks = read_checksums(cdir / "checksums.sha256") if (cdir / "checksums.sha256").exists() else {}
    return Config(root, mode, datasets, experiment, checks, dict(overrides or {}))
