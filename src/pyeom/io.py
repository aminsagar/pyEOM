"""Read a JSON fit configuration and its CSV inputs."""

import csv
from pathlib import Path
import json

import numpy as np

from .data import Dataset
from .scoring import FitProblem


_Q_UNITS = {"A^-1": 1.0, "nm^-1": 0.1}


def _table(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        header = [column.strip() for column in next(reader, [])]
        rows = [row for row in reader if row]
    if not header or not rows or any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path}: expected a CSV header and complete data rows")
    try:
        return header, np.asarray(rows, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: all data cells must be numeric") from error


def _q_factor(unit):
    if unit not in _Q_UNITS:
        raise ValueError(f"Unknown q unit {unit!r}. Use A^-1 or nm^-1")
    return _Q_UNITS[unit]


def _dataset(directory, config):
    options = dict(config)
    experiment = directory / options.pop("experiment")
    pool = directory / options.pop("profiles")
    header, measured = _table(experiment)
    if header != ["q", "intensity", "sigma"]:
        raise ValueError(f"{experiment}: expected columns q,intensity,sigma")
    header, theoretical = _table(pool)
    if header[0] != "q" or len(header) < 2:
        raise ValueError(f"{pool}: expected q followed by conformer IDs")
    q_unit = options.pop("q_unit", "A^-1")
    profile_q_unit = options.pop("profile_q_unit", q_unit)
    return Dataset(
        q=measured[:, 0] * _q_factor(q_unit),
        intensity=measured[:, 1],
        sigma=measured[:, 2],
        profile_q=theoretical[:, 0] * _q_factor(profile_q_unit),
        profiles=theoretical[:, 1:].T,
        conformer_ids=tuple(header[1:]),
        **options,
    )


def load_problem(path, *, ensemble_size=None):
    """Load the fit problem and properties, optionally overriding the ensemble size."""
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(config) - {"datasets", "ensemble_size", "objectives", "properties"}
    if unknown:
        raise ValueError(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
    if ensemble_size is None:
        if "ensemble_size" not in config:
            raise ValueError("Set ensemble_size in the configuration or use --ensemble-size")
        ensemble_size = config["ensemble_size"]
    datasets = [_dataset(path.parent, dataset) for dataset in config["datasets"]]
    problem = FitProblem(datasets, ensemble_size, config.get("objectives"))
    properties = config.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("Properties must map ensemble names to conformer metadata")
    for group, metadata in properties.items():
        if group not in problem.space.conformer_ids:
            raise ValueError(f"Properties reference unknown ensemble {group}")
        ids = problem.space.conformer_ids[group]
        if not isinstance(metadata, dict) or set(metadata) != set(ids):
            raise ValueError(f"Properties for {group} must list every conformer exactly once")
        for conformer, values in metadata.items():
            if not isinstance(values, dict) or set(values) - {"rg", "dmax", "cluster"}:
                raise ValueError(f"Properties for {conformer} may include rg, dmax and cluster")
            for prop, value in values.items():
                if prop == "cluster":
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Cluster for {conformer} must be a nonempty string")
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                    raise ValueError(f"Properties for {conformer} must be finite nonnegative lengths")
        if len({frozenset(values) for values in metadata.values()}) > 1:
            raise ValueError(f"Provide each structural property for all conformers in {group}")
    return problem, properties
