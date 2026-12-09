"""Export the reported fits and size distributions as plain-text files."""

import csv
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


def _file_stem(index, name):
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip(".-_")[:100]
    return f"{index:03d}-{safe}" if safe else f"{index:03d}"


def _write_fit(path, dataset, fit):
    columns = np.column_stack((dataset["q"], dataset["intensity"], dataset["sigma"], fit["predicted"]))
    rms_residual = fit["mean_chi_square"] ** 0.5
    with path.open("w", encoding="ascii", newline="\n") as output:
        output.write(f"sExp iExp Err iFit // ChiExp = {rms_residual:.8g}\n")
        np.savetxt(output, columns, fmt="%.16e")


def _write_distribution(path, prop, pool, selected):
    selected_weights = {point["value"]: point["weight"] for point in selected}
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((f"{prop}_angstrom", "pool_fraction", "selected_fraction"))
        for point in pool:
            writer.writerow((point["value"], point["weight"], selected_weights.get(point["value"], 0.0)))


def _write_solutions(report, directory, solutions):
    for index, solution in enumerate(solutions, 1):
        target = directory / f"solution-{index:03d}"
        target.mkdir()
        for curve_index, (name, dataset) in enumerate(report["datasets"].items(), 1):
            path = target / f"{_file_stem(curve_index, name)}.fit"
            _write_fit(path, dataset, solution["fits"][name])
        for group_index, (name, properties) in enumerate(solution.get("distributions", {}).items(), 1):
            for prop, selected in properties.items():
                path = target / f"{_file_stem(group_index, name)}-{prop}.csv"
                _write_distribution(path, prop, report["pool_distributions"][name][prop], selected)


def export_report(report, directory):
    """Write the reported solutions to a new or empty destination."""
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f"Export destination must be a new or empty directory: {directory}")

    directory.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after all files are written.
    with TemporaryDirectory(prefix=".pyeom-export-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        if "results" in report:
            for result in report["results"]:
                target = staging / f"size-{result['ensemble_size']:03d}"
                target.mkdir()
                _write_solutions(report, target, result["solutions"])
        else:
            _write_solutions(report, staging, report["solutions"])
        if directory.is_dir():
            directory.rmdir()
        staging.rename(directory)
