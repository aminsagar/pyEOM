import csv
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from pyeom import Dataset, FitProblem, fit
from pyeom.cli import main
from pyeom.optimizers.pymoo import PymooOptimizer


Q = np.array([0.01, 0.02, 0.03, 0.04])
PROFILES = np.array([[10, 6, 3, 1], [10, 7, 5, 3], [10, 8, 7, 5]], dtype=float)
IDS = ("compact", "intermediate", "extended")


def dataset(name, target, *, profiles=PROFILES, ids=IDS, q=Q, profile_q=Q, **options):
    return Dataset(name, q, target, np.full(len(q), 0.2), profile_q, profiles, ids, **options)


def test_joint_fit_with_sans_contrast_metadata_and_reordered_profiles():
    target = (2 * PROFILES[0] + PROFILES[2]) / 3
    saxs = dataset("xray", 1.2 * target)
    q_sans = np.array([0.015, 0.025, 0.035])
    neutron = PROFILES ** 2
    contrast = (2 * neutron[0] + neutron[2]) / 3
    sans = dataset(
        "neutron", 0.25 * np.interp(q_sans, Q, contrast) + 1.3,
        q=q_sans, profiles=neutron[::-1], ids=IDS[::-1], kind="sans",
        background=None, metadata={"d2o_fraction": 0.4},
    )
    other_contrast = np.array([[19, 12, 9, 6], [17, 16, 11, 9], [16, 12, 7, 5]])
    other = dataset(
        "neutron_2", (2 * other_contrast[0] + other_contrast[2]) / 3,
        profiles=other_contrast, kind="sans", metadata={"d2o_fraction": 1.0},
    )
    for datasets in ([saxs], [sans], [sans, other], [saxs, sans, other]):
        problem = FitProblem(datasets, 3)
        result = fit(problem)
        assert problem.space.weights(result.candidates[0]) == {
            "shared": {"compact": 2 / 3, "extended": 1 / 3}
        }
        assert result.scores[0, 0] < 1e-24
    fits = problem.curve_fits(result.candidates[0])
    assert fits["neutron"].scale == pytest.approx(0.25)
    assert fits["neutron"].background == pytest.approx(1.3)
    assert fits["xray"].scale == pytest.approx(1.2)


def test_pareto_front_matches_enumeration():
    problem = FitProblem([
        dataset("xray", PROFILES[0], scale=1),
        dataset("neutron", PROFILES[2], scale=1, kind="sans"),
    ], 4)
    candidates = np.array(list(itertools.combinations_with_replacement(range(3), 4)))
    scores = problem.evaluate(candidates, pareto=True)
    exact = {
        tuple(candidate) for candidate, score in zip(candidates, scores)
        if not any(np.all(other <= score) and np.any(other < score) for other in scores)
    }
    result = fit(problem, pareto=True)
    assert len(exact) > 1
    assert {tuple(candidate) for candidate in result.candidates} == exact


def test_actual_genetic_search_is_seeded_and_recovers_best_candidate():
    target = PROFILES[2]
    problem = FitProblem([dataset("xray", target, scale=1)], 12)
    optimizer = PymooOptimizer(population=20, generations=50)
    result = fit(problem, optimizer, seed=15, runs=2)
    repeat = fit(problem, optimizer, seed=15, runs=2)
    np.testing.assert_array_equal(result.candidates, repeat.candidates)
    np.testing.assert_array_equal(result.scores, repeat.scores)
    np.testing.assert_array_equal(result.candidates[0], np.full(12, 2))
    assert result.scores[0, 0] == 0

    pareto = FitProblem([
        dataset("xray", PROFILES[0], scale=1),
        dataset("neutron", PROFILES[2], scale=1, kind="sans"),
    ], 12)
    front = fit(pareto, optimizer, pareto=True, seed=15)
    assert len(front.candidates) > 1
    assert np.min(front.scores, axis=0) == pytest.approx([0, 0])
    assert all(
        not any(np.all(other <= point) and np.any(other < point) for other in front.scores)
        for point in front.scores
    )


def test_independent_ensembles_and_grouped_objectives():
    problem = FitProblem([
        dataset("one", PROFILES[0], scale=1, ensemble="condition_1", weight=3),
        dataset("two", PROFILES[0] + 0.2, scale=1, ensemble="condition_1"),
        dataset("three", PROFILES[2], scale=1, ensemble="condition_2"),
    ], 1, {"first": ["one", "two"], "second": ["three"]})
    result = fit(problem, pareto=True)
    assert problem.space.weights(result.candidates[0]) == {
        "condition_1": {"compact": 1.0}, "condition_2": {"extended": 1.0},
    }
    np.testing.assert_allclose(result.scores[0], [0.25, 0.0])


def test_nonnegative_scale_and_constant_profile():
    observed = np.array([2, 3, 4, 5.])
    input_curve = dataset("xray", observed, background=None)
    constant = dataset("constant", observed, profiles=np.full((3, 4), 12.34), background=None)
    problem = FitProblem([input_curve, constant], 1)
    for result in problem.curve_fits([0]).values():
        assert result.scale == 0
        assert result.background == pytest.approx(np.mean(observed))


def test_input_validation():
    with pytest.raises(ValueError, match="outside the profile grid"):
        dataset("xray", PROFILES[0], q=Q + 0.05)
    with pytest.raises(ValueError, match="IDs must match"):
        FitProblem([
            dataset("xray", PROFILES[0]),
            dataset("sans", PROFILES[0], kind="sans", ids=("a", "b", "c")),
        ], 3)
    with pytest.raises(ValueError, match="exactly once"):
        FitProblem([dataset("xray", PROFILES[0])], 3, {"empty": ["xray", "xray"]})


def test_cli_reports_fits_and_distributions(tmp_path, monkeypatch):
    np.savetxt(tmp_path / "measured.csv", np.column_stack((Q * 10, PROFILES[0], np.ones(4))),
               delimiter=",", header="q,intensity,sigma", comments="")
    np.savetxt(tmp_path / "profiles.csv", np.column_stack((Q, PROFILES.T)),
               delimiter=",", header="q," + ",".join(IDS), comments="")
    config = {
        "ensemble_size": 1,
        "datasets": [{
            "name": "sample", "experiment": "measured.csv", "profiles": "profiles.csv",
            "q_unit": "nm^-1", "profile_q_unit": "A^-1", "scale": 1,
        }],
        "properties": {"shared": {name: {"rg": index + 10} for index, name in enumerate(IDS)}},
    }
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "report.json"
    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    monkeypatch.chdir(tmp_path.parent)
    assert main([str(path), "-o", str(output), "--export-dir", str(export_dir)]) == 0
    report = json.loads(output.read_text())
    assert report["solutions"][0]["fits"]["sample"]["mean_chi_square"] < 1e-24
    assert report["solutions"][0]["distributions"]["shared"]["rg"] == [
        {"value": 10, "weight": 1.0}
    ]
    assert len(report["pool_distributions"]["shared"]["rg"]) == 3
    solution = export_dir / "solution-001"
    with (solution / "001-sample.fit").open() as file:
        assert file.readline().split()[:4] == ["sExp", "iExp", "Err", "iFit"]
        np.testing.assert_allclose(
            np.loadtxt(file), np.column_stack((Q, PROFILES[0], np.ones(len(Q)), PROFILES[0]))
        )
    with (solution / "001-shared-rg.csv").open(newline="") as file:
        distribution = list(csv.DictReader(file))
    assert [float(row["rg_angstrom"]) for row in distribution] == [10.0, 11.0, 12.0]
    assert [float(row["selected_fraction"]) for row in distribution] == [1.0, 0.0, 0.0]
    assert sum(float(row["pool_fraction"]) for row in distribution) == pytest.approx(1.0)


def test_pareto_exports_all_curves_and_properties(tmp_path):
    config = Path(__file__).resolve().parents[1] / "examples" / "saxs-sans" / "fit.json"
    output = tmp_path / "export"
    report_path = output / "report.json"
    args = [str(config), "--pareto", "--runs", "1", "--export-dir", str(output), "-o", str(report_path)]
    assert main(args) == 0
    saved_report = report_path.read_text()
    report = json.loads(saved_report)
    assert len(report["solutions"]) == 3
    for index, solution in enumerate(report["solutions"], 1):
        folder = output / f"solution-{index:03d}"
        assert {path.name for path in folder.iterdir()} == {
            "001-saxs.fit", "002-sans_40.fit", "001-shared-rg.csv", "001-shared-dmax.csv"
        }
        assert np.loadtxt(folder / "002-sans_40.fit", skiprows=1)[:, 3] == pytest.approx(
            solution["fits"]["sans_40"]["predicted"]
        )
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert report_path.read_text() == saved_report


@pytest.mark.parametrize("configured_size", [4, None])
def test_cli_ensemble_size_override(tmp_path, capsys, configured_size):
    example = Path(__file__).resolve().parents[1] / "examples" / "saxs-sans" / "fit.json"
    config = json.loads(example.read_text())
    for dataset in config["datasets"]:
        for field in ("experiment", "profiles"):
            dataset[field] = str(example.parent / dataset[field])
    if configured_size is None:
        del config["ensemble_size"]
    else:
        config["ensemble_size"] = configured_size
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(config))
    assert main([str(path), "--ensemble-size", "1", "--runs", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ensemble_size"] == 1
    assert list(report["solutions"][0]["populations"]["shared"].values()) == [1.0]
