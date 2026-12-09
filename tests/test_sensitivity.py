import json
from pathlib import Path

import numpy as np
import pytest

from pyeom import Dataset, FitProblem
from pyeom.cli import main
from pyeom.io import load_problem
from pyeom.optimizers.pymoo import PymooOptimizer
from pyeom.sensitivity import sweep_ensemble_sizes


DEMO = Path(__file__).resolve().parents[1] / "examples" / "ensemble-size" / "fit.json"


def test_exact_sweep_with_redundant_pool():
    problem, properties = load_problem(DEMO, ensemble_size=3)
    report = sweep_ensemble_sizes(problem, [10, 4, 3], runs=2, seed=81, properties=properties)
    assert problem.space.size == 3
    assert [item["ensemble_size"] for item in report["results"]] == [3, 4, 10]
    assert report["reference_ensemble_size"] == 3
    first, second, third = report["results"]
    for entry, expected in zip((first, second, third), (1/3, 1/2, 4/10)):
        solution, = entry["solutions"]
        assert solution["populations"]["shared"]["extended"] == pytest.approx(expected)
        assert solution["cluster_populations"]["shared"]["extended"] == pytest.approx(expected)
        assert solution["ensemble_counts"]["shared"]["effective_size"] == pytest.approx(
            1 / sum(weight ** 2 for weight in solution["populations"]["shared"].values())
        )
        search, repeat = entry["runs"]
        assert search["seed"] != repeat["seed"]
        assert search["search"]["trace"][0]["evaluations"] == search["search"]["evaluations"]
        assert search["search"]["method"] == "exhaustive"
    assert first["solutions"][0]["objectives"]["joint"] < second["solutions"][0]["objectives"]["joint"]
    distance = second["solutions"][0]["size_wasserstein_angstrom"]["shared"]["rg"]
    assert distance == pytest.approx(7 * (1/2 - 1/3))
    assert second["solutions"][0]["cluster_total_variation"]["shared"] == pytest.approx(1/2 - 1/3)


def test_pareto_preserves_objectives_and_seed_trajectory():
    problem, props = load_problem(DEMO, ensemble_size=4)
    options = dict(optimizer=PymooOptimizer(population=5, generations=3),
                   pareto=True, properties=props, seed=25, runs=1)
    a = sweep_ensemble_sizes(problem, [4, 5], **options)
    b = sweep_ensemble_sizes(problem, [5], **options)
    assert a["objective_groups"] == {"saxs": ["saxs"], "sans_40": ["sans_40"]}
    run_a, = a["results"][1]["runs"]
    run_b, = b["results"][0]["runs"]
    assert run_a["seed"] == run_b["seed"]
    assert run_a["solutions"] == run_b["solutions"]
    assert run_a["search"]["method"] == "nsga2"
    assert run_a["search"]["trace"] == run_b["search"]["trace"]
    assert run_a["search"]["evaluations"] > 0


def test_sweep_multiple_groups_and_optional_properties():
    x = np.array([0.01, 0.02, 0.03])
    profiles = np.array([[3, 2, 1], [3, 1, 0]])
    datasets = [
        Dataset(name, x, profile, np.ones(3), x, profiles, ("a", "b"), scale=1, ensemble=name)
        for name, profile in zip(("first", "second"), profiles)
    ]
    problem = FitProblem(datasets, 1)
    report = sweep_ensemble_sizes(problem, [2], runs=1)
    solution, = report["results"][0]["solutions"]
    assert solution["populations"] == {"first": {"a": 1}, "second": {"b": 1}}
    assert solution["objectives"]["joint"] == 0
    assert "distributions" not in solution


@pytest.mark.parametrize("sizes", [[], [0], [-2], [2.5], [True], [2, 2]])
def test_invalid_sweep_sizes(sizes):
    problem, _ = load_problem(DEMO, ensemble_size=1)
    with pytest.raises(ValueError, match="Ensemble sizes"):
        sweep_ensemble_sizes(problem, sizes)


def test_cli_sweep(tmp_path):
    destination = tmp_path / "export"
    output = destination / "sweep.json"
    assert main([str(DEMO), "--ensemble-sizes", "3", "4", "--runs", "1", "--pareto",
                 "--export-dir", str(destination), "-o", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["mode"] == "pareto"
    assert {item.name for item in destination.glob("size-*")} == {"size-003", "size-004"}
    assert list(destination.glob("size-004/solution-*/*-rg.csv"))
