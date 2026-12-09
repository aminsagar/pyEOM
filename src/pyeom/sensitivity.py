"""Compare fixed-size fits over a grid without selecting an optimal size."""

from importlib.metadata import version

import numpy as np
from scipy.stats import wasserstein_distance

from .optimizers import fit
from .optimizers.pymoo import PymooOptimizer
from .reporting import make_report, size_distributions


def validate_sizes(sizes):
    try:
        sizes = tuple(sizes)
    except TypeError as error:
        raise ValueError("Ensemble sizes must be a sequence of positive integers") from error
    if not sizes or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes):
        raise ValueError("Ensemble sizes must be positive integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("Ensemble sizes must be distinct")
    return sorted(sizes)


def _annotate(solution, properties):
    solution["ensemble_counts"] = {}
    clusters = {}
    for group, weights in solution["populations"].items():
        solution["ensemble_counts"][group] = {
            "unique_conformers": len(weights),
            "effective_size": 1 / sum(weight ** 2 for weight in weights.values()),
        }
        metadata = properties.get(group)
        if metadata and "cluster" in next(iter(metadata.values())):
            masses = {}
            for conformer, weight in weights.items():
                cluster = metadata[conformer]["cluster"]
                masses[cluster] = masses.get(cluster, 0.0) + weight
            clusters[group] = masses
    if clusters:
        solution["cluster_populations"] = clusters


def _wasserstein(distribution, reference):
    x, px = zip(*((item["value"], item["weight"]) for item in distribution))
    y, py = zip(*((item["value"], item["weight"]) for item in reference))
    return float(wasserstein_distance(x, y, px, py))


def _distance_to_reference(solution, references):
    sizes = {}
    for group, properties in solution.get("distributions", {}).items():
        if properties:
            sizes[group] = {
                prop: min(_wasserstein(points, other["distributions"][group][prop]) for other in references)
                for prop, points in properties.items()
            }
    clusters = {}
    for group, masses in solution.get("cluster_populations", {}).items():
        distances = []
        for other in references:
            reference = other["cluster_populations"][group]
            distances.append(sum(abs(masses.get(key, 0) - reference.get(key, 0))
                                 for key in masses.keys() | reference.keys()) / 2)
        clusters[group] = min(distances)
    if sizes:
        solution["size_wasserstein_angstrom"] = sizes
    if clusters:
        solution["cluster_total_variation"] = clusters


def _fit_size(problem, optimizer, *, properties, pareto, runs, seed):
    result = fit(problem, optimizer, pareto=pareto, runs=runs, seed=seed, diagnostics=True)
    report = make_report(problem, result, properties=properties)
    for solution in report["solutions"]:
        _annotate(solution, properties)
    for run, search in zip(report["runs"], result.runs):
        run["search"] = search.diagnostics
        run["objective_minima"] = dict(zip(result.objective_names, search.scores.min(axis=0).tolist()))
        for solution, candidate in zip(run["solutions"], search.candidates):
            solution["mean_chi_square"] = {
                name: curve.mean_chi_square for name, curve in problem.curve_fits(candidate).items()
            }
            if properties:
                solution["distributions"] = size_distributions(properties, solution["populations"])
            _annotate(solution, properties)
    return report


def sweep_ensemble_sizes(problem, sizes, *, optimizer=None, properties=None, pareto=False, runs=3, seed=0):
    """Return a report across sizes with per-run diagnostics and a common reference.

    Each size has independently derived seeds. Fit scores and structural
    distances describe the sampled ensembles; no size is automatically selected.
    """
    sizes = validate_sizes(sizes)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if optimizer is None:
        optimizer = PymooOptimizer()
    properties = properties or {}
    results = []
    for size in sizes:
        size_seed = int(np.random.SeedSequence([seed, size]).generate_state(1, dtype=np.uint64)[0])
        report = _fit_size(problem.with_ensemble_size(size), optimizer, properties=properties,
                           pareto=pareto, runs=runs, seed=size_seed)
        results.append({
            "ensemble_size": size,
            "seed": size_seed,
            "solutions": report["solutions"],
            "runs": report["runs"],
        })
    references = results[0]["solutions"]
    for result in results:
        for solution in result["solutions"]:
            _distance_to_reference(solution, references)


    objective_groups = problem.objective_groups if pareto else {"joint": [data.name for data in problem.datasets]}
    diagnostics = {
        "mode": "pareto" if pareto else "scalar",
        "seed": seed,
        "runs_per_size": runs,
        "objective_groups": objective_groups,
        "reference_ensemble_size": sizes[0],
        "distance_reference": "nearest merged solution at the smallest size",
        "q_unit": report["q_unit"],
        "datasets": report["datasets"],
        "results": results,
    }
    for dataset in problem.datasets:
        diagnostics["datasets"][dataset.name]["scale_setting"] = dataset.scale
        diagnostics["datasets"][dataset.name]["background_setting"] = dataset.background
    if isinstance(optimizer, PymooOptimizer):
        diagnostics["optimizer"] = {
            "backend": "pymoo", "version": version("pymoo"),
            "population": optimizer.population, "generations": optimizer.generations,
        }
    if "pool_distributions" in report:
        diagnostics["pool_distributions"] = report["pool_distributions"]
        diagnostics["length_unit"] = report["length_unit"]
    return diagnostics
