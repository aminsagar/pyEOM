"""Build JSON-ready reports with predictions and discrete size distributions."""


def _distribution(metadata, weights, prop):
    masses = {}
    for conformer, weight in weights.items():
        value = metadata[conformer][prop]
        masses[value] = masses.get(value, 0.0) + weight
    return [{"value": value, "weight": mass} for value, mass in sorted(masses.items())]


def size_distributions(properties, populations):
    return {
        group: {
            prop: _distribution(metadata, populations[group], prop)
            for prop in sorted(next(iter(metadata.values())).keys() & {"rg", "dmax"})
        }
        for group, metadata in properties.items()
    }


def _candidate(problem, objective_names, candidate, scores):
    return {
        "objectives": dict(zip(objective_names, scores.tolist())),
        "populations": problem.space.weights(candidate),
    }


def make_report(problem, result, *, properties=None):
    properties = properties or {}
    report = {
        "ensemble_size": problem.space.size,
        "q_unit": "A^-1",
        "datasets": {
            dataset.name: {
                "kind": dataset.kind,
                "ensemble": dataset.ensemble,
                "weight": dataset.weight,
                "metadata": dict(dataset.metadata),
                "q": dataset.q.tolist(),
                "intensity": dataset.intensity.tolist(),
                "sigma": dataset.sigma.tolist(),
            }
            for dataset in problem.datasets
        },
        "solutions": [],
        "runs": [
            {
                "seed": run.seed,
                "solutions": [
                    _candidate(problem, result.objective_names, candidate, scores)
                    for candidate, scores in zip(run.candidates, run.scores)
                ],
            }
            for run in result.runs
        ],
    }
    for candidate, scores in zip(result.candidates, result.scores):
        solution = _candidate(problem, result.objective_names, candidate, scores)
        solution["fits"] = {
            name: {
                "scale": fit.scale,
                "background": fit.background,
                "mean_chi_square": fit.mean_chi_square,
                "predicted": fit.predicted.tolist(),
                "standardized_residual": fit.residual.tolist(),
            }
            for name, fit in problem.curve_fits(candidate).items()
        }
        report["solutions"].append(solution)

    if properties:
        report["length_unit"] = "angstrom"
        pool = {group: dict.fromkeys(metadata, 1 / len(metadata)) for group, metadata in properties.items()}
        report["pool_distributions"] = size_distributions(properties, pool)
        for solution in report["solutions"]:
            solution["distributions"] = size_distributions(properties, solution["populations"])
    return report
