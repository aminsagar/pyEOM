"""Generate PDF diagnostics from an ensemble-size sweep report."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _size_panel(axis, results, series):
    for label, read in series.items():
        points = [(result["ensemble_size"], value)
                  for result in results for value in read(result)]
        if points:
            sizes, values = zip(*points)
            axis.scatter(sizes, values, s=22, alpha=0.65, label=label)
    axis.set(xlabel="Ensemble draws", xticks=[result["ensemble_size"] for result in results])
    if axis.has_data():
        axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)


def _pages(pdf, results, panels):
    for title, ylabel, series in panels:
        figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
        _size_panel(axis, results, series)
        axis.set(title=title, ylabel=ylabel)
        pdf.savefig(figure)
        plt.close(figure)


def _save_front(pdf, results, objectives):
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    if len(objectives) == 2:
        for result in results:
            points = [[item["objectives"][name] for name in objectives] for item in result["solutions"]]
            x, y = zip(*points)
            axis.scatter(x, y, label=f'K = {result["ensemble_size"]}', alpha=0.75)
        axis.set(xlabel=objectives[0], ylabel=objectives[1])
    else:
        for result in results:
            color = None
            for index, item in enumerate(result["solutions"]):
                line, = axis.plot(
                    objectives, [item["objectives"][name] for name in objectives],
                    alpha=0.55, label=f'K = {result["ensemble_size"]}' if index == 0 else None,
                    color=color,
                )
                color = line.get_color()
        axis.set(ylabel="Objective score")
    axis.set_title("Nondominated solutions by ensemble size")
    axis.legend(frameon=False)
    pdf.savefig(figure)
    plt.close(figure)


def save_sweep_plots(report, path):
    """Write fit, ensemble composition and optional stability plots to a PDF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = report["results"]
    objectives = list(report["objective_groups"])
    counts = results[0]["solutions"][0]["ensemble_counts"]
    score_panels = [
        (f"{name}: objective minima by run", "Objective score", {
            name: lambda result, name=name: [run["objective_minima"][name] for run in result["runs"]]
        })
        for name in objectives
    ]
    count_panels = [
        (f"{group}: conformer counts across run solutions", "Conformers", {
            "Unique": lambda result, group=group: [
                item["ensemble_counts"][group]["unique_conformers"]
                for run in result["runs"] for item in run["solutions"]
            ],
            "Effective": lambda result, group=group: [
                item["ensemble_counts"][group]["effective_size"]
                for run in result["runs"] for item in run["solutions"]
            ],
        })
        for group in counts
    ]
    reference = results[0]["solutions"][0]
    stability_panels = [
        (f"{group}: size distance to K = {report['reference_ensemble_size']}", "Wasserstein distance (Å)", {
            prop: lambda result, group=group, prop=prop: [
                item["size_wasserstein_angstrom"][group][prop] for item in result["solutions"]
            ]
            for prop in properties
        })
        for group, properties in reference.get("size_wasserstein_angstrom", {}).items()
    ]
    cluster_panels = [
        (f"{group}: cluster population distance", "Total variation", {
            group: lambda result, group=group: [
                item["cluster_total_variation"][group] for item in result["solutions"]
            ]
        })
        for group in reference.get("cluster_total_variation", {})
    ]
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "sensitivity.pdf"
        with PdfPages(staged) as pdf:
            _pages(pdf, results, score_panels + count_panels + stability_panels + cluster_panels)
            if report["mode"] == "pareto":
                _save_front(pdf, results, objectives)
        staged.replace(path)
