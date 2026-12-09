"""Command-line entry point for fitting and exporting a report."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .export import export_report
from .io import load_problem
from .optimizers import fit
from .reporting import make_report


def _write_report(path, output):
    if path is None:
        sys.stdout.write(output)
        return
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(output)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit conformer ensembles to SAXS and SANS data")
    parser.add_argument("config", type=Path, help="JSON fit configuration")
    parser.add_argument("-o", "--output", type=Path, help="JSON report path (default: stdout)")
    parser.add_argument("--export-dir", type=Path, help="write ATSAS .fit files and size-distribution CSVs")
    parser.add_argument("--pareto", action="store_true", help="use NSGA-II and return a Pareto front")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--ensemble-size", type=int, help="number of conformer draws per ensemble (overrides config)")
    sizes.add_argument("--ensemble-sizes", type=int, nargs="+", metavar="K", help="compare sizes in a sensitivity sweep")
    parser.add_argument("--sweep-plots", type=Path, metavar="PDF", help="save sensitivity plots as a PDF")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=150)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.sweep_plots is not None and args.ensemble_sizes is None:
        parser.error("--sweep-plots requires --ensemble-sizes")
    try:
        from .optimizers.pymoo import PymooOptimizer

        optimizer = PymooOptimizer(args.population, args.generations)
        options = {"pareto": args.pareto, "runs": args.runs, "seed": args.seed}
        if args.ensemble_sizes is None:
            problem, properties = load_problem(args.config, ensemble_size=args.ensemble_size)
            result = fit(problem, optimizer, **options)
            report = make_report(problem, result, properties=properties)
        else:
            from .sensitivity import sweep_ensemble_sizes, validate_sizes

            grid = validate_sizes(args.ensemble_sizes)
            problem, properties = load_problem(args.config, ensemble_size=grid[0])
            report = sweep_ensemble_sizes(problem, grid, optimizer=optimizer, properties=properties, **options)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.export_dir is not None:
            export_report(report, args.export_dir)
        if args.sweep_plots is not None:
            from .sweep_plots import save_sweep_plots

            save_sweep_plots(report, args.sweep_plots)
        _write_report(args.output, output)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(2, f"pyeom: {error}\n")
    return 0
