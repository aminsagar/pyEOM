# pyEOM

pyEOM fits small-angle X-ray and neutron scattering curves with conformational ensembles. It uses a genetic algorithm for scalar fits and NSGA-II for Pareto fits. Both algorithms use pymoo and share the same population representation and scoring code.

See the [user manual](docs/manual.md) for a complete walkthrough, configuration reference, and report guide.

## Install and run

```sh
python -m pip install .
pyeom fit.json -o report.json --export-dir fit-files
pyeom fit.json --pareto -o pareto.json
```

Use `--runs`, `--seed`, `--population`, and `--generations` to control the search. The defaults are three independent runs, seed zero, a population of 100, and 150 generations. When all possible ensembles fit in one population, pyEOM evaluates the full search space. A Pareto report pools and filters the nondominated solutions returned by the independent runs.

Set `ensemble_size` in the JSON configuration or pass `--ensemble-size 20` on the command line. The flag takes precedence. With 20 draws, conformer populations change in steps of 5 percentage points.

Use `--ensemble-sizes 5 10 20 30` to compare several draw counts with the same inputs. The [ensemble-size sensitivity guide](docs/manual.md#ensemble-size-sensitivity) includes a reproducible example, an optional plot PDF, and guidance on interpreting the results.

The [SAXS/SANS example](examples/saxs-sans/fit.json) includes measured and theoretical CSVs for a synthetic two-conformer pool. Run it with `pyeom examples/saxs-sans/fit.json --runs 1`, or add `--pareto` to see the trade-off between the two experiments. The [joint report](examples/saxs-sans/joint-report.json) and [Pareto report](examples/saxs-sans/pareto-report.json) are included.

## Input

Save measurements as a CSV with columns `q,intensity,sigma`. Save theoretical profiles as a CSV with one row per q point and one column per conformer. For example, `q,conf_001,conf_002` describes a two-conformer pool. Each file needs a header, a strictly increasing q grid, and finite values. Measurement uncertainties must be positive.

A JSON configuration associates each measurement with its theoretical profiles. Paths are relative to the configuration file.

```json
{
  "ensemble_size": 10,
  "datasets": [
    {
      "name": "xray",
      "kind": "saxs",
      "experiment": "saxs_data.csv",
      "profiles": "saxs_profiles.csv",
      "ensemble": "sample"
    },
    {
      "name": "neutron_40",
      "kind": "sans",
      "experiment": "sans_40_data.csv",
      "profiles": "sans_40_profiles.csv",
      "ensemble": "sample",
      "q_unit": "nm^-1",
      "profile_q_unit": "A^-1",
      "background": null,
      "metadata": {"d2o_fraction": 0.4, "deuteration": "component A"}
    }
  ]
}
```

- Include one dataset for a single SAXS or SANS curve. For a joint fit, include any combination of SAXS and SANS datasets. Datasets with the same `ensemble` share populations and must supply the same conformer IDs. Column ordering may vary. The default ensemble name is `shared`. Use distinct ensemble names for independently populated conditions.
- Supply profiles calculated for each dataset’s contrast, labeling and solvent conditions. Supply instrument-resolution-smeared profiles where appropriate. Contrast metadata is carried into the report. Profile calculation, smearing, and conformer generation happen upstream.
- The default q unit is `A^-1`. The profile unit defaults to the experimental q unit. pyEOM converts both grids to inverse angstroms and linearly interpolates the profiles onto each experimental grid. Trim the experiment or extend the theoretical grid when the requested q range exceeds the profiles.
- Each population is the fraction of draws assigned to a conformer. Repeated IDs are allowed, so an ensemble size of 10 gives population increments of 0.1.
- A dataset's `scale` defaults to `null`, which fits a nonnegative intensity multiplier. `background` defaults to zero. Use `null` to fit a constant offset, or a number to fix the corresponding parameter. These parameters are solved by weighted least squares for each candidate.
- The scalar fit minimizes the weighted mean of the per-dataset mean squared standardized residuals, `chi-square / N`. Use `weight` to adjust the contribution of a dataset. The default is 1. Scores use the supplied point uncertainties and assume independent errors.
- Pareto mode uses one objective per dataset by default. To group datasets, add an `objectives` mapping such as `{"xray":["xray"], "neutron":["neutron_40","neutron_100"]}` to the configuration. Each group gets a weighted mean score. Groups must cover each dataset once.
- To export size distributions, add a `properties` mapping such as `{"sample":{"conf_001":{"rg":22.1,"dmax":64.0},"conf_002":{"rg":27.3,"dmax":79.0}}}`. Supply each requested property in angstroms for every conformer in that ensemble.

The JSON report contains the populated conformers, fitted curves on the experimental grids, fitted scales and backgrounds, standardized residuals, and individual search results with their seeds. Compare independent runs and the pool-versus-selected size distributions, especially when several ensembles yield similar fits.

Use `--export-dir` to also write one ATSAS-style `.fit` file per curve and one CSV per available size distribution. The [manual](docs/manual.md#export-to-atsas-and-csv) describes the file layout and columns.

## Python API

```python
from pyeom import Dataset, FitProblem, fit

dataset = Dataset(
    name="sample",
    q=[0.01, 0.02, 0.03],
    intensity=[10, 7, 3],
    sigma=[0.2, 0.2, 0.2],
    profile_q=[0.01, 0.02, 0.03],
    profiles=[[10, 6, 2], [10, 8, 4]],
    conformer_ids=("compact", "extended"),
)
problem = FitProblem([dataset], ensemble_size=2)
result = fit(problem)
print(problem.space.weights(result.candidates[0]))
```

A new optimizer implements `search(problem, *, pareto, seed)` and returns a matrix of candidate conformer indices. Call `problem.evaluate(candidates, pareto=...)` for scores. Columns are consecutive ensemble blocks in the order of `problem.space.conformer_ids`; each block uses zero-based indices into that ensemble's conformer IDs. The optimizer can reuse the sampling, crossover, mutation, and canonicalization methods on `problem.space`.

## Validation

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The test suite includes an exactly enumerable pool, seeded GA and NSGA-II runs, synthetic SAXS and multi-contrast SANS mixtures, and a CLI round trip.

A public-data scoring check used the deposited KinA–Sda model and its fitted curves for one SAXS dataset and seven SANS contrasts. To reproduce the check, extract `Model/SC_4tr-*.fit` from `KinA-Sda_SANS.zip` inside the SASDHY3 archive. Use `sExp`, `iExp`, and `Err` as the measurement columns and `sExp` and `iFit` as the single model profile. Omit the trailing zero-filled row in the SAXS file. Set `ensemble_size` to 1 and fix each scale to 1 and background to 0 because these profiles are already fitted. The square root of each reported mean chi-square agrees with the corresponding deposited `ChiExp` to within 0.02. This check exercises scoring with experimental data and a single model. Ensemble recovery from a conformer pool is covered by the synthetic tests. [SASBDB KinA–Sda study](https://www.sasbdb.org/project/935/) · [Deposition paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9912924/)

## License

pyEOM is available under the [MIT License](LICENSE).
