# pyEOM user manual

## 1. Choose a fitting mode

pyEOM selects conformers from a supplied pool to explain small-angle X-ray or neutron scattering measurements. Each candidate ensemble predicts a curve by averaging the theoretical scattering intensities of its members.

| Goal | Mode |
|---|---|
| Fit one SAXS or SANS curve | Run the default genetic algorithm with one dataset. |
| Find one compromise across multiple curves | Run the default genetic algorithm with several datasets. Curves assigned to the same ensemble share conformer populations. |
| Examine trade-offs across datasets | Add `--pareto` to run NSGA-II. The report lists the nondominated ensembles found by the search. |
| Use different populations for different physical conditions | Give each condition a distinct `ensemble` name. |

## 2. Install and run the example

Use Python 3.11 or later. From a clone of the repository, run:

```sh
python -m pip install .
pyeom examples/saxs-sans/fit.json --runs 1 -o joint.json
pyeom examples/saxs-sans/fit.json --runs 1 --pareto -o pareto.json
```

The [synthetic example](../examples/saxs-sans/fit.json) has two conformers and six q points per dataset so you can inspect every input and output row. Its SAXS curve favors 75% compact, while its SANS curve favors 25% compact. The [joint report](../examples/saxs-sans/joint-report.json) selects 50% compact. The [Pareto report](../examples/saxs-sans/pareto-report.json) includes all three solutions. The workflow supports denser curves, larger pools, and different q grids.

## 3. Prepare the curves

Each dataset uses two CSV files:

- **Experimental curve.** Use the header `q,intensity,sigma`. Supply the measured intensity and its positive pointwise standard uncertainty.
- **Theoretical profiles.** Use a header such as `q,compact,extended` and one profile column per conformer. Use a unique conformer ID for each column and a common intensity normalization within the dataset. Preserve relative forward intensities when creating profiles.

The q values in each file must be finite, nonnegative, and strictly increasing. The theoretical grid must span the experimental grid. pyEOM interpolates each theoretical profile onto the experimental q points. Curves assigned to the same ensemble must have the same set of conformer IDs, but their column order and q grids can differ.

Prepare profiles upstream with the same scattering conditions as the measurements. For SANS, use a separate profile matrix for each solvent contrast and labeling scheme. Apply instrument-resolution smearing to the theoretical profiles if needed. To mix SAXS and SANS with shared weights, assign them the same ensemble when the measurements probe the same physical population.

## 4. Configure the fit

Save the configuration as JSON. File paths are relative to that configuration, regardless of the directory from which you run the command.

| Top-level field | Meaning |
|---|---|
| `ensemble_size` | Positive integer required for a fixed-size run unless `--ensemble-size` is supplied. Sets the number of draws in each ensemble. IDs can be repeated. With 20 draws, populations change in steps of 5 percentage points. |
| `datasets` | Required list of dataset objects. Each dataset has a unique name. |
| `objectives` | Optional map from objective names to lists of dataset names for Pareto mode. Each dataset must appear exactly once. The default gives each dataset its own objective. |
| `properties` | Optional map of ensemble name to conformer ID to `rg` and/or `dmax`, in angstroms. A nonempty `cluster` label enables cluster-population comparisons in a sweep. Supply each requested field for every conformer in the ensemble. |

| Dataset field | Meaning |
|---|---|
| `name`, `experiment`, `profiles` | Required name and the two input CSV paths. |
| `kind` | `saxs` (default) or `sans`. |
| `ensemble` | Name of the shared population, default `shared`. |
| `q_unit` | Experimental q unit, `A^-1` (default) or `nm^-1`. The report uses inverse angstroms. |
| `profile_q_unit` | Theoretical q unit. Defaults to the experimental q unit. |
| `weight` | Positive weight for the dataset's contribution to a scalar or grouped objective. Defaults to 1. |
| `scale` | `null` (default) fits a nonnegative multiplier. A nonnegative number fixes it. |
| `background` | 0 (default) applies no offset. A number fixes a constant offset. `null` fits an unconstrained constant offset. |
| `metadata` | Optional output annotations, such as the D₂O fraction and deuteration scheme. |

### Constant background and intensity scale

For each dataset, pyEOM models the observed intensity as

```text
prediction(q) = scale × ensemble_intensity(q) + background
```

A positive fixed background of 0.015 is equivalent to subtracting 0.015 from the observations before fitting. Use `"background": null` to estimate it jointly with the scale for each candidate. To keep absolute intensity calibration, set `"scale": 1`. The report records both values and retains the original measured intensities.

### Dataset scores

The per-dataset score is the mean squared standardized residual, χ²/N, where N is the number of measured points. A standardized residual is the observed intensity minus the prediction, divided by the reported uncertainty. This scoring assumes independent point errors. The default joint objective is the weighted mean of the per-dataset scores. With equal dataset weights, a denser q grid does not automatically give a dataset more influence.

In Pareto mode, each objective is either one dataset's score or the weighted mean of the datasets in its configured group. With both SAXS and SANS measurements, for example, `{"xray":["saxs"],"neutron":["sans_40","sans_100"]}` creates one objective per modality.

## 5. Control the search

| CLI option | Default | Effect |
|---|---|---|
| `--ensemble-size` | From the configuration | Number of conformer draws per ensemble. Overrides `ensemble_size` in the JSON. |
| `--ensemble-sizes K ...` | Off | Run a sensitivity sweep over the listed distinct positive sizes. |
| `--sweep-plots PATH` | Off | Save a PDF of the sweep diagnostics. |
| `--population` | 100 | Number of candidate ensembles targeted per generation. |
| `--generations` | 150 | Generation limit for each search. |
| `--runs` | 3 | Number of independent searches. |
| `--seed` | 0 | Base seed used to generate the individual run seeds. |
| `--pareto` | Off | Return nondominated solutions for at least two objectives. |
| `--output` / `-o` | Standard output | Write the JSON report to a file. |
| `--export-dir` | Off | Also write `.fit` files and size-distribution CSVs to a new or empty directory. |

If the whole candidate space fits in one population, pyEOM checks every ensemble. For larger spaces, use independent searches and look at whether scores and size distributions are stable across runs. A stochastic search can return different populations with similar fit quality.

### Ensemble-size sensitivity

In a sweep, pyEOM uses the same prepared datasets, profile pools, nuisance-parameter settings, and objective definitions at every size. Set `--population`, `--generations`, `--runs` and `--seed` as you would for a fixed-size fit. To run the included [example](../examples/ensemble-size/fit.json) and generate plots:

```sh
python -m pip install '.[plots]'
pyeom examples/ensemble-size/fit.json --ensemble-sizes 3 4 6 10 --runs 3 \
  --seed 81 -o sweep.json --sweep-plots sweep.pdf
pyeom examples/ensemble-size/fit.json --ensemble-sizes 3 4 6 10 --runs 3 \
  --seed 81 --pareto -o pareto-sweep.json --sweep-plots pareto-sweep.pdf
```

The example uses two conformers with identical scattering profiles and a third extended conformer. The synthetic curves prefer extended fractions of 0.37 and 0.46. Three draws allow an extended fraction of 1/3, while four draws allow 1/4 or 1/2. A larger K adds attainable weights only when its grid contains the smaller grid, as with K and 2K. Fit quality can vary between intermediate sizes even with exact search.

- `results` contains the merged solutions and the individual runs at each size. Each run records its seed, fit scores and populations, elapsed search time, objective evaluations, and a generation trace. The exact-search path reports its evaluation count at generation zero. Evolutionary evaluation counts come from the optimizer and exclude rescoring during report creation. Trace minima are recorded separately for each objective and may come from different solutions.
- Compare the unique conformer count with the effective size, (1 / \sum_i w_i^2). Ensemble size K is the number of draws, unique conformers count distinct IDs with positive weights, and effective size describes how evenly weights are shared. None of these counts identifies how many physical states are present.
- When size properties are supplied, compare the population-weighted (R_g) and (D_\mathrm{max}) distributions. The report includes one-dimensional Wasserstein distances in angstroms from each merged solution to the nearest distribution among the smallest-size solutions. If cluster labels are supplied, the report includes cluster fractions and the minimum total variation distance against the same reference set. A minimum is computed independently for each property and ensemble.
- In Pareto mode, compare fronts in their original objective coordinates. With `--export-dir`, the fit files and distribution CSVs are under `size-NNN/solution-NNN/`.

A grid such as `5 10 20 30 50 75 100` is a starting point for exploratory work. Compare independent runs and repeat with a larger search budget if their results vary. Similar scores across sizes may reflect search convergence, pool limitations, or uncertainty in the data or scattering model. Check whether the structural distributions are stable before interpreting a plateau.

## 6. Read the output

- `datasets` contains the original curves, uncertainties, dataset weights and ensemble names.
- `solutions` contains the best scalar solution or the combined nondominated front. Each solution contains objective scores and conformer populations by ensemble. Its `fits` object contains one entry per dataset with the scale, background, χ²/N, predicted values and standardized residuals. Predicted values align with the q grid in `datasets`.
- `runs` contains the seed and selected solutions for each independent search, so you can compare populations across runs.
- `pool_distributions` and per-solution `distributions` appear when structural properties are supplied. Pool values have equal probability per conformer. Solution probabilities follow the selected populations.

Plot measured and predicted intensity against q, then inspect the standardized residuals on the same grid. Similar scores can support several populations, so use reproducible changes in ensemble properties when drawing structural conclusions.

### Export to ATSAS and CSV

```sh
pyeom examples/saxs-sans/fit.json --runs 1 --export-dir results -o results/report.json
```

Each subdirectory corresponds to an entry in the JSON `solutions` list. `solution-001` is the first entry. With `--pareto`, each reported solution gets its own subdirectory.

- `001-saxs.fit` and `002-sans_40.fit` are whitespace-delimited profiles. Their columns are q in inverse angstroms, measured intensity, experimental uncertainty, and fitted intensity on the experimental grid. The fitted intensity includes the scale and background. The header's `ChiExp` is the root-mean-square standardized residual, or the square root of the JSON `mean_chi_square`. Load the `.fit` files in SASPLOT or pass them to DATCMP. [ATSAS fit files](https://biosaxs-com.github.io/atsas/latest/file-formats/fit.html)
- `001-shared-rg.csv` and `001-shared-dmax.csv` compare the pool and selected ensemble for each available property. Each row represents a distinct size in angstroms. The two fraction columns each sum to one, and sizes absent from the selected ensemble have a selected fraction of zero. The CSV preserves the original values so a spreadsheet or plotting program can use the same bin edges for both distributions. Supply `properties` in the configuration to produce these files.

## 7. Reproduce the public-data check

The [KinA–Sda SASBDB entry](https://www.sasbdb.org/data/SASDHY3/) includes one SAXS dataset and seven SANS contrasts. The [README's validation section](../README.md#validation) explains how to convert the deposited fit files to input CSVs and recover the reported scores. This check uses the deposited model as a single-conformer pool. Ensemble recovery and optimizer behavior are covered by the synthetic tests.

## 8. Use pyEOM from Python

Construct `Dataset` objects, pass them to `FitProblem`, and call `fit(problem)`. The [Python API example](../README.md#python-api) demonstrates the array format and how to recover populations. To integrate another optimizer, implement `search(problem, *, pareto, seed)` and return candidate index vectors. The scorer and ensemble encoding are shared across backends.

To compare draw counts from Python, import `sweep_ensemble_sizes` from `pyeom.sensitivity` and call `sweep_ensemble_sizes(problem, [5, 10, 20], runs=3, seed=81)`. Add `pareto=True` to return a front per size, and `properties=properties` to include structural comparisons.
