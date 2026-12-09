"""Vectorized scattering predictions and uncertainty-weighted scoring."""

from copy import copy
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from .data import Dataset
from .ensemble import EnsembleSpace


@dataclass(frozen=True)
class CurveFit:
    scale: float
    background: float
    mean_chi_square: float
    predicted: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class _PreparedDataset:
    data: Dataset
    columns: slice
    profiles: np.ndarray

    def fit(self, draws):
        dataset = self.data
        selected = draws[:, self.columns]
        # Accumulate by draw to avoid a population-by-ensemble-by-q temporary.
        mixture = self.profiles[selected[:, 0]].copy()
        for indices in selected[:, 1:].T:
            mixture += self.profiles[indices]
        mixture /= selected.shape[1]
        target = dataset.intensity
        sigma = dataset.sigma
        # Normalize the weights used in the regression; use the original
        # uncertainties when computing residuals.
        root_weight = np.min(sigma) / sigma
        weight = root_weight ** 2
        normalized = weight / np.sum(weight)
        scale = np.full(len(draws), dataset.scale if dataset.scale is not None else 0.0)
        background = np.full(len(draws), dataset.background if dataset.background is not None else 0.0)
        if dataset.background is None:
            # Center relative to a measured point to remove constant profiles exactly.
            reference = mixture[:, :1]
            shifted = mixture - reference
            mean_shifted = shifted @ normalized
            mean_mixture = reference[:, 0] + mean_shifted
            mean_target = target[0] + (target - target[0]) @ normalized
            design = shifted - mean_shifted[:, None]
            response = (target - target[0]) - (mean_target - target[0])
        else:
            design = mixture
            response = target - dataset.background
        if dataset.scale is None:
            weighted_design = design * root_weight
            numerator = weighted_design @ (response * root_weight)
            denominator = np.einsum("ij,ij->i", weighted_design, weighted_design)
            np.divide(numerator, denominator, out=scale, where=denominator > 0)
            np.maximum(scale, 0, out=scale)
        if dataset.background is None:
            background = mean_target - scale * mean_mixture
        predicted = scale[:, None] * mixture + background[:, None]
        residual = (target - predicted) / sigma
        return scale, background, predicted, residual, np.mean(residual ** 2, axis=1)


class FitProblem:
    """A collection of curves, shared populations, and optional Pareto objectives."""

    def __init__(
        self,
        datasets: Sequence[Dataset],
        ensemble_size: int,
        objectives: Mapping[str, Sequence[str]] | None = None,
    ):
        self.datasets = tuple(datasets)
        names = [dataset.name for dataset in self.datasets]
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide at least one dataset and give each dataset a unique name")
        ids_by_ensemble = {}
        for dataset in self.datasets:
            ids = ids_by_ensemble.setdefault(dataset.ensemble, dataset.conformer_ids)
            if set(ids) != set(dataset.conformer_ids):
                raise ValueError(f"{dataset.name}: conformer IDs must match within ensemble {dataset.ensemble}")
        self.space = EnsembleSpace(ids_by_ensemble, ensemble_size)
        group_indices = {name: index for index, name in enumerate(ids_by_ensemble)}
        prepared = []
        for dataset in self.datasets:
            index = group_indices[dataset.ensemble]
            rows = dict(zip(dataset.conformer_ids, dataset.profiles))
            profiles = np.stack([
                np.interp(dataset.q, dataset.profile_q, rows[conformer])
                for conformer in ids_by_ensemble[dataset.ensemble]
            ])
            prepared.append(_PreparedDataset(
                dataset, slice(index * ensemble_size, (index + 1) * ensemble_size), profiles
            ))
        self._prepared = tuple(prepared)
        self._weights = np.array([dataset.weight for dataset in self.datasets])
        self._groups = {}
        if objectives is None:
            objectives = {name: (name,) for name in names}
        assigned = []
        for label, members in objectives.items():
            if not isinstance(label, str) or not label.strip() or isinstance(members, str) or not members:
                raise ValueError("Each objective needs a name and a list of datasets")
            if any(member not in names for member in members):
                raise ValueError(f"Objective {label} references an unknown dataset")
            assigned.extend(members)
            self._groups[label] = [names.index(member) for member in members]
        if sorted(assigned) != sorted(names):
            raise ValueError("Pareto objectives must include each dataset exactly once")

    @property
    def objective_names(self):
        return tuple(self._groups)

    @property
    def objective_groups(self):
        return {name: [self.datasets[index].name for index in indices]
                for name, indices in self._groups.items()}

    def with_ensemble_size(self, size):
        """Reuse the prepared scattering matrices with a different draw count."""
        resized = copy(self)
        resized.space = replace(self.space, size=size)
        prepared = []
        for item in self._prepared:
            group = item.columns.start // self.space.size
            prepared.append(replace(item, columns=slice(group * size, (group + 1) * size)))
        resized._prepared = tuple(prepared)
        return resized

    def evaluate(self, candidates, *, pareto=False):
        draws = np.atleast_2d(candidates)
        if draws.ndim != 2 or draws.shape[1] != self.space.width or draws.dtype.kind not in "iu":
            raise ValueError("Expected a matrix of integer conformer draws")
        for index, ids in enumerate(self.space.conformer_ids.values()):
            block = draws[:, index * self.space.size:(index + 1) * self.space.size]
            if np.any(block < 0) or np.any(block >= len(ids)):
                raise ValueError("Conformer index outside its ensemble pool")
        scores = np.column_stack([item.fit(draws)[-1] for item in self._prepared])
        if not pareto:
            return np.average(scores, axis=1, weights=self._weights)[:, None]
        return np.column_stack([
            np.average(scores[:, columns], axis=1, weights=self._weights[columns])
            for columns in self._groups.values()
        ])

    def curve_fits(self, candidate):
        draws = np.asarray(candidate)
        self.space.weights(draws)  # Validate a single candidate before indexing the profiles.
        fits = {}
        for item in self._prepared:
            scale, background, predicted, residual, score = item.fit(draws[None, :])
            fits[item.data.name] = CurveFit(
                float(scale[0]), float(background[0]), float(score[0]), predicted[0], residual[0]
            )
        return fits
