"""Experimental measurements and their associated conformer profile pools."""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike


def _array(values: ArrayLike, dimensions: int, label: str) -> np.ndarray:
    array = np.array(values, dtype=float, copy=True)
    if array.ndim != dimensions or not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be a nonempty, finite {dimensions}-D array")
    array.setflags(write=False)
    return array


def _q_grid(values: ArrayLike, label: str) -> np.ndarray:
    q = _array(values, 1, label)
    if q[0] < 0 or np.any(np.diff(q) <= 0):
        raise ValueError(f"{label} must be nonnegative and strictly increasing")
    return q


@dataclass(frozen=True)
class Dataset:
    """One experimental curve and a conformer-by-q profile matrix.

    Both q grids use inverse angstroms. A scale of None fits a nonnegative
    multiplier. A background of None fits an unrestricted constant.
    """

    name: str
    q: ArrayLike
    intensity: ArrayLike
    sigma: ArrayLike
    profile_q: ArrayLike
    profiles: ArrayLike
    conformer_ids: tuple[str, ...]
    kind: str = "saxs"
    ensemble: str = "shared"
    weight: float = 1.0
    scale: float | None = None
    background: float | None = 0.0
    metadata: Mapping = field(default_factory=dict)

    def __post_init__(self):
        ids = tuple(self.conformer_ids)
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.name, self.ensemble, *ids)):
            raise ValueError("Dataset names, ensemble names, and IDs must be nonempty strings")
        if self.kind not in {"saxs", "sans"}:
            raise ValueError(f"{self.name}: kind must be saxs or sans")
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError(f"{self.name}: conformer IDs must be nonempty and unique")
        q = _q_grid(self.q, "Experimental q")
        profile_q = _q_grid(self.profile_q, "Profile q")
        intensity = _array(self.intensity, 1, "Intensity")
        sigma = _array(self.sigma, 1, "Uncertainty")
        profiles = _array(self.profiles, 2, "Profiles")
        if q.shape != intensity.shape or q.shape != sigma.shape or np.any(sigma <= 0):
            raise ValueError(f"{self.name}: q, intensity and positive sigma must have equal lengths")
        if profiles.shape != (len(ids), len(profile_q)):
            raise ValueError(f"{self.name}: profile matrix shape must be (conformers, q points)")
        tolerance = 8 * np.finfo(float).eps * profile_q[-1]
        if q[0] < profile_q[0] - tolerance or q[-1] > profile_q[-1] + tolerance:
            raise ValueError(f"{self.name}: experimental q extends outside the profile grid")
        if not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"{self.name}: weight must be finite and positive")
        if self.scale is not None and (not np.isfinite(self.scale) or self.scale < 0):
            raise ValueError(f"{self.name}: scale must be finite and nonnegative")
        if self.background is not None and not np.isfinite(self.background):
            raise ValueError(f"{self.name}: background must be finite")
        for attr, value in (
            ("q", q), ("profile_q", profile_q), ("intensity", intensity),
            ("sigma", sigma), ("profiles", profiles), ("conformer_ids", ids),
        ):
            object.__setattr__(self, attr, value)
