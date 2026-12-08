"""Optimizer interface and repeatable multi-start fitting."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..scoring import FitProblem


class Optimizer(Protocol):
    def search(self, problem: FitProblem, *, pareto: bool, seed: int) -> np.ndarray:
        """Return a matrix of candidates in the problem's ensemble encoding."""
        ...


@dataclass(frozen=True)
class SearchRun:
    seed: int
    candidates: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class FitResult:
    objective_names: tuple[str, ...]
    candidates: np.ndarray
    scores: np.ndarray
    runs: tuple[SearchRun, ...]


def nondominated(scores):
    """Identify points for which no other point improves one objective without loss."""
    keep = np.ones(len(scores), dtype=bool)
    for index, score in enumerate(scores):
        if keep[index]:
            keep[np.all(score <= scores, axis=1) & np.any(score < scores, axis=1)] = False
    return keep


def fit(
    problem: FitProblem,
    optimizer: Optimizer | None = None,
    *,
    pareto: bool = False,
    runs: int = 3,
    seed: int = 0,
) -> FitResult:
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("Runs must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if pareto and len(problem.objective_names) < 2:
        raise ValueError("Pareto optimization requires at least two objectives")
    if optimizer is None:
        from .pymoo import PymooOptimizer

        optimizer = PymooOptimizer()
    searches = []
    for child in np.random.SeedSequence(seed).spawn(runs):
        run_seed = int(child.generate_state(1)[0])
        candidates = problem.space.canonical(optimizer.search(problem, pareto=pareto, seed=run_seed))
        candidates = np.unique(np.atleast_2d(candidates), axis=0)
        if not len(candidates):
            raise RuntimeError("Optimizer returned no candidates")
        scores = problem.evaluate(candidates, pareto=pareto)
        if not np.all(np.isfinite(scores)):
            raise ValueError("Nonfinite scores; check the intensity and uncertainty ranges")
        keep = nondominated(scores) if pareto else [int(np.argmin(scores[:, 0]))]
        searches.append(SearchRun(run_seed, candidates[keep], scores[keep]))
    candidates, indices = np.unique(
        np.concatenate([run.candidates for run in searches]), axis=0, return_index=True
    )
    scores = np.concatenate([run.scores for run in searches])[indices]
    keep = nondominated(scores) if pareto else [int(np.argmin(scores[:, 0]))]
    names = problem.objective_names if pareto else ("joint",)
    return FitResult(names, candidates[keep], scores[keep], tuple(searches))
