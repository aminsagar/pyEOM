"""Optimizer interface and repeatable multi-start fitting."""

from dataclasses import dataclass
from time import perf_counter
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
    diagnostics: dict | None = None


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
    diagnostics: bool = False,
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
    instrumented_search = getattr(optimizer, "search_with_diagnostics", None) if diagnostics else None
    for child in np.random.SeedSequence(seed).spawn(runs):
        run_seed = int(child.generate_state(1)[0])
        start = perf_counter()
        metrics = None
        if instrumented_search is None:
            raw = optimizer.search(problem, pareto=pareto, seed=run_seed)
        else:
            raw, metrics = instrumented_search(problem, pareto=pareto, seed=run_seed)
        candidates = problem.space.canonical(raw)
        candidates = np.unique(np.atleast_2d(candidates), axis=0)
        if not len(candidates):
            raise RuntimeError("Optimizer returned no candidates")
        scores = problem.evaluate(candidates, pareto=pareto)
        if not np.all(np.isfinite(scores)):
            raise ValueError("Nonfinite scores; check the intensity and uncertainty ranges")
        keep = nondominated(scores) if pareto else [int(np.argmin(scores[:, 0]))]
        if diagnostics:
            metrics = dict(metrics or {})
            metrics["runtime_seconds"] = perf_counter() - start
            if metrics.get("method") == "exhaustive":
                metrics["trace"] = [{"generation": 0, "evaluations": len(candidates),
                                     "objective_minima": scores.min(axis=0).tolist()}]
        searches.append(SearchRun(run_seed, candidates[keep], scores[keep], metrics))
    candidates, indices = np.unique(
        np.concatenate([run.candidates for run in searches]), axis=0, return_index=True
    )
    scores = np.concatenate([run.scores for run in searches])[indices]
    keep = nondominated(scores) if pareto else [int(np.argmin(scores[:, 0]))]
    names = problem.objective_names if pareto else ("joint",)
    return FitResult(names, candidates[keep], scores[keep], tuple(searches))
