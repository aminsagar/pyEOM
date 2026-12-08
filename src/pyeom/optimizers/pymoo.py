"""pymoo's GA and NSGA-II with pyEOM's conformer operators."""

from dataclasses import dataclass
from itertools import combinations_with_replacement, product
from math import comb

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.optimize import minimize


class _Problem(Problem):
    def __init__(self, problem, pareto):
        self.fit_problem = problem
        self.pareto = pareto
        super().__init__(
            n_var=problem.space.width,
            n_obj=len(problem.objective_names) if pareto else 1,
            vtype=int,
        )

    def _evaluate(self, candidates, out, *args, **kwargs):
        out["F"] = self.fit_problem.evaluate(candidates, pareto=self.pareto)


class _Sampling(Sampling):
    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        return problem.fit_problem.space.sample(n_samples, random_state)


class _Crossover(Crossover):
    def __init__(self):
        super().__init__(2, 2, prob=0.9, vtype=int)

    def _do(self, problem, parents, *args, random_state=None, **kwargs):
        return problem.fit_problem.space.crossover(parents, random_state)


class _Mutation(Mutation):
    def __init__(self):
        super().__init__(prob=0.8, vtype=int)

    def _do(self, problem, candidates, *args, random_state=None, **kwargs):
        return problem.fit_problem.space.mutate(candidates, random_state)


def _small_pool(space, limit):
    count = 1
    for _, n_ids in space.blocks:
        count *= comb(n_ids + space.size - 1, space.size)
        if count > limit:
            return None
    blocks = [combinations_with_replacement(range(n_ids), space.size)
              for _, n_ids in space.blocks]
    return np.array([sum(candidate, ()) for candidate in product(*blocks)], dtype=int)


@dataclass(frozen=True)
class PymooOptimizer:
    population: int = 100
    generations: int = 150

    def __post_init__(self):
        for label, value, minimum in (
            ("Population", self.population, 2), ("Generations", self.generations, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{label} must be an integer of at least {minimum}")

    def search(self, problem, *, pareto, seed):
        # If all candidates fit in one population, score the exact search space.
        exhaustive = _small_pool(problem.space, self.population)
        if exhaustive is not None:
            return exhaustive
        algorithm = (NSGA2 if pareto else GA)(
            pop_size=self.population,
            sampling=_Sampling(),
            crossover=_Crossover(),
            mutation=_Mutation(),
            eliminate_duplicates=True,
        )
        result = minimize(
            _Problem(problem, pareto), algorithm, ("n_gen", self.generations),
            seed=seed, verbose=False,
        )
        if result.X is None:
            raise RuntimeError("pymoo returned no feasible ensemble")
        return np.atleast_2d(result.X)
