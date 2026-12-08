"""Optimizer-independent encoding of fixed-size conformer draws."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class EnsembleSpace:
    conformer_ids: Mapping[str, tuple[str, ...]]
    size: int

    def __post_init__(self):
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("Ensemble size must be a positive integer")

    @property
    def width(self):
        return len(self.conformer_ids) * self.size

    def canonical(self, draws):
        draws = np.asarray(draws)
        if draws.ndim not in (1, 2) or draws.shape[-1] != self.width:
            raise ValueError(f"Expected candidates with {self.width} conformer draws")
        return np.sort(draws.reshape(*draws.shape[:-1], len(self.conformer_ids), self.size),
                       axis=-1).reshape(draws.shape)

    def weights(self, draws):
        draws = self.canonical(draws)
        if draws.ndim != 1 or draws.dtype.kind not in "iu":
            raise ValueError("Expected one candidate with integer conformer indices")
        weights = {}
        for index, (name, ids) in enumerate(self.conformer_ids.items()):
            block = draws[index * self.size:(index + 1) * self.size]
            if np.any(block < 0) or np.any(block >= len(ids)):
                raise ValueError(f"Invalid conformer index for {name}")
            selected, counts = np.unique(block, return_counts=True)
            weights[name] = {ids[i]: int(count) / self.size for i, count in zip(selected, counts)}
        return weights

    @property
    def blocks(self):
        return tuple(
            (slice(i * self.size, (i + 1) * self.size), len(ids))
            for i, ids in enumerate(self.conformer_ids.values())
        )

    def sample(self, count, rng):
        draws = np.empty((count, self.width), dtype=int)
        for block, n_ids in self.blocks:
            draws[:, block] = rng.integers(n_ids, size=(count, self.size))
        return self.canonical(draws)

    def crossover(self, parents, rng):
        children = np.empty_like(parents)
        for block, _ in self.blocks:
            pairs = np.concatenate((parents[0, :, block], parents[1, :, block]), axis=1)
            shuffled = rng.permuted(pairs, axis=1)
            children[0, :, block] = shuffled[:, :self.size]
            children[1, :, block] = shuffled[:, self.size:]
        return np.stack([self.canonical(child) for child in children])

    def mutate(self, candidates, rng):
        mutated = candidates.copy()
        # Replace one draw with a different conformer, if any block can vary.
        blocks = [(block, n_ids) for block, n_ids in self.blocks if n_ids > 1]
        if blocks:
            selected = rng.integers(len(blocks), size=len(mutated))
            for index, (block, n_ids) in enumerate(blocks):
                rows = np.flatnonzero(selected == index)
                columns = block.start + rng.integers(self.size, size=len(rows))
                previous = mutated[rows, columns]
                replacement = rng.integers(n_ids - 1, size=len(rows))
                mutated[rows, columns] = replacement + (replacement >= previous)
        return self.canonical(mutated)
