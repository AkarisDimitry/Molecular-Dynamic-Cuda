"""Pair interaction potentials."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LennardJones:
    """Pair potential parameters; energy shifting makes U(cutoff) zero."""

    epsilon: float = 1.0
    sigma: float = 1.0
    cutoff: float = 2.5
    shift: bool = True

    def __post_init__(self):
        if not np.isfinite([self.epsilon, self.sigma, self.cutoff]).all():
            raise ValueError("Potential parameters must be finite")
        if self.epsilon < 0 or self.sigma <= 0 or self.cutoff <= 0:
            raise ValueError("Require epsilon >= 0, sigma > 0 and cutoff > 0")

    def evaluate(self, positions, box):
        """Return forces and total potential energy using bounded memory."""
        n = len(positions)
        forces = np.zeros_like(positions)
        energy = 0.0
        cutoff2 = self.cutoff**2
        sr6_cut = (self.sigma / self.cutoff) ** 6
        offset = 4 * self.epsilon * (sr6_cut**2 - sr6_cut) if self.shift else 0
        # Evaluate each unordered pair once. Batch rows to bound temporary memory.
        for start in range(0, n, 128):
            i, j = np.nonzero(
                np.arange(start, min(start + 128, n))[:, None] < np.arange(n)
            )
            i += start
            delta = positions[i] - positions[j]
            delta -= box * np.rint(delta / box)
            r2 = np.einsum("ij,ij->i", delta, delta)
            if np.any(r2 == 0):
                raise ValueError("Overlapping particles")
            inside = r2 < cutoff2
            i, j, delta, r2 = i[inside], j[inside], delta[inside], r2[inside]
            sr6 = (self.sigma**2 / r2) ** 3
            pair_force = (24 * self.epsilon * sr6 * (2 * sr6 - 1) / r2)[:, None] * delta
            np.add.at(forces, i, pair_force)
            np.add.at(forces, j, -pair_force)
            energy += np.sum(4 * self.epsilon * sr6 * (sr6 - 1) - offset)
        return forces, float(energy)
