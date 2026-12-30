"""Simulation trajectory and export utilities."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    """Sampled positions, velocities, energies and step numbers."""

    steps: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    potential_energy: np.ndarray
    kinetic_energy: np.ndarray
    dt: float

    @property
    def total_energy(self):
        return self.potential_energy + self.kinetic_energy

    def write_xyz(self, path, symbols=None):
        """Write an XYZ trajectory compatible with molecular viewers."""
        n = self.positions.shape[1]
        symbols = ["X"] * n if symbols is None else list(symbols)
        if len(symbols) != n:
            raise ValueError("Expected one symbol per particle")
        with open(path, "w", encoding="utf-8") as file:
            for step, positions in zip(self.steps, self.positions):
                file.write(f"{n}\nstep={step} time={step * self.dt:.10g}\n")
                file.writelines(
                    f"{symbol} {x:.10g} {y:.10g} {z:.10g}\n"
                    for symbol, (x, y, z) in zip(symbols, positions)
                )
