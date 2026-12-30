"""Molecular dynamics in consistent user-selected mechanical units."""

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
        cutoff2 = self.cutoff ** 2
        sr6_cut = (self.sigma / self.cutoff) ** 6
        offset = 4 * self.epsilon * (sr6_cut ** 2 - sr6_cut) if self.shift else 0
        # Evaluate each unordered pair once. Batch rows to bound temporary memory.
        for start in range(0, n, 128):
            i, j = np.nonzero(np.arange(start, min(start + 128, n))[:, None] < np.arange(n))
            i += start
            delta = positions[i] - positions[j]
            delta -= box * np.rint(delta / box)
            r2 = np.einsum("ij,ij->i", delta, delta)
            if np.any(r2 == 0):
                raise ValueError("Overlapping particles")
            inside = r2 < cutoff2
            i, j, delta, r2 = i[inside], j[inside], delta[inside], r2[inside]
            sr6 = (self.sigma ** 2 / r2) ** 3
            pair_force = (24 * self.epsilon * sr6 * (2 * sr6 - 1) / r2)[:, None] * delta
            np.add.at(forces, i, pair_force)
            np.add.at(forces, j, -pair_force)
            energy += np.sum(4 * self.epsilon * sr6 * (sr6 - 1) - offset)
        return forces, float(energy)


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
                for symbol, (x, y, z) in zip(symbols, positions):
                    file.write(f"{symbol} {x:.10g} {y:.10g} {z:.10g}\n")


class Simulation:
    """Periodic orthorhombic molecular dynamics with velocity Verlet."""

    def __init__(self, positions, box, *, velocities=None, masses=1.0,
                 potential=None, dt=0.001, friction=0.0, movable=None,
                 origin=None, backend="cpu"):
        self.positions = np.array(positions, dtype=float, copy=True)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3 or not len(self.positions):
            raise ValueError("positions must have shape (N, 3), N > 0")
        self.box = np.broadcast_to(np.asarray(box, dtype=float), (3,)).copy()
        self.origin = np.zeros(3) if origin is None else np.broadcast_to(origin, (3,)).astype(float).copy()
        self.velocities = np.zeros_like(self.positions) if velocities is None else np.array(velocities, dtype=float, copy=True)
        self.masses = np.broadcast_to(np.asarray(masses, dtype=float), (len(self.positions),)).copy()
        self.movable = np.ones_like(self.positions, dtype=bool) if movable is None else np.broadcast_to(movable, self.positions.shape).astype(bool).copy()
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must match positions")
        if not all(np.isfinite(a).all() for a in (self.positions, self.velocities, self.box, self.origin, self.masses)):
            raise ValueError("Simulation arrays must be finite")
        if np.any(self.box <= 0) or np.any(self.masses <= 0):
            raise ValueError("Box lengths and masses must be positive")
        if not np.isfinite([dt, friction]).all() or dt <= 0 or friction < 0:
            raise ValueError("Require dt > 0 and friction >= 0")
        self.potential = LennardJones(cutoff=min(2.5, float(self.box.min()) / 2)) if potential is None else potential
        if self.potential.cutoff > self.box.min() / 2:
            raise ValueError("Cutoff must not exceed half the shortest box length")
        if backend not in {"cpu", "opencl"}:
            raise ValueError("backend must be cpu or opencl")
        self.backend = backend
        self.dt = float(dt)
        self.friction = float(friction)
        self.positions[:] = self.origin + (self.positions - self.origin) % self.box
        self.velocities *= self.movable
        self._evaluate = self.potential.evaluate
        if backend == "opencl":
            from .opencl import OpenCLForces
            self._evaluate = OpenCLForces(self.potential, self.box, len(self.positions)).evaluate
        self.step = 0

    def run(self, steps, *, sample_every=100):
        """Advance the current state; sample initial, interval and final states."""
        if not isinstance(steps, (int, np.integer)) or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        if not isinstance(sample_every, (int, np.integer)) or sample_every <= 0:
            raise ValueError("sample_every must be a positive integer")
        samples = []
        force, energy = self._evaluate(self.positions, self.box)
        mass = self.masses[:, None]
        decay = np.exp(-self.friction * self.dt / (2 * mass))

        def sample():
            samples.append((self.step, self.positions.copy(), self.velocities.copy(),
                            energy, float(0.5 * np.sum(mass * self.velocities ** 2))))

        sample()
        for index in range(1, steps + 1):
            self.velocities *= decay
            self.velocities += 0.5 * self.dt * force / mass * self.movable
            self.positions += self.dt * self.velocities
            self.positions[:] = self.origin + (self.positions - self.origin) % self.box
            force, energy = self._evaluate(self.positions, self.box)
            self.velocities += 0.5 * self.dt * force / mass * self.movable
            self.velocities *= decay
            self.step += 1
            if index % sample_every == 0 or index == steps:
                sample()
        iterations, positions, velocities, potential, kinetic = map(np.asarray, zip(*samples))
        return Trajectory(iterations, positions, velocities, potential, kinetic, self.dt)
