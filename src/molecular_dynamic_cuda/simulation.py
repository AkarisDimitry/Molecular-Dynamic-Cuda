"""Molecular dynamics state and velocity Verlet integration."""

import numpy as np

from .potentials import LennardJones
from .trajectory import Trajectory


class Simulation:
    """Periodic orthorhombic molecular dynamics with velocity Verlet."""

    def __init__(
        self,
        positions,
        box,
        *,
        velocities=None,
        masses=1.0,
        potential=None,
        dt=0.001,
        friction=0.0,
        movable=None,
        origin=None,
        backend="cpu",
    ):
        self.positions = np.array(positions, dtype=float, copy=True)
        if (
            self.positions.ndim != 2
            or self.positions.shape[1] != 3
            or not len(self.positions)
        ):
            raise ValueError("positions must have shape (N, 3), N > 0")
        self.box = np.broadcast_to(np.asarray(box, dtype=float), (3,)).copy()
        self.origin = (
            np.zeros(3)
            if origin is None
            else np.broadcast_to(origin, (3,)).astype(float).copy()
        )
        self.velocities = (
            np.zeros_like(self.positions)
            if velocities is None
            else np.array(velocities, dtype=float, copy=True)
        )
        self.masses = np.broadcast_to(
            np.asarray(masses, dtype=float), (len(self.positions),)
        ).copy()
        self.movable = (
            np.ones_like(self.positions, dtype=bool)
            if movable is None
            else np.broadcast_to(movable, self.positions.shape).astype(bool).copy()
        )
        if self.velocities.shape != self.positions.shape:
            raise ValueError("velocities must match positions")
        if not all(
            np.isfinite(a).all()
            for a in (
                self.positions,
                self.velocities,
                self.box,
                self.origin,
                self.masses,
            )
        ):
            raise ValueError("Simulation arrays must be finite")
        if np.any(self.box <= 0) or np.any(self.masses <= 0):
            raise ValueError("Box lengths and masses must be positive")
        if not np.isfinite([dt, friction]).all() or dt <= 0 or friction < 0:
            raise ValueError("Require dt > 0 and friction >= 0")
        self.potential = (
            LennardJones(cutoff=min(2.5, float(self.box.min()) / 2))
            if potential is None
            else potential
        )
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
            from .backends.opencl import OpenCLForces

            self._evaluate = OpenCLForces(
                self.potential, self.box, len(self.positions)
            ).evaluate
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
            samples.append(
                (
                    self.step,
                    self.positions.copy(),
                    self.velocities.copy(),
                    energy,
                    float(0.5 * np.sum(mass * self.velocities**2)),
                )
            )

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
        iterations, positions, velocities, potential, kinetic = map(
            np.asarray, zip(*samples)
        )
        return Trajectory(
            iterations, positions, velocities, potential, kinetic, self.dt
        )
