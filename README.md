# Molecular-Dynamic-Cuda: Molecular Dynamics for Python

[![Tests](https://github.com/AkarisDimitry/Molecular-Dynamic-Cuda/actions/workflows/tests.yml/badge.svg)](https://github.com/AkarisDimitry/Molecular-Dynamic-Cuda/actions/workflows/tests.yml)

A compact molecular dynamics engine for Lennard-Jones particles with periodic
boundaries, velocity Verlet integration, optional viscous damping, and an
optional OpenCL pair-force backend. The repository retains its historical name.

## Install

```bash
git clone https://github.com/AkarisDimitry/Molecular-Dynamic-Cuda.git
cd Molecular-Dynamic-Cuda
pip install .
# Optional GPU/OpenCL support:
pip install ".[opencl]"
```

Python 3.10+ and NumPy are required. OpenCL requires a compatible device and driver.

## 30-second example

```python
from molecular_dynamic_cuda import Simulation, LennardJones

sim = Simulation(
    positions=[[1, 1, 1], [2.2, 1, 1]],
    box=[10, 10, 10],
    potential=LennardJones(epsilon=1, sigma=1, cutoff=2.5),
    dt=0.001,
)
trajectory = sim.run(1000, sample_every=10)
trajectory.write_xyz("trajectory.xyz", ["Ar", "Ar"])
print(trajectory.total_energy)
```

Use `backend="opencl"` in the constructor to enable GPU/device pair-force
evaluation. Integration and sampling are performed on the host.

## Original input format

The included INFILE and POSFILE remain usable:

```bash
mdcuda examples/legacy --steps 100 --sample-every 10 --output trajectory.xyz
python SIMULATION.py examples/legacy --steps 100
```

The new engine honors the configured epsilon, sigma, cutoff, friction, selective
dynamics flags and periodic box. Output is standard XYZ. The historical OUTFILE
is retained as an example.

## API

| Object | Purpose |
| --- | --- |
| `LennardJones(epsilon, sigma, cutoff, shift)` | Configurable pair potential |
| `Simulation(positions, box, ...)` | State and integrator |
| `Simulation.run(steps, sample_every=100)` | Advance and sample the state |
| `Trajectory` | Steps, coordinates, velocities and energies |
| `Trajectory.write_xyz(path, symbols)` | Export frames |

Positions and velocities have shape (N, 3), masses may be scalar or shape (N,),
and box lengths may be scalar or shape (3,). Use consistent mechanical units
such that acceleration = force / mass. The engine does not convert to fs,
eV, Å or atomic mass units automatically.

## Performance and scientific scope

The CPU force evaluator processes each unordered pair once in bounded-memory
batches. Each integration step reuses the force from the previous step.
OpenCL uses persistent buffers and single-precision pair calculations.
Both backends scale quadratically in particle count. The cutoff must be at most
half the shortest box length. This is a single-species pair potential with
per-particle masses; it is not a chemically parameterized force field.

The energy-shifted cutoff makes the potential continuous, while the force
may remain discontinuous. Friction is deterministic damping, not a
temperature-control thermostat.

## Documentation

[Documentation website](https://akarisdimitry.github.io/Molecular-Dynamic-Cuda/).

Build locally:

```bash
pip install ".[docs]"
sphinx-build -W -b html docs/source docs/_build/html
```

Run verification:

```bash
python -m unittest discover -s tests -v
```

## Repository structure

```text
src/molecular_dynamic_cuda/
    simulation.py           Simulation state and integration
    potentials.py           Pair interactions
    trajectory.py           Sampling and XYZ export
    io.py                   Legacy input readers
    cli.py                  Command-line interface
    masses.py               Atomic mass data
    backends/
        opencl.py           OpenCL force evaluator
        kernels/            Device kernels
examples/
    legacy/                 Original input and reference trajectory
    two_particles.py        Minimal Python example
docs/source/                Sphinx documentation
tests/                      Numerical and integration tests
.github/workflows/          Continuous integration and deployment
```

The original experimental implementation is available in the Git history.
The historical script entry point remains available as a compatibility adapter.
