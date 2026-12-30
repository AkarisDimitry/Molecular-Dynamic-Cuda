Architecture
============

The installable package lives under `src/molecular_dynamic_cuda`.
The public API is exported by the package initializer.

* `simulation.py` owns state, validation, and time integration.
* `potentials.py` implements Lennard-Jones interactions and the NumPy evaluator.
* `trajectory.py` stores sampled states and writes XYZ files.
* `io.py` reads the original input formats.
* `backends/opencl.py` manages OpenCL device buffers and kernels.
* `backends/kernels/` contains the OpenCL source files.

The examples directory contains runnable scripts and the original input data.
The tests directory contains numerical regression and integration tests.
