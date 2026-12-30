Original input files
====================

Run the included INFILE and POSFILE with the CLI.

.. code-block:: bash

   mdcuda examples/legacy --steps 100 --sample-every 10 --output trajectory.xyz

INFILE accepts literal values, bare strings and percent-sign comments.
POSFILE supports direct and Cartesian coordinates, scaling and selective
dynamics. The explicit periodic box in INFILE takes precedence over the lattice.
The legacy thermostat placeholder is not implemented; Friction_eta controls
deterministic damping. The output is a standard XYZ trajectory.
