Physics and performance
=======================

The Lennard-Jones pair potential is

.. math::

   U(r) = 4\epsilon[(\sigma/r)^{12}-(\sigma/r)^6].

The minimum-image convention applies in an orthorhombic periodic box.
The cutoff is at most half the shortest box length. Energy shifting subtracts
the potential at the cutoff. The force is not shifted.

Velocity Verlet uses one new force evaluation per time step after initialization.
Optional damping splits the exact velocity decay around the Verlet step.
Fixed coordinate components have zero velocity.

Use consistent mechanical units. No automatic unit conversion is applied.
CPU calculations use double precision and bounded-memory pair batches; OpenCL
forces use single precision and persistent buffers. Both algorithms are O(N²).
The opencl backend transfers positions and forces between host and device.
