Quickstart
==========

.. code-block:: python

   from molecular_dynamic_cuda import Simulation, LennardJones

   sim = Simulation(
       [[1, 1, 1], [2.2, 1, 1]], 10,
       potential=LennardJones(), dt=0.001,
   )
   result = sim.run(1000, sample_every=10)
   result.write_xyz("trajectory.xyz", ["Ar", "Ar"])
   print(result.total_energy)

The result includes the initial and final states and every requested sampling
interval. Calling run again continues the simulation. Set backend="opencl"
to offload pair-force calculations to a compatible OpenCL device.
