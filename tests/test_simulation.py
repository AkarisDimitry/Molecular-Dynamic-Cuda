import tempfile
import unittest
from pathlib import Path

import numpy as np

from molecular_dynamic_cuda import LennardJones, Simulation
from molecular_dynamic_cuda.io import load_legacy, read_config


class SimulationTests(unittest.TestCase):
    def test_pair_force_and_energy_gradient(self):
        potential = LennardJones()
        x = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        box = np.full(3, 10.0)
        force, energy = potential.evaluate(x, box)
        np.testing.assert_allclose(force.sum(axis=0), 0)
        x[0, 0] += 1e-6
        _, displaced = potential.evaluate(x, box)
        self.assertAlmostEqual(force[0, 0], -(displaced - energy) / 1e-6, places=4)

    def test_periodic_and_energy_conservation(self):
        sim = Simulation([[0.3, 1, 1], [9.1, 1, 1]], 10, dt=0.0005)
        trajectory = sim.run(201, sample_every=50)
        np.testing.assert_array_equal(trajectory.steps, [0, 50, 100, 150, 200, 201])
        self.assertLess(np.ptp(trajectory.total_energy), 1e-5)
        self.assertTrue((trajectory.positions >= 0).all())
        self.assertEqual(sim.run(2).steps[-1], 203)

    def test_friction_constraints_and_xyz(self):
        sim = Simulation(
            [[1, 1, 1]],
            10,
            velocities=[[1, 2, 0]],
            friction=1,
            movable=[[True, False, True]],
            dt=0.1,
        )
        result = sim.run(10)
        self.assertAlmostEqual(result.velocities[-1, 0, 0], np.exp(-1))
        self.assertEqual(result.positions[-1, 0, 1], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.xyz"
            result.write_xyz(path, ["Ar"])
            self.assertIn("Ar", path.read_text())

    def test_original_inputs(self):
        simulation, steps, symbols = load_legacy(
            Path(__file__).resolve().parents[1] / "examples" / "legacy"
        )
        self.assertEqual(len(symbols), 57)
        self.assertEqual(steps, 20000)
        self.assertTrue(np.isfinite(simulation.run(2).total_energy).all())

    def test_opencl_matches_cpu(self):
        try:
            import pyopencl as cl
        except ImportError:
            self.skipTest("PyOpenCL unavailable")
        try:
            platforms = cl.get_platforms()
        except cl.LogicError:
            self.skipTest("OpenCL platform unavailable")
        if not any(platform.get_devices() for platform in platforms):
            self.skipTest("OpenCL device unavailable")
        positions = [[0.3, 1, 1], [9.1, 1, 1], [0.3, 2.4, 1]]
        cpu = Simulation(positions, 10).run(10)
        device = Simulation(positions, 10, backend="opencl").run(10)
        np.testing.assert_allclose(device.positions, cpu.positions, atol=1e-6)
        np.testing.assert_allclose(device.total_energy, cpu.total_energy, atol=1e-5)

    def test_config_does_not_execute_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "INFILE"
            path.write_text("x = __import__('os').getcwd()")
            self.assertEqual(read_config(path)["x"], "__import__('os').getcwd()")


if __name__ == "__main__":
    unittest.main()
