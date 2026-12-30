"""Integrate two Lennard-Jones particles and export an XYZ trajectory."""

from molecular_dynamic_cuda import LennardJones, Simulation


def main():
    simulation = Simulation(
        positions=[[1, 1, 1], [2.2, 1, 1]],
        box=10,
        potential=LennardJones(),
        dt=0.001,
    )
    trajectory = simulation.run(1000, sample_every=10)
    trajectory.write_xyz("trajectory.xyz", ["Ar", "Ar"])
    print(f"Final total energy: {trajectory.total_energy[-1]:.8f}")


if __name__ == "__main__":
    main()
