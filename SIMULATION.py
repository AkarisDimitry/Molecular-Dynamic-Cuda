"""Compatibility entry point for the original simulation script."""

from pathlib import Path

from molecular_dynamic_cuda.io import load_legacy


class SIMULATION:
    """Load legacy input files, then run with the modern engine."""

    def __init__(self):
        self.verbosity = True
        self.save = True
        self.backend = "cpu"
        self.simulation = None

    def load(self, path, verbosity=None):
        self.directory = Path(path)
        self.simulation, self.steps, self.symbols = load_legacy(
            path, backend=self.backend
        )
        return True

    def run(self):
        if self.simulation is None:
            raise ValueError("Load input files first")
        result = self.simulation.run(self.steps)
        if self.save:
            result.write_xyz(self.directory / "trajectory.xyz", self.symbols)
        return result


if __name__ == "__main__":
    from molecular_dynamic_cuda.cli import main

    main()
