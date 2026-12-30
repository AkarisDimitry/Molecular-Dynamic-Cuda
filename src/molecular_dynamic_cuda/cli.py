"""Command-line entry point."""

import argparse

from .io import load_legacy


def main():
    parser = argparse.ArgumentParser(
        description="Run periodic molecular dynamics from INFILE and POSFILE"
    )
    parser.add_argument("directory", nargs="?", default=".")
    parser.add_argument("--backend", choices=["cpu", "opencl"], default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--output", default="trajectory.xyz")
    args = parser.parse_args()
    simulation, steps, symbols = load_legacy(args.directory, backend=args.backend)
    result = simulation.run(
        steps if args.steps is None else args.steps, sample_every=args.sample_every
    )
    result.write_xyz(args.output, symbols)
    print(f"Saved {len(result.steps)} frames to {args.output}")


if __name__ == "__main__":
    main()
