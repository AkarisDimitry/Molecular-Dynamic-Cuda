"""Readers for the original INFILE and VASP-style POSFILE formats."""

import ast
from pathlib import Path

import numpy as np

from .masses import ATOMIC_MASSES
from .potentials import LennardJones
from .simulation import Simulation


def read_config(path):
    """Parse literal values and bare strings safely."""
    result = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("%", 1)[0].strip()
        if line:
            key, value = map(str.strip, line.split("=", 1))
            try:
                result[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                result[key] = value
    return result


def read_posfile(path):
    """Return Cartesian positions, lattice, element symbols and movement flags."""
    lines = Path(path).read_text().splitlines()
    scale = float(lines[1])
    raw_cell = np.array([line.split()[:3] for line in lines[2:5]], dtype=float)
    if scale < 0:
        scale = (-scale / abs(np.linalg.det(raw_cell))) ** (1 / 3)
    if scale <= 0:
        raise ValueError("Invalid POSFILE scale")
    cell = raw_cell * scale
    species = lines[5].split()
    counts = list(map(int, lines[6].split()))
    if len(species) != len(counts) or any(n < 0 for n in counts):
        raise ValueError("Invalid species counts")
    symbols = [symbol for symbol, count in zip(species, counts) for _ in range(count)]
    index = 7
    selective = lines[index].strip().lower().startswith("s")
    index += int(selective)
    mode = lines[index].strip().lower()
    rows = [line.split() for line in lines[index + 1 : index + 1 + len(symbols)]]
    if len(rows) != len(symbols):
        raise ValueError("Missing POSFILE coordinates")
    positions = np.array([row[:3] for row in rows], dtype=float)
    if mode.startswith("d"):
        positions = positions @ cell
    elif mode.startswith(("c", "k")):
        positions *= scale
    else:
        raise ValueError("Unknown coordinate mode")
    movable = (
        np.array([[flag.upper() == "T" for flag in row[3:6]] for row in rows])
        if selective
        else np.ones_like(positions, dtype=bool)
    )
    if movable.shape != positions.shape:
        raise ValueError("Missing selective dynamics flags")
    return positions, cell, symbols, movable


def load_legacy(directory, *, backend="cpu"):
    """Load original input files and return simulation, step count, symbols."""
    directory = Path(directory)
    bundled_example = directory / "examples" / "legacy"
    if not (directory / "INFILE").exists() and (bundled_example / "INFILE").is_file():
        directory = bundled_example
    config = read_config(directory / "INFILE")
    positions, cell, symbols, movable = read_posfile(directory / "POSFILE")
    if config.get("integration_type", "Velverlet").lower() != "velverlet":
        raise ValueError("Only velocity Verlet is supported")
    if config.get("boundary_type", "Periodic").lower() != "periodic":
        raise ValueError("Only periodic boundaries are supported")
    origin = np.asarray(config.get("boundary_min", [0, 0, 0])[:3])
    if "boundary_max" in config:
        box = np.asarray(config["boundary_max"][:3]) - origin
    else:
        if not np.allclose(cell, np.diag(np.diag(cell))):
            raise ValueError("Only orthorhombic cells are supported")
        box = np.diag(cell)
    potential = LennardJones(
        epsilon=config.get("LennardJones_eps", 1)
        if config.get("LennardJones", False)
        else 0,
        sigma=config.get("LennardJones_sigma", 1),
        cutoff=config.get("LennardJones_rcut", min(2.5, min(box) / 2)),
        shift=str(config.get("LennardJones_shift_style", "Displace")).lower()
        == "displace",
    )
    simulation = Simulation(
        positions,
        box,
        masses=[ATOMIC_MASSES[s] for s in symbols],
        potential=potential,
        dt=config["integration_dt"],
        friction=config.get("Friction_eta", 0) if config.get("Friction") else 0,
        movable=movable,
        origin=origin,
        backend=backend,
    )
    return simulation, config["integration_N"], symbols
