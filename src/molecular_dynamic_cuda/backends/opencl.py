"""Optional OpenCL pair-force evaluator with persistent device buffers."""

from pathlib import Path

import numpy as np


class OpenCLForces:
    def __init__(self, potential, box, n):
        try:
            import pyopencl as cl
        except ImportError as exc:
            raise RuntimeError("Install molecular-dynamic-cuda[opencl]") from exc
        self.cl = cl
        self.context = cl.create_some_context(interactive=False)
        self.queue = cl.CommandQueue(self.context)
        self.kernel = (
            cl.Program(
                self.context,
                (Path(__file__).parent / "kernels" / "lennard_jones.cl").read_text(),
            )
            .build()
            .forces
        )
        self.positions = np.zeros((n, 4), dtype=np.float32)
        self.forces = np.empty_like(self.positions)
        self.energies = np.empty(n, dtype=np.float32)
        flags = cl.mem_flags
        self.positions_buf = cl.Buffer(
            self.context, flags.READ_ONLY, self.positions.nbytes
        )
        self.forces_buf = cl.Buffer(self.context, flags.WRITE_ONLY, self.forces.nbytes)
        self.energies_buf = cl.Buffer(
            self.context, flags.WRITE_ONLY, self.energies.nbytes
        )
        self.box = cl.cltypes.make_float4(*box, 0)
        self.params = tuple(
            map(
                np.float32,
                (
                    potential.epsilon,
                    potential.sigma**2,
                    potential.cutoff**2,
                    4
                    * potential.epsilon
                    * (
                        (potential.sigma / potential.cutoff) ** 12
                        - (potential.sigma / potential.cutoff) ** 6
                    )
                    if potential.shift
                    else 0,
                ),
            )
        )

    def evaluate(self, positions, box):
        self.positions[:, :3] = positions
        self.cl.enqueue_copy(self.queue, self.positions_buf, self.positions)
        self.kernel(
            self.queue,
            (len(positions),),
            None,
            self.positions_buf,
            self.forces_buf,
            self.energies_buf,
            np.int32(len(positions)),
            self.box,
            *self.params,
        )
        self.cl.enqueue_copy(self.queue, self.forces, self.forces_buf)
        self.cl.enqueue_copy(self.queue, self.energies, self.energies_buf)
        if not np.isfinite(self.energies).all() or not np.isfinite(self.forces).all():
            raise ValueError("Overlapping particles or non-finite OpenCL forces")
        return self.forces[:, :3].astype(float), float(self.energies.sum(dtype=float))
