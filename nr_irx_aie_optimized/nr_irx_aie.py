import numpy as np

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU2, Tile
from aie.helpers.taplib import TensorAccessPattern

# NPU configuration
NRX = 4
NLW = 1
COLS = 8
ROWS = 4

# Buffer dimensions
T = 256
W = T + 32

CTRL_WORDS = 96
# V6.3: compact packed channel rows
PACK_CH_WORDS = T
REC = NRX * T + CTRL_WORDS
CH = NLW * NRX * PACK_CH_WORDS
PACKED = REC + CH
assert (REC, CH, PACKED) == (1120, 1024, 2144)
assert ROWS * PACKED == 8576
# V5.0: unified output for all modulations
OUT = T * 8
assert OUT == 2048

STAGE = 1 << 20
NOUT = 1 << 20

w32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
w16 = lambda n: np.ndarray[(n,), np.dtype[np.int16]]

# New packed kernel
kern = Kernel(
    "nr_irx_aie_compact_4rx",
    "compact.o",
    [w32(PACKED), w16(OUT)]
)


# Work performed by each compute tile
def core(incoming, out, k):
    p = incoming.acquire(1)
    o = out.acquire(1)

    k(p, o)

    incoming.release(1)
    out.release(1)


cols = []
workers = []

for c in range(COLS):

    # One packed input stream per column
    packed = ObjectFifo(
        w32(ROWS * PACKED),
        name=f"packed{c}",
        depth=2
    )

    # Distribute input to four compute tiles
    inputs = packed.cons().split(
        offsets=[i * PACKED for i in range(ROWS)],
        obj_types=[w32(PACKED)] * ROWS,
        names=[f"input{c}_{i}" for i in range(ROWS)],
        tile=Tile(c, 1)
    )

    # Output stream
    out = ObjectFifo(
        w16(ROWS * OUT),
        name=f"out{c}",
        depth=2
    )

    # Collect results from four compute tiles
    outputs = out.prod().join(
        offsets=[i * OUT for i in range(ROWS)],
        obj_types=[w16(OUT)] * ROWS,
        names=[f"llr{c}_{i}" for i in range(ROWS)],
        tile=Tile(c, 1)
    )

    # Create four workers per column
    for r in range(ROWS):
        workers.append(
            Worker(
                core,
                [
                    inputs[r].cons(),
                    outputs[r].prod(),
                    kern
                ],
                tile=Tile(c, 2 + r),
                stack_size=0x1A00
            )
        )

    cols.append((packed, out, Tile(c, 0)))


# Runtime configuration
rt = Runtime()

with rt.sequence(
    w32(STAGE),
    w16(NOUT),
    w32(STAGE)
) as (stage, outb, rxdata):

    rt.start(*workers)

    def tap(n):
        return TensorAccessPattern(
            (STAGE,),
            0,
            [1, 1, 1, n],
            [0, 0, 0, 1]
        )

    # Send packed inputs
    for packed, out, shim in cols:
        rt.fill(
            packed.prod(),
            stage,
            tap=tap(ROWS * PACKED),
            tile=shim,
            wait=True
        )

    # Receive LLR results
    for packed, out, shim in cols:
        rt.drain(
            out.cons(),
            outb,
            tap=tap(ROWS * OUT),
            tile=shim,
            wait=True
        )


print(Program(NPU2(), rt).resolve_program())