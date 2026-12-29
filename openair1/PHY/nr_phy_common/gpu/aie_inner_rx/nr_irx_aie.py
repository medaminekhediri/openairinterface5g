# SPDX-License-Identifier: LicenseRef-CSSL-1.0
#
# IRON design of the inner-RX module (nr_irx_aie.cpp): 8 columns of 4 compute tiles. Per column, the shim streams records of
# REC words (nr_irx_aie_rec.h) in groups of 4, which the memtile splits over the cores, and the memtile joins the cores'
# LLRs back into one stream. A core's records come in units:
#
#   1 layer, or 2 layers with 2 Rx: [channel]                               [RX 1] ... [RX m]
#   2 layers with 4 Rx:             [channel, layer 0] [channel, layer 1]   [RX 1] ... [RX m]
#
# The first channel record gives m and the number of channel records after it, each RX record its receiver, and each RX
# record gives one output element. The 4 cores of a column always have the same counts.
# Built by CMake (../../CMakeLists.txt, ENABLE_PHY_AIE).

import numpy as np

from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.helpers.taplib import TensorAccessPattern

NRX = 4
COLS = 8
ROWS = 4
T = 256  # REs per chunk
CTRL_WORDS = 96  # NR_IRX_AIE_CTRL
REC = NRX * T + CTRL_WORDS
NRXREC = NRX * T + 13  # NR_IRX_AIE_HDR_NRXREC
NCHREC = NRX * T + 14  # NR_IRX_AIE_HDR_NCHREC
OUT = T * 8  # int16 LLRs per chunk
LINE = 16  # words of a cache line
WORK = 22 * T  # int16 of a core's work buffer (W_ROWS)
ROT = 8 * 2 * T  # int16 of its channel rotated by the CPE
# bytes. The deepest calls use 1792: the stack ends where a buffer starts and nothing checks it, so add up the frames in the
# disassembly of a core after a change to the kernel. Its program takes 15 of the 16 KB (llvm-size -A main_core_0_2.elf)
STACK = 3072

STAGE = 1 << 20  # nominal sizes: the host's sequences address its own buffers
NOUT = 1 << 20

w32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
w16 = lambda n: np.ndarray[(n,), np.dtype[np.int16]]

k_channel = Kernel("nr_irx_aie_channel", "nr_irx_aie_kernel.o", [w32(REC)])
k_rx = Kernel("nr_irx_aie_rx", "nr_irx_aie_kernel.o", [w32(REC), w16(OUT), w16(WORK), w16(ROT)])


# a unit (aiecc --dynamic-objFifos: a variable number of acquires)
def core(rec, out, work, rot, channel, rx):
    r = rec.acquire(1)
    m = r[NRXREC]
    n = r[NCHREC]
    channel(r)
    rec.release(1)
    for _ in range_(n):
        r = rec.acquire(1)
        channel(r)
        rec.release(1)
    for _ in range_(m):
        r = rec.acquire(1)
        o = out.acquire(1)
        rx(r, o, work, rot)
        rec.release(1)
        out.release(1)


cols = []
workers = []
for c in range(COLS):
    rec = ObjectFifo(w32(ROWS * REC), name=f"rec{c}", depth=2)
    recs = rec.cons().split(
        offsets=[i * REC for i in range(ROWS)],
        obj_types=[w32(REC)] * ROWS,
        names=[f"rec{c}_{i}" for i in range(ROWS)],
        tile=Tile(c, 1),
    )
    out = ObjectFifo(w16(ROWS * OUT), name=f"out{c}", depth=2)
    outs = out.prod().join(
        offsets=[i * OUT for i in range(ROWS)],
        obj_types=[w16(OUT)] * ROWS,
        names=[f"llr{c}_{i}" for i in range(ROWS)],
        tile=Tile(c, 1),
    )
    for r in range(ROWS):
        work = Buffer(w16(WORK), name=f"work{c}_{r}")
        rot = Buffer(w16(ROT), name=f"rot{c}_{r}")
        args = [recs[r].cons(), outs[r].prod(), work, rot, k_channel, k_rx]
        workers.append(Worker(core, args, tile=Tile(c, 2 + r), stack_size=STACK))
    cols.append((rec, out, Tile(c, 0)))

# cache lines from host memory through a memtile back to host memory: how a run and the host signal each other
SIG_COL = 7
sig = ObjectFifo(w32(LINE), name="sig", depth=2)
sig_back = sig.cons().forward(tile=Tile(SIG_COL, 1), name="sig_back")

# the runtime sequence only gives the host the shim channel of each stream: it writes its own for every run
rt = Runtime()
with rt.sequence(w32(STAGE), w16(NOUT), w32(STAGE)) as (stage, outb, _):
    rt.start(*workers)
    tap = lambda n: TensorAccessPattern((STAGE,), 0, [1, 1, 1, n], [0, 0, 0, 1])
    for rec, out, shim in cols:
        rt.fill(rec.prod(), stage, tap=tap(ROWS * REC), tile=shim, wait=True)
    for rec, out, shim in cols:
        rt.drain(out.cons(), outb, tap=tap(ROWS * OUT), tile=shim, wait=True)
    rt.fill(sig.prod(), stage, tap=tap(LINE), tile=Tile(SIG_COL, 0), wait=True)
    rt.drain(sig_back.cons(), outb, tap=tap(LINE), tile=Tile(SIG_COL, 0), wait=True)

print(Program(NPU2(), rt).resolve_program())
