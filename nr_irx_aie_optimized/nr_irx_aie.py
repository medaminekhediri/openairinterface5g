# SPDX-License-Identifier: LicenseRef-CSSL-1.0
#
# IRON design of the single-layer inner-RX module (nr_irx_aie.cpp): 8 columns of 4 compute tiles. Per column, the shim
# streams records of REC words in groups of 4, which the memtile splits over the cores, and the memtile joins the cores'
# LLRs back into one stream. A core's records come in units: a channel record (channel rows [NRX][T], control words whose
# header field extra is the number m of RX records that follow), then m RX records (RX rows [NRX][T], control words), each
# giving one output element. The 4 cores of a column always have the same m. A window thus goes once to the core that
# processes the same REs of several symbols, on the only stream the memtile has DMA channels for.
#
# build, in the mlir-aie environment (ironenv/bin/activate, utils/env_setup.sh):
#   $PEANO_INSTALL_DIR/bin/clang++ -O2 --target=aie2p-none-unknown-elf -std=c++20 -DNRX=4 -DNL=1 -I. \
#     -I$MLIR_AIE_INSTALL_DIR/include -I$MLIR_AIE_INSTALL_DIR/aie_runtime_lib/AIE2P -c compact_kernel.cc -o compact.o
#   python3 nr_irx_aie.py > shared_ch_4rx.mlir
#   aiecc.py --dynamic-objFifos --aie-generate-xclbin --aie-generate-npu-insts --no-xchesscc --no-xbridge \
#     --xclbin-name=shared_ch_4rx.xclbin --npu-insts-name=shared_ch_4rx_insts.bin shared_ch_4rx.mlir

import numpy as np

from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.helpers.taplib import TensorAccessPattern

NRX = 4
COLS = 8
ROWS = 4
T = 256  # REs per chunk
CTRL_WORDS = 96
REC = NRX * T + CTRL_WORDS
EXTRA = NRX * T + 13  # NR_IRX_AIE_HDR_EXTRA
OUT = T * 8  # int16 LLRs per chunk

STAGE = 1 << 20  # nominal sizes: the host's sequences address its own buffers
NOUT = 1 << 20

w32 = lambda n: np.ndarray[(n,), np.dtype[np.int32]]
w16 = lambda n: np.ndarray[(n,), np.dtype[np.int16]]

k_channel = Kernel("nr_irx_aie_channel", "compact.o", [w32(REC)])
k_rx = Kernel("nr_irx_aie_shared_4rx", "compact.o", [w32(REC), w16(OUT)])


# a unit (aiecc --dynamic-objFifos: a variable number of acquires)
def core(rec, out, channel, rx):
    r = rec.acquire(1)
    m = r[EXTRA]
    channel(r)
    rec.release(1)
    for _ in range_(m):
        r = rec.acquire(1)
        o = out.acquire(1)
        rx(r, o)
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
        workers.append(Worker(core, [recs[r].cons(), outs[r].prod(), k_channel, k_rx], tile=Tile(c, 2 + r), stack_size=0x1A00))
    cols.append((rec, out, Tile(c, 0)))

# the runtime sequence only gives the host the shim channel of each stream: it writes its own for every run
rt = Runtime()
with rt.sequence(w32(STAGE), w16(NOUT), w32(STAGE)) as (stage, outb, _):
    rt.start(*workers)
    tap = lambda n: TensorAccessPattern((STAGE,), 0, [1, 1, 1, n], [0, 0, 0, 1])
    for rec, out, shim in cols:
        rt.fill(rec.prod(), stage, tap=tap(ROWS * REC), tile=shim, wait=True)
    for rec, out, shim in cols:
        rt.drain(out.cons(), outb, tap=tap(ROWS * OUT), tile=shim, wait=True)

print(Program(NPU2(), rt).resolve_program())
