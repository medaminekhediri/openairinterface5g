<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Single-layer inner RX on the AMD XDNA NPU, 8 x 4 cores

A variant of the NPU inner-RX module of `openair1/PHY/nr_phy_common/gpu/aie`, tuned for host CPU time and latency. It
runs the matched filter, LLRs and descrambling of the gNB's PUSCH and the UE's PDSCH on all 32 cores of the NPU, behind
the same offload interface (`nr_inner_rx_offload.h`).

**Supported:** 1 layer, 1/2/4 Rx, QPSK to 256QAM, bit-exact with the CPU receiver. Everything else stays on the CPU,
including 2-layer QPSK/16QAM, which the OAI module does offload.

- [Comparison](#comparison)
- [Code structure](#code-structure)
- [Building and running](#building-and-running)
- [Validation](#validation)

## Comparison

The current version against the OAI module:

| Version | Cores | How the data reaches the NPU |
|---|---|---|
| **OAI** (`gpu/aie`) | 4 x 4 | separate streams for RX and channel; the host flushes its caches before each run |
| **Current** (`shared_ch_4rx`) | 8 x 4 | RX and channel records on one stream; no flush |

### Full slot, module test

12 symbols of 273 PRB, in µs. The current version uses 28–61% less host CPU than the OAI module and has 25–41% lower
latency.

| Rx | Modulation | CPU: OAI | CPU: current | Change | Latency: OAI | Latency: current | Change |
|---|---|---|---|---|---|---|---|
| 1 | QPSK | 45 | **32** | −29% | 173 | **130** | −25% |
| 1 | 16QAM | 55 | **33** | −40% | 175 | **130** | −26% |
| 1 | 64QAM | 109 | **43** | −61% | 250 | **149** | −40% |
| 1 | 256QAM | 70 | **43** | −39% | 213 | **150** | −30% |
| 2 | QPSK | 46 | **29** | −37% | 173 | **128** | −26% |
| 2 | 16QAM | 57 | **36** | −37% | 192 | **134** | −30% |
| 2 | 64QAM | 113 | **44** | −61% | 258 | **153** | −41% |
| 2 | 256QAM | 72 | **46** | −36% | 225 | **156** | −31% |
| 4 | QPSK | 49 | **34** | −31% | 175 | **132** | −25% |
| 4 | 16QAM | 60 | **43** | −28% | 201 | **150** | −25% |
| 4 | 64QAM | 115 | **51** | −56% | 272 | **166** | −39% |
| 4 | 256QAM | 75 | **53** | −29% | 244 | **172** | −30% |

### gNB, `nr_ulsim`

PUSCH inner-RX time per slot (symbol processing + offload flush), 273 PRB, 4 Rx, in µs:

| Modulation | OAI | Current | Change |
|---|---|---|---|
| QPSK | 196 | **144** | −27% |
| 256QAM | 267 | **187** | −30% |

### Where the gain comes from

| Change | Effect |
|---|---|
| RX and channel records on one stream | columns 4–7, which only move data in the OAI design, compute too: 32 cores instead of 16 |
| Records written with streaming stores | no cache flush before the run |
| RX gathered straight from `rxdataF` | the PHY no longer copies it into the staging first (gNB) |
| Only the LLR lines in use invalidated, next chunk prefetched | faster read-back of the LLRs |

## Code structure

| File | Role |
|---|---|
| `nr_irx_aie.cpp` | host module: packing, scheduling, NPU instruction stream, offload interface |
| `nr_irx_aie.py` | IRON design: tiles, streams, the loop each core runs |
| `compact_kernel.cc` | entry points of the tile kernel for this design |
| `nr_irx_aie_kernel.cc` | the receiver itself (shared source with the OAI module; only its 1-layer part is built) |
| `nr_irx_aie_rec.h` | control header of a record, shared by host and kernel |
| `test_irx_aie.c` | module test against the CPU receiver |
| `shared_ch_4rx.xclbin`, `shared_ch_4rx_insts.bin` | the compiled design the module loads |
| `compact_4rx.xclbin`, `compact_4rx_insts.bin` | an earlier design, no longer loaded |

### Records

A symbol is cut into chunks of 256 REs. Every record has the same size, 1120 words: 4 antenna rows of 256 REs, then 96
control words. There are two types, and a core receives them in units:

```
 [channel record, m] [RX record 1] [RX record 2] ... [RX record m]
```

- **Channel record:** the channel of one RE range, and the number `m` of RX records that follow. It produces no output.
- **RX record:** the RX of one symbol for the same REs, the header (`nr_irx_aie_hdr_t`) and the scrambling words. It
  produces one output element.

The 4 cores of a column always have the same `m`. Shorter units are completed with empty records (`n = 0`).

### Host module, `nr_irx_aie.cpp`

| Part | Functions | What it does |
|---|---|---|
| Design loading | `parse_template`, `use_design`, `open_device` | opens the NPU, loads the xclbin, finds each stream's DMA channel |
| Keep-alive | `keepalive_loop` | empty runs so that the NPU does not go idle |
| Interface | `nr_irx_init`, `nr_irx_supported`, `nr_irx_acquire`, `nr_irx_staging`, ... | contexts and buffers for the PHY |
| Packing | `stream_row`, `stream_line` | gathers REs through the RE map, writes them with streaming stores |
| Scheduling | `same_channel`, `make_layout` | groups the symbols that share a channel, balances the columns |
| Planning | `plan_add` | validates a batch, writes its records, lists the DMA tasks |
| Instruction stream | `build_txn`, `struct txn` | encodes the DMA tasks for this run |
| Run | `execute`, `invalidate`, `read_llrs` | starts the NPU, waits, copies the LLRs into the codeword |
| Entry points | `nr_irx_run`, `nr_irx_submit`, `nr_irx_flush` | one batch now, or all the PUSCHs of a slot in one run |

The layout is cached per context, as it only depends on the shape of the batch and the load of the columns.

### Kernel

- `nr_irx_aie_channel` copies the channel rows into the core's memory.
- `nr_irx_aie_shared_4rx` runs `nr_irx_aie_1layer` on an RX record with that channel:
  1. `front_1layer`: matched filter over the antennas, phase correction and channel magnitudes, 32 REs at a time;
  2. `blocks<NB>`: the LLRs of each modulation;
  3. `descramble`: sign changes from the scrambling words.

## Building and running

**NPU design:** the commands are at the top of `nr_irx_aie.py`. `aiecc.py` needs `--dynamic-objFifos`, because the number
of records per unit varies. Rebuild it after any change to the kernel, the design or `nr_irx_aie_rec.h`.

**Host module and test:** not in CMake yet. They compile with the flags of the OAI `inner_rx_aie` and `test_irx_aie`
targets, with the sources of this folder in place of the OAI ones.

**Environment:** the first three variables are needed.

| Variable | Value |
|---|---|
| `NR_IRX_AIE_DIR` | directory of `shared_ch_4rx.xclbin` and `shared_ch_4rx_insts.bin` |
| `NR_IRX_AIE_COLS` | `8` (the default, 4, is refused) |
| `NR_IRX_AIE_ROWS` | `4` |
| `NR_IRX_AIE_KEEPALIVE_US` | idle time before a keep-alive run, default 500; 0 disables it |


