# Single-layer inner RX on the AMD XDNA NPU, 8 x 4 cores

A variant of the NPU inner-RX module of `openair1/PHY/nr_phy_common/gpu/aie`, tuned for host CPU time and latency. It
runs the matched filter, LLRs and descrambling of the gNB's PUSCH and the UE's PDSCH on all 32 cores of the NPU, behind
the same offload interface (`nr_inner_rx_offload.h`).

**Supported:** 1 layer, 1/2/4 Rx, QPSK to 256QAM, bit-exact with the CPU receiver. Everything else stays on the CPU,
including 2-layer QPSK/16QAM, which the original module does offload.

- [Comparison](#comparison)
- [Code structure](#code-structure)
- [Building and running](#building-and-running)
- [Validation](#validation)
- [Known limits](#known-limits)

## Comparison

Three versions are compared:

| Version | Cores | How the data reaches the NPU |
|---|---|---|
| **Original** (`gpu/aie`) | 4 x 4 | separate streams for RX and channel; the host flushes its caches before each run |
| **First 8 x 4** (`compact_4rx`) | 8 x 4 | one stream, the channel repeated in every record; the host flushes its caches |
| **Current** (`shared_ch_4rx`) | 8 x 4 | one stream, each channel window sent once for several symbols; no flush |

### Full slot, module test

12 symbols of 273 PRB, in µs. The current version uses 28–61% less host CPU than the original and has 25–41% lower
latency.

| Rx | Modulation | CPU: original | CPU: first 8 x 4 | CPU: current | Latency: original | Latency: first 8 x 4 | Latency: current |
|---|---|---|---|---|---|---|---|
| 1 | QPSK | 45 | 83 | **32** | 173 | 195 | **130** |
| 1 | 16QAM | 55 | 76 | **33** | 175 | 192 | **130** |
| 1 | 64QAM | 109 | 99 | **43** | 250 | 214 | **149** |
| 1 | 256QAM | 70 | 89 | **43** | 213 | 203 | **150** |
| 2 | QPSK | 46 | 89 | **29** | 173 | 204 | **128** |
| 2 | 16QAM | 57 | 94 | **36** | 192 | 213 | **134** |
| 2 | 64QAM | 113 | 119 | **44** | 258 | 235 | **153** |
| 2 | 256QAM | 72 | 106 | **46** | 225 | 221 | **156** |
| 4 | QPSK | 49 | 111 | **34** | 175 | 228 | **132** |
| 4 | 16QAM | 60 | 117 | **43** | 201 | 234 | **150** |
| 4 | 64QAM | 115 | 143 | **51** | 272 | 262 | **166** |
| 4 | 256QAM | 75 | 131 | **53** | 244 | 254 | **172** |

### gNB, `nr_ulsim`

PUSCH inner-RX time per slot (symbol processing + offload flush), 273 PRB, 4 Rx, in µs:

| Modulation | Original | First 8 x 4 | Current |
|---|---|---|---|
| QPSK | 196 | 243 | **144** |
| 256QAM | 267 | 271 | **187** |

### Where the gain comes from

| Change | Effect |
|---|---|
| Records written with streaming stores | no cache flush before the run |
| RX gathered straight from `rxdataF` | the PHY no longer copies it into the staging first (gNB) |
| Channel window sent once per group of symbols | smaller records (1120 instead of 2144 words), less packing at 4 Rx |
| Only the LLR lines in use invalidated, next chunk prefetched | faster read-back of the LLRs |

### How it was measured

- **Machine:** hafnium (Ryzen AI Max+ 395), 2026-12-22, keep-alive on, all versions interleaved in one session.
- **Slot:** 10 symbols without RE map, one PTRS-like and one DMRS type-1 symbol. This is a 12-symbol variant of
  `test_irx_aie.c` that is not in this folder; the test here uses 5 symbols, so its times are lower.
- **Module test values:** median over 5 rounds and 3 channel amplitudes, each the median of 20 runs. CPU is the process CPU
  time of one run. Differences of a few µs are within the noise.
- **`nr_ulsim` values:** median of 4 runs of 200 slots.
- `final_benchmark.log` and `correctness.log` are older and describe the first 8 x 4 version.

## Code structure

| File | Role |
|---|---|
| `nr_irx_aie.cpp` | host module: packing, scheduling, NPU instruction stream, offload interface |
| `nr_irx_aie.py` | IRON design: tiles, streams, the loop each core runs |
| `compact_kernel.cc` | entry points of the tile kernel for this design |
| `nr_irx_aie_kernel.cc` | the receiver itself (shared source with the original; only its 1-layer part is built) |
| `nr_irx_aie_rec.h` | control header of a record, shared by host and kernel |
| `test_irx_aie.c` | module test against the CPU receiver |
| `shared_ch_4rx.xclbin`, `shared_ch_4rx_insts.bin` | the compiled design the module loads |
| `compact_4rx.xclbin`, `compact_4rx_insts.bin` | the first 8 x 4 design, no longer loaded |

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

**Host module and test:** not in CMake yet. They compile with the flags of the original `inner_rx_aie` and `test_irx_aie`
targets, with the sources of this folder in place of the original ones.

**Environment:** the first three variables are needed.

| Variable | Value |
|---|---|
| `NR_IRX_AIE_DIR` | directory of `shared_ch_4rx.xclbin` and `shared_ch_4rx_insts.bin` |
| `NR_IRX_AIE_COLS` | `8` (the default, 4, is refused) |
| `NR_IRX_AIE_ROWS` | `4` |
| `NR_IRX_AIE_KEEPALIVE_US` | idle time before a keep-alive run, default 500; 0 disables it |

## Validation

- **Module test:** 72 cases bit-exact with the CPU (4 modulations, 1/2/4 Rx, 3 amplitudes, RX staged and in place). It also
  covers several PUSCHs in one flush, and 60 random batches that check the channel sharing.
- **`nr_ulsim`:** with the same noise, error counts equal to the CPU receiver's at every SNR point of 9 setups: all
  modulations, 1/2/4 Rx, AWGN and TDL-A, PTRS, a 25-PRB allocation.
- **`nr_dlsim`:** codeword LLRs identical to the CPU receiver's in 5 setups, one slot each.

The NPU is not cache coherent. After a change to the packing or the read-back, trust the first run of a case rather than
repeated runs of the same input, which can hide stale data. The module test checks both.

