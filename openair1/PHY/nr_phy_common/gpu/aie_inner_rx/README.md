<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Inner receiver on the AMD XDNA NPU: OAI 4x4 against this version

`libinner_rx_aie.so` runs the inner receiver (matched filter, LLRs, descrambling) of the gNB's PUSCH and the UE's PDSCH on the
NPU of AMD Ryzen AI processors. This page compares it with the module OAI had before, on 4 x 4 cores (commit `ad45c0af57`).

This version has 35 to 54% less latency, 76% less with 2 layers and 16QAM, and uses 6 to 43% less host CPU time.

## Design

| | OAI 4x4 | This version |
|---|---|---|
| Compute tiles | 16 (4 columns x 4 rows) | 32 (8 columns x 4 rows) |
| 1 layer | QPSK to 256QAM, 1/2/4 Rx | the same |
| 2 layers | QPSK and 16QAM, 2/4 Rx (64QAM and 256QAM on the CPU) | the same |
| 1 and 2 layers in one xclbin | yes | yes |
| Data to the cores | RX and channel on separate streams | one stream: the channel once, then the symbols that share it |
| Host writes the data | before the run | while the NPU starts the run |
| Host reads the LLRs | after the end of the run | in three parts, while the NPU computes the next ones |

## Separate benchmark of the module alone

12 symbols of 273 PRB, in µs:

| Layers | Modulation | Rx | Latency: OAI 4x4 | Latency: this version | Change | Host CPU: OAI 4x4 | Host CPU: this version | Change |
|---|---|---|---|---|---|---|---|---|
| 1 | QPSK | 1 | 167 | **109** | −35% | 54 | **37** | −31% |
| 1 | QPSK | 2 | 170 | **108** | −36% | 55 | **42** | −24% |
| 1 | QPSK | 4 | 174 | **109** | −37% | 58 | **53** | −9% |
| 1 | 16QAM | 1 | 179 | **112** | −37% | 65 | **49** | −25% |
| 1 | 16QAM | 2 | 183 | **112** | −39% | 67 | **54** | −19% |
| 1 | 16QAM | 4 | 198 | **112** | −43% | 71 | **62** | −13% |
| 1 | 64QAM | 1 | 252 | **126** | −50% | 128 | **73** | −43% |
| 1 | 64QAM | 2 | 265 | **125** | −53% | 130 | **75** | −42% |
| 1 | 64QAM | 4 | 278 | **127** | −54% | 132 | **81** | −39% |
| 1 | 256QAM | 1 | 216 | **129** | −40% | 86 | **69** | −20% |
| 1 | 256QAM | 2 | 229 | **129** | −44% | 88 | **75** | −15% |
| 1 | 256QAM | 4 | 247 | **130** | −47% | 91 | **83** | −9% |
| 2 | QPSK | 2 | 243 | **120** | −51% | 69 | **55** | −20% |
| 2 | QPSK | 4 | 266 | **123** | −54% | 72 | **63** | −12% |
| 2 | 16QAM | 2 | 555 | **134** | −76% | 90 | **74** | −18% |
| 2 | 16QAM | 4 | 583 | **139** | −76% | 93 | **87** | −6% |
| 1 and 2 | 4 PUSCHs in one slot | 4 | 534 | **141** | −74% | 161 | **91** | −43% |

## In the gNB (`nr_ulsim`)

Inner receiver per slot (symbol processing and offload flush), 273 PRB, in µs:

| Layers | Modulation | OAI 4x4, 1 / 2 / 4 Rx | This version, 1 / 2 / 4 Rx | Change |
|---|---|---|---|---|
| 1 | QPSK | 181 / 191 / 207 | **112 / 121 / 114** | −38% / −37% / −45% |
| 1 | 16QAM | 198 / 196 / 234 | **130 / 119 / 130** | −34% / −39% / −44% |
| 1 | 64QAM | 260 / 269 / 301 | **130 / 149 / 132** | −50% / −45% / −56% |
| 1 | 256QAM | 233 / 242 / 270 | **138 / 137 / 148** | −41% / −43% / −45% |
| 2 | QPSK | – / 264 / 284 | **– / 125 / 126** | – / −53% / −56% |
| 2 | 16QAM | – / 559 / 579 | **– / 143 / 146** | – / −74% / −75% |

## LLRs

On these inputs both give the same LLRs, bit for bit, except with 2 layers and 16QAM: there, 0.9 to 3.5% of them differ, by at
most 32 (rms of the LLRs: 700 to 1260). In that case both have the block errors of the CPU receiver at all 12 SNR points through the waterfall in
`nr_ulsim` (MCS 8, 2 and 4 Rx, AWGN, 106 PRB, 100 slots per point).

## How this was measured

Ryzen AI Max+ 395, both modules built with the same compiler flags and run in turns on the same inputs. Module alone: medians of
five rounds of 200 runs, one every 400 µs, with the CPU clocks up and no deep idle states. `nr_ulsim`: 60 slots at 40 dB,
median of three runs, of seven for 64QAM with 2 Rx, whose times vary more.

## Building and running

It needs XRT and an mlir-aie 1.3.2 checkout with its `ironenv`:

```bash
mkdir -p build && cd build
cmake .. -GNinja -DENABLE_PHY_AIE=ON -DAIE_MLIR_AIE_DIR=$HOME/mlir-aie -DENABLE_TESTS=ON
ninja inner_rx_aie test_irx_aie nr_ulsim
ctest -R test_irx_aie
# 1 layer 256QAM, then 2 layers 16QAM
./nr_ulsim -n 100 -s 40 -S 40 -R 273 -r 273 -q 1 -z 4 -P -m 25 --loader.inner_rx.shlibversion _aie
./nr_ulsim -n 100 -s 40 -S 40 -R 273 -r 273 -q 1 -z 4 -P -m 10 -y 2 -W 2 --loader.inner_rx.shlibversion _aie
```
