/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Records of the AIE inner-RX module, shared by the tile kernel (nr_irx_aie_kernel.cc), the IRON design (nr_irx_aie.py: the
 * same numbers) and the host (nr_irx_aie.cpp). All have one size: NR_IRX_AIE_NRX rows of T REs (c16), then
 * NR_IRX_AIE_CTRL control words, a header first.
 *
 * Channel record: rows of the channel [layers][nb_rx][T] of a range of T REs, NR_IRX_AIE_NRX per record, and in its header the
 * words NR_IRX_AIE_HDR_NRXREC to NR_IRX_AIE_HDR_CHIDX. It gives no output.
 * RX record: the antennas' rows of a symbol for these REs, a nr_irx_aie_hdr_t and the scrambling words, a bit per LLR slot of
 * the output element from the first one on. It gives an output element of T * 8 int16: the LLRs [n][Qm layers], with 1 layer
 * and 64QAM [n][8], the last pair of each RE a filler.
 */

#ifndef NR_IRX_AIE_REC_H
#define NR_IRX_AIE_REC_H

#include <stdint.h>

#define NR_IRX_AIE_NRX 4 // rows of a record
#define NR_IRX_AIE_T 256 // REs per chunk
#define NR_IRX_AIE_OFF_HDR (NR_IRX_AIE_NRX * NR_IRX_AIE_T) // the control words
#define NR_IRX_AIE_HDR 16 // words of the header
#define NR_IRX_AIE_CTRL 96

// header words of a channel record
#define NR_IRX_AIE_HDR_NRXREC 13 // the first one of a unit: the RX records after its channel records
#define NR_IRX_AIE_HDR_NCHREC 14 // the first one of a unit: the channel records after it
#define NR_IRX_AIE_HDR_CHIDX 15 // its index in the unit
#define NR_IRX_AIE_MAX_CHREC 2 // channel records of a unit

enum {
  NR_IRX_AIE_SCR = 1, // descramble
  NR_IRX_AIE_2L = 2, // 2 layers
};

typedef struct {
  int32_t n; // REs of the chunk, up to T; 0: a filler record
  int32_t i0; // symbol RE of its first RE
  uint32_t length; // REs of the symbol (the scalar tail of nr_compute_llr)
  int32_t flags;
  int32_t qm, sh, nb_rx;
  int16_t cpe_r, cpe_i;
  int32_t scr_off; // words from the header to the scrambling words
  int32_t pad[7];
} nr_irx_aie_hdr_t;

#endif
