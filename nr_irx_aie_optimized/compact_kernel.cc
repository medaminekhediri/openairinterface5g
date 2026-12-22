/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Entry points of the single-layer design with shared channel windows (nr_irx_aie.py): a core gets a channel record, then
 * the RX records that use it, all REC words long in one stream.
 */

#define IRX_PACKED_CH_STRIDE 256
#include "nr_irx_aie_kernel.cc"

constexpr int CTRL_WORDS = 96;
constexpr int CH_WORDS = NRX * IRX_PACKED_CH_STRIDE;

static_assert(NRX == 4 && NRX_T == 256 && NL == 1);
static_assert(IRX_PACKED_CH_STRIDE == NRX_T);
static_assert(NR_IRX_AIE_OFF_HDR(NRX) == CH_WORDS); // both record types: 4 rows, then the control words

alignas(64) static int32_t window[CH_WORDS];

// keeps the channel rows of a channel record for the RX records after it
extern "C" void nr_irx_aie_channel(int32_t *rec)
{
  for (int i = 0; i < CH_WORDS; i += 16)
    aie::store_v(window + i, aie::load_v<16>(rec + i));
}

extern "C" void nr_irx_aie_shared_4rx(int32_t *rec, int16_t *out)
{
  nr_irx_aie_1layer(rec, window, out);
}
