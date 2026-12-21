// V6.3: compact channel stride for this design only.
#define IRX_PACKED_CH_STRIDE 256
#include "nr_irx_aie_kernel.cc"

static_assert(NRX == 4 && NRX_T == 256 && NRX_W == 288);
static_assert(NR_IRX_AIE_OFF_HDR(NRX) == 1024);
constexpr int CTRL_WORDS = 96;
constexpr int PACK_CH_WORDS = NRX * IRX_PACKED_CH_STRIDE;
constexpr int CHANNEL_OFFSET = NRX * NRX_T + CTRL_WORDS;

static_assert(CHANNEL_OFFSET == 1120);
static_assert(CHANNEL_OFFSET + PACK_CH_WORDS == 2144);
static_assert(PACK_CH_WORDS == 1024);
static_assert(IRX_PACKED_CH_STRIDE == NRX_T);
static_assert(NL == 1);

extern "C" void nr_irx_aie_compact_4rx(int32_t *record, int16_t *out)
{
    int32_t *channel = record + CHANNEL_OFFSET;
    nr_irx_aie_1layer(record, channel, out);
}
