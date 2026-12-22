/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Inner-RX offload module on the AMD XDNA NPU (AIE2P, Ryzen AI): lib inner_rx_aie.so, --loader.inner_rx.shlibversion
 * _aie. The single-layer receiver and the 2-layer QPSK / 16QAM one (nr_irx_aie_kernel.cc) run on COLS columns of ROWS
 * compute tiles over chunks of T REs. Where it fits, each core takes the same RE range of every symbol, its channel
 * window loaded once for the symbols that share an estimate; otherwise each symbol goes in one slice per column (the
 * first column rotating with the symbol), each column's chunks in groups of ROWS that its memtile splits over its
 * cores; see nr_irx_aie.py for the dataflow and gpu/aie/README.md for an overview. One
 * design per layer count, whose hardware context replaces the other's when a batch needs it. The DMA offsets and sizes
 * follow each batch (lengths, strides, RE maps, scrambling offsets), so the host writes the NPU instruction stream of
 * every run itself: per symbol and column one shim BD per stream, and the BD encoding of mlir-aie (AIEDmaToNpu.cpp,
 * AIETargetNPU.cpp: blockwrite, address patch, queue push, sync). The xclbin and the instruction stream aiecc generated
 * for the design give the transaction header and the shim channel of each stream.
 *
 * Buffers: one host-only buffer object per context with the RX, CH, REMAP and SCRAMBLE staging the PHY writes, and the
 * records of the run, two types of one size: a channel record (the antennas' channel rows of a range of T REs), then the
 * RX records (the antennas' RX rows, header and scrambling words) of the symbols that use this window, on the same core.
 * Both are gathered through the symbol's RE map here, so the kernel only sees contiguous REs. The NPU reads the records
 * alone.
 * They are written with streaming stores, which leave nothing in the caches: no flush before the run. The RX comes from the
 * staging or straight from rxdataF (register_host accepts any memory: only the host reads it). The chunk LLRs come back in
 * a second buffer object and are copied into the codeword.
 *
 * Environment: NR_IRX_AIE_DIR, directory of irx<nrx>l<layers>c<cols>r<rows>.xclbin and its _insts.bin (default:
 * nr_irx_aie/ next to the module); NR_IRX_AIE_COLS, NR_IRX_AIE_ROWS: the design (default 4 x 4);
 * NR_IRX_AIE_KEEPALIVE_US: idle time after which an empty run keeps the NPU awake
 * (default 500, 0: none; a run after a few milliseconds idle otherwise starts ~300 us late); NR_IRX_AIE_COMBINED: 0 to load
 * the 1-layer and 2-layer designs separately (one hardware context, swapped when the layer count changes) even where the
 * combined design irx<nrx>l12c<cols>r<rows> (both receivers, chosen per chunk) is there.
 */

#include <dlfcn.h>
#include <immintrin.h>
#include <unistd.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <memory>
#include <atomic>
#include <string>
#include <thread>
#include <vector>
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "nr_inner_rx_offload.h"
#include "nr_irx_aie_rec.h"

namespace {

constexpr int NRX = 4; // antennas of the design (fewer: the BDs read 4 rows, the kernel uses nb_rx)
constexpr int T = NR_IRX_AIE_T(NRX), W = NR_IRX_AIE_W(NRX);
constexpr uint32_t HDRW = NR_IRX_AIE_HDR;
constexpr uint32_t OUTW = T * 4;
static_assert(OUTW == 1024); // LLR words per chunk
constexpr uint32_t PAD = 4 * NRX * W; // words past each staging region a window or chunk may read

constexpr int MAX_COL = 8;

// a record, of either type (nr_irx_aie.py): NRX rows of T REs, then the control words
constexpr uint32_t CTRL_WORDS = 96;
constexpr uint32_t OFF_CTRL = NRX * T;
constexpr uint32_t REC_WORDS = OFF_CTRL + CTRL_WORDS;
static_assert(OFF_CTRL == NR_IRX_AIE_OFF_HDR(NRX) && REC_WORDS % 16 == 0);
static_assert(HDRW + (31 + T * 8) / 32 + 2 <= CTRL_WORDS);

// streams of a column: records, LLRs
enum { S_RX = 0, S_OUT, S_N };
constexpr int MM2S = 1, S2MM = 0; // npu.sync direction

struct chan {
  int col, dir, ch;
};

// one NPU transaction (XAie TXN 0.1, as aie-translate --aie-npu-to-binary writes it)
struct txn {
  std::vector<uint32_t> w;
  uint32_t nops = 0;
  void start(uint32_t h0, uint32_t h1)
  {
    w.assign({h0, h1, 0, 0});
    nops = 0;
  }
  void write32(uint32_t a, uint32_t v)
  {
    w.insert(w.end(), {0u, 0u, a, 0u, v, 24u});
    nops++;
  }
  void maskwrite(uint32_t a, uint32_t v, uint32_t m)
  {
    w.insert(w.end(), {3u, 0u, a, 0u, v, m, 28u});
    nops++;
  }
  void blockwrite(uint32_t a, const uint32_t bd[8])
  {
    w.insert(w.end(), {1u, 0u, a, 48u});
    w.insert(w.end(), bd, bd + 8);
    nops++;
  }
  void patch(uint32_t a, int arg, uint32_t plus)
  {
    w.insert(w.end(), {0x81u, 48u, 0u, 0u, 0u, 0u, a, 0u, (uint32_t)arg, 0u, plus, 0u});
    nops++;
  }
  void sync(const chan &c)
  {
    w.insert(w.end(), {0x80u, 16u, (uint32_t)c.dir | (uint32_t)c.col << 16, 1u << 8 | 1u << 16 | (uint32_t)c.ch << 24});
    nops++;
  }
  void finish()
  {
    w[2] = nops;
    w[3] = w.size() * 4;
  }
};

constexpr uint32_t tile(int col)
{
  return (uint32_t)col << 25;
}
constexpr uint32_t ctrl_reg(const chan &c)
{
  return tile(c.col) + 0x1D200 + (c.dir == MM2S ? 0x10 : 0) + c.ch * 8;
}

// a shim DMA task: buffer offset (words) of argument arg, length (words), d0 x d1n rows of stride d1s x steps of d2s
// (words; d0 0: linear), the whole repeated itn times itn steps of its apart (0: once)
struct task {
  int col, s; // stream
  int c0, c1; // chunks [c0, c1) of the column's it feeds
  int arg;
  uint32_t off, len, d0, d1n, d1s, d2s, itn, its;
};

struct design {
  std::string base; // irx<nrx>l<layers>c<cols>r<rows> in the artefact directory
  bool parsed;
  std::unique_ptr<xrt::hw_context> hw;
  xrt::kernel k;
  uint32_t h0, h1, ctrl_id; // transaction header, controller id field of the channels' control registers
  chan c[MAX_COL][S_N];
};

// one NPU run: the tasks of one batch, or of the batches of several contexts
struct plan {
  txn t;
  std::vector<task> tasks;
  struct ret {
    int16_t *dst;
    size_t src, n; // int16 in the output buffer, int16 into dst
    bool slot8; // single-layer 64QAM: the kernel's 4-pair slot per RE, the last pair a filler
  };
  std::vector<ret> chunks; // the LLRs of the chunks (not the fillers) back into the codewords
  int cnt[MAX_COL]; // output elements per column
  uint32_t load[MAX_COL]; // records per core of each column
  unsigned layers; // bit nl: a batch of nl layers
  void clear()
  {
    tasks.clear();
    chunks.clear();
    std::fill(cnt, cnt + MAX_COL, 0);
    std::fill(load, load + MAX_COL, 0);
    layers = 0;
  }
};

// The records of a batch on the array. A lane is a unit of one core: the window of a range of T REs, then the RX records of
// the symbols of a part, all sharing that window. The lanes of a part are consecutive, one per range; R consecutive lanes
// make a unit of a column, as long as its longest lane (fillers complete the others). Longest parts first, so that the
// lanes of a unit are of similar length.
struct layout {
  struct part {
    uint8_t cls, s0, len; // symbols [s0, s0 + len) of the class
    uint32_t lane; // its first lane
  } parts[NR_IRX_MAX_SYM];
  int nparts;
  uint32_t nlanes, nunits;
  uint32_t end; // records per core of the longest column
  uint32_t load[MAX_COL]; // records per core of each column, those of the run's previous batches included
  struct unit {
    uint8_t col, len;
    uint32_t in, out; // first record and output element, from the column's
  } units[NR_IRX_MAX_SYM * (65536 / T) / 4 + 1];
  uint32_t in[MAX_COL], out[MAX_COL]; // records and output elements of each column
};

} // namespace

// a context: its slices of the staging and output buffer objects, a batch submitted for flush
struct nr_irx_ctx {
  uint32_t base, obase; // words of its staging in g.stage, elements before its own in g.out
  char *stage_h;
  xrt::bo instr;
  plan pl;
  layout lay; // of the last batch planned, for these classes and column loads: a PUSCH keeps its shape over many slots
  struct shape {
    int ncls, nsym[NR_IRX_MAX_SYM];
    uint32_t range[NR_IRX_MAX_SYM], load[MAX_COL];
  } lay_of;
  bool busy;
  int nsym; // submitted, 0: none
  nr_irx_sym_t sym[NR_IRX_MAX_SYM];
  nr_irx_params_t p;
};

static struct {
  xrt::device dev;
  design dsg[4]; // per layer count, 3: the combined one; one hardware context at a time (a design takes the 8 columns)
  int cur; // the design with a context (index in dsg), 0: none
  bool combined; // the combined design serves both layer counts
  int cols, rows;
  nr_irx_ctx_t *ctx;
  int n;
  int max_nb_rx;
  uint32_t stride; // REs per staging row
  uint32_t max_in, max_out; // records and output elements per batch
  // staging regions (words) in the stage buffer
  uint32_t rx_sz, ch_sz, map_sz, scr_sz; // per symbol (RX and control rows, REMAP), per estimate (CH), per batch (SCRAMBLE)

  uint32_t o_rx, o_ch, o_map, o_scr,
           o_rec, stage_words;
  // the contexts' staging and output, one buffer object each (kernel arguments 3 and 4), sliced per context
  xrt::bo stage, out;
  int16_t *out_h;
  bool dev_open;
  // keep-alive: an empty transaction run after keepalive_us idle
  std::atomic<bool> keepalive_on, keepalive_stop; // a detached thread: the PHY may exit without shutdown
  std::atomic<int64_t> last_run_ns;
  xrt::bo empty_instr, empty_arg; // its own buffers: XRT does not bind a buffer another thread syncs
  bool failed;
  pthread_mutex_t lock, dev_lock; // contexts; the hardware context and the runs on it
} g = {.lock = PTHREAD_MUTEX_INITIALIZER, .dev_lock = PTHREAD_MUTEX_INITIALIZER};

static std::string art_dir(void)
{
  if (const char *e = getenv("NR_IRX_AIE_DIR"); e && *e)
    return e;
  Dl_info i;
  if (dladdr((void *)&art_dir, &i) && i.dli_fname) {
    std::string p = i.dli_fname;
    const size_t s = p.rfind('/');
    return (s == std::string::npos ? std::string(".") : p.substr(0, s)) + "/nr_irx_aie";
  }
  return "nr_irx_aie";
}

static bool read_file(const std::string &p, std::vector<uint32_t> &v)
{
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f)
    return false;
  const size_t n = f.tellg();
  f.seekg(0);
  v.resize(n / 4);
  return (bool)f.read((char *)v.data(), n) && n % 4 == 0;
}

// the transaction header, the controller id and the shim channel of each stream from aiecc's instruction stream: per
// fill of nr_irx_aie.py (the records of each column, then the LLRs of each column) a BD, its address patch, the control
// register's controller id and the queue push
static bool parse_template(const std::vector<uint32_t> &v, design &d)
{
  if (v.size() < 4 || v[3] != v.size() * 4)
    return false;
  d.h0 = v[0];
  d.h1 = v[1];
  int s = 0;

  const int n = 2 * g.cols;
  d.ctrl_id = 0;
  for (size_t i = 4, op = 0; op < v[2] && i < v.size(); op++) {
    const uint32_t code = v[i] & 0xff;
    if (code == 0) { // write32: a queue push
      const uint32_t a = v[i + 2], r = a & 0x1ffffff;

      if (r >= 0x1D204 &&
          r <= 0x1D21C && (r & 4)) {
        const uint32_t o = r - 0x1D204;

        const int col = s % g.cols;
        const int st = s < g.cols ? S_RX : S_OUT;

        if (s >= n ||
            int(a >> 25) != col ||
            o != (st == S_RX ? 16u : 0u))
          return false;
        d.c[col][st] = (chan){(int)(a >> 25), o >= 0x10 ? MM2S : S2MM, (int)((o & 0xf) / 8)};
        s++;
      }
      i += 6;
    } else if (code == 3) { // maskwrite
      d.ctrl_id = v[i + 4];
      i += 7;
    } else if (code == 1) {
      i += v[i + 3] / 4;
    } else if (code == 0x81) {
      i += 12;
    } else if (code == 0x80) {
      i += 4;
    } else {
      return false;
    }
  }
  return s == n && d.ctrl_id != 0;
}

static std::string design_base(int layers) // layers 12: the combined design
{
  (void)layers;
  return art_dir() + "/shared_ch_4rx";
}

// the design for nl layers with the hardware context (the other one's released first); under dev_lock
static design *use_design(int nl)
{
  const int i = g.combined ? 3 : nl;
  design &d = g.dsg[i];
  if (g.cur == i)
    return &d;
  d.base = design_base(i == 3 ? 12 : nl);
  if (!d.parsed) {
    std::vector<uint32_t> tmpl;
    if (!read_file(d.base + "_insts.bin", tmpl) || !parse_template(tmpl, d)) {
      fprintf(stderr, "[inner_rx_aie] no usable %s_insts.bin (set NR_IRX_AIE_DIR, NR_IRX_AIE_COLS / ROWS)\n", d.base.c_str());
      return NULL;
    }
    d.parsed = true;
  }
  if (g.cur) {
    g.dsg[g.cur].k = xrt::kernel();
    g.dsg[g.cur].hw.reset();
    g.cur = 0;
  }
  try {
    xrt::xclbin xb{std::string(d.base + ".xclbin")};
    g.dev.register_xclbin(xb);
    d.hw = std::make_unique<xrt::hw_context>(g.dev, xb.get_uuid());
    d.k = xrt::kernel(*d.hw, "MLIR_AIE");
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] %s.xclbin: %s\n", d.base.c_str(), e.what());
    return NULL;
  }
  g.cur = i;
  return &d;
}

static int env_int(const char *name, int def)
{
  const char *e = getenv(name);
  return e && *e ? atoi(e) : def;
}

// the device and the single-layer design; NULL if none
static design *open_device(void)
{
  if (g.dev_open)
    return g.cur ? &g.dsg[g.cur] : use_design(1);
  g.cols = env_int("NR_IRX_AIE_COLS", 4);
  g.rows = env_int("NR_IRX_AIE_ROWS", 4);

  if (g.cols != 8 || g.rows != 4)
    return NULL;
  try {
    g.dev = xrt::device(0);
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] no NPU: %s\n", e.what());
    return NULL;
  }
  g.dev_open = true;
  g.combined = env_int("NR_IRX_AIE_COMBINED", 1) && access((design_base(12) + ".xclbin").c_str(), R_OK) == 0;
  return use_design(1);
}

static int64_t now_ns(void)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the NPU leaves its active state within milliseconds of idle, and the next run then starts ~300 us late: an empty run
// (a transaction without operations) whenever the device is idle for period_us and not in use
static void keepalive_loop(int period_us)
{
  while (!g.keepalive_stop) {
    std::this_thread::sleep_for(std::chrono::microseconds(period_us / 2));
    if (now_ns() - g.last_run_ns < (int64_t)period_us * 1000 || pthread_mutex_trylock(&g.dev_lock) != 0)
      continue;
    try {
      if (g.cur) {
        design &d = g.dsg[g.cur];
        auto run = d.k(3, g.empty_instr, 16u, g.empty_arg, g.empty_arg, g.empty_arg);
        run.wait(std::chrono::milliseconds(100));
      }
    } catch (const std::exception &e) {
    }
    g.last_run_ns = now_ns();
    pthread_mutex_unlock(&g.dev_lock);
  }
  g.keepalive_on = false;
}

static void keepalive_end(void)
{
  g.keepalive_stop = true;
  while (g.keepalive_on)
    std::this_thread::sleep_for(std::chrono::microseconds(100));
}

extern "C" {

int nr_irx_shutdown(void);

int nr_irx_init(uint32_t max_re_per_symbol, int max_nb_rx, int nb_ctx)
{
  if (g.ctx || nb_ctx < 1 || max_nb_rx < 1 || max_nb_rx > NR_IRX_MAX_RX || max_re_per_symbol == 0 || max_re_per_symbol >= 65536)
    return -1;
  pthread_mutex_lock(&g.dev_lock);
  design *d = open_device();
  pthread_mutex_unlock(&g.dev_lock);
  if (!d)
    return -1;

  if (!g.combined || max_nb_rx > NRX)
    return -1;
  g.max_nb_rx = max_nb_rx;
  g.stride = (max_re_per_symbol + 15) & ~15u;
  // at most a window per RX record; fillers: those of the longest unit, a last unit with one lane (layout)
  g.max_out = NR_IRX_MAX_SYM * ((g.stride + T - 1) / T) + g.rows * NR_IRX_MAX_SYM;
  g.max_in = 2 * g.max_out;
  // the antennas' rows of the PUSCH stride (up to stride), the control row after the design's NRX rows
  g.rx_sz = (NRX + 1) * g.stride + T;
  g.ch_sz = 2 * max_nb_rx * g.stride;
  g.map_sz = g.stride / 2;
  g.scr_sz = NR_IRX_MAX_SYM * g.stride * 16 / 32 + 1;
  g.o_rx = 0;
  g.o_ch = g.o_rx + NR_IRX_MAX_SYM * g.rx_sz + PAD;
  g.o_map = g.o_ch + NR_IRX_MAX_CH * g.ch_sz + PAD;
  g.o_scr = g.o_map + NR_IRX_MAX_SYM * g.map_sz + PAD;
  g.o_rec = (g.o_scr + g.scr_sz + PAD + 15u) & ~15u; // whole cache lines from here on: streaming stores

  const uint64_t words = g.o_rec + uint64_t(g.max_in) * REC_WORDS;

  if (words * nb_ctx > UINT32_MAX / 4u)
    return -1;

  g.stage_words = uint32_t(words);
  g.ctx = new (std::nothrow) nr_irx_ctx_t[nb_ctx]();
  if (!g.ctx)
    return -1;
  g.n = nb_ctx;
  try {
    g.stage = xrt::bo(g.dev, (size_t)nb_ctx * g.stage_words * 4, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(3));
    g.out = xrt::bo(g.dev, (size_t)nb_ctx * g.max_out * OUTW * 4, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(4));
    char *stage_h = g.stage.map<char *>();
    g.out_h = g.out.map<int16_t *>();
    memset(stage_h, 0, (size_t)nb_ctx * g.stage_words * 4);
    for (int c = 0; c < nb_ctx; c++) {
      nr_irx_ctx_t *x = &g.ctx[c];
      x->instr = xrt::bo(g.dev, 1 << 20, XCL_BO_FLAGS_CACHEABLE, d->k.group_id(1));
      x->base = c * g.stage_words;
      x->obase = c * g.max_out;
      x->stage_h = stage_h + (size_t)x->base * 4;
    }
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] buffers: %s\n", e.what());
    nr_irx_shutdown();
    return -1;
  }
  const int ka = env_int("NR_IRX_AIE_KEEPALIVE_US", 500);
  if (ka > 0) {
    try {
      const design &dd = g.dsg[g.cur];
      const uint32_t e[4] = {dd.h0, dd.h1, 0, 16};
      g.empty_instr = xrt::bo(g.dev, 4096, XCL_BO_FLAGS_CACHEABLE, d->k.group_id(1));
      g.empty_arg = xrt::bo(g.dev, 4096, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(3));
      memcpy(g.empty_instr.map<uint32_t *>(), e, 16);
      g.empty_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      g.keepalive_stop = false;
      g.last_run_ns = now_ns();
      g.keepalive_on = true;
      std::thread(keepalive_loop, ka).detach();
      static bool registered = false;
      if (!registered) // stopped before the static buffer objects go, if the PHY exits without shutdown
        registered = atexit(keepalive_end) == 0;
    } catch (const std::exception &e) {
      fprintf(stderr, "[inner_rx_aie] keep-alive: %s\n", e.what());
    }
  }
  fprintf(stderr,
          "[inner_rx_aie] %s: Optimized Inner RX 1L 1/2/4RX MRC QPSK/16QAM/64QAM/256QAM (%s), "
          "%d x %d cores, %d RX staging capacity, chunks of %d REs\n",
          g.dev.get_info<xrt::info::device::name>().c_str(),
          g.combined ? "one design" : "a design each",
          g.cols,
          g.rows,
          NRX,
          T);
  return 0;
}

int nr_irx_shutdown(void)
{
  keepalive_end();
  delete[] g.ctx;
  g.ctx = NULL;
  g.stage = xrt::bo();
  g.out = xrt::bo();
  g.n = 0;
  for (int l = 1; l <= 3; l++) {
    g.dsg[l].k = xrt::kernel();
    g.dsg[l].hw.reset();
    g.dsg[l].parsed = false;
  }
  g.cur = 0;
  g.failed = false;
  return 0;
}

bool nr_irx_supported(int nb_layers, int nb_rx, int mod_order, int detector)
{
  (void)detector;

  // Single-layer receiver supporting 1, 2 and 4 RX antennas.
  return !g.failed
         && nb_layers == 1
         && (nb_rx == 1 || nb_rx == 2 || nb_rx == 4)
         && nb_rx <= g.max_nb_rx
         && (mod_order == 2 ||
             mod_order == 4 ||
             mod_order == 6 ||
             mod_order == 8);
}

nr_irx_ctx_t *nr_irx_acquire(void)
{
  nr_irx_ctx_t *x = NULL;
  pthread_mutex_lock(&g.lock);
  for (int c = 0; c < g.n && !x; c++)
    if (!g.ctx[c].busy) {
      x = &g.ctx[c];
      x->busy = true;
    }
  pthread_mutex_unlock(&g.lock);
  return x;
}

void nr_irx_release(nr_irx_ctx_t *ctx)
{
  pthread_mutex_lock(&g.lock);
  ctx->busy = false;
  ctx->nsym = 0;
  pthread_mutex_unlock(&g.lock);
}

void *nr_irx_staging(nr_irx_ctx_t *ctx, int k, int which)
{
  uint32_t *s = (uint32_t *)ctx->stage_h;
  switch (which) {
    case NR_IRX_STAGING_RX:
      return k >= 0 && k < NR_IRX_MAX_SYM ? s + g.o_rx + k * g.rx_sz : NULL;
    case NR_IRX_STAGING_CH:
      return k >= 0 && k < NR_IRX_MAX_CH ? s + g.o_ch + k * g.ch_sz : NULL;
    case NR_IRX_STAGING_REMAP:
      return k >= 0 && k < NR_IRX_MAX_SYM ? s + g.o_map + k * g.map_sz : NULL;
    case NR_IRX_STAGING_SCRAMBLE:
      return k == 0 ? s + g.o_scr : NULL;
    default:
      return NULL;
  }
}

// the host gathers the RX into the records, from any memory: no copy of rxdataF into the staging first
int nr_irx_register_host(const void *ptr, size_t bytes)
{
  (void)bytes;
  return ptr ? 0 : -1;
}

void *nr_irx_alloc_host(size_t bytes)
{
  (void)bytes;
  return NULL; // nothing better than malloc
}

int nr_irx_free_host(void *ptr)
{
  (void)ptr;
  return -1;
}

} // extern "C"

// word offset of p in [base, base + words) of the stage buffer, -1 if outside
static long stage_off(const nr_irx_ctx_t *x, const void *p, uint32_t base, uint32_t words)
{
  const char *c = (const char *)p, *b = x->stage_h + (size_t)base * 4;
  return p && c >= b && c < b + (size_t)words * 4 && (c - b) % 4 == 0 ? (long)((c - b) / 4) + base : -1;
}

// the transaction of a run: the tasks in the order of their first chunk, a column's LLR task ahead of the inputs of its
// first chunk; at most 4 queued per channel and 16 BDs per shim tile. A BD is recycled after a sync on a task whose chunks
// precede the next task's: the tasks of a shim tile all feed or drain its column, so every task feeding its cores up to
// them is queued by then, and the sync cannot wait on an unqueued input.
static int build_txn(const design &d, plan &P, size_t cap)
{
  txn &t = P.t;
  t.start(d.h0, d.h1);
  std::vector<task> &v = P.tasks;
  std::stable_sort(v.begin(), v.end(), [](const task &a, const task &b) { return a.c0 < b.c0; });
  struct q_t {
    std::vector<std::pair<int, int>> q; // (task, bd)
    bool used = false;
  } q[8][4];
  int free_bd[8];
  std::fill(free_bd, free_bd + 8, 0xffff);
  auto qref = [&](const chan &c) -> q_t & { return q[c.col][c.dir * 2 + c.ch]; };
  auto sync_oldest = [&](const chan &c) {
    q_t &qq = qref(c);
    t.sync(c);
    free_bd[c.col] |= 1 << qq.q.front().second;
    qq.q.erase(qq.q.begin());
  };
  for (size_t i = 0; i < v.size(); i++) {
    const task &k = v[i];

    if (k.s != S_RX && k.s != S_OUT)
      return -1;
    const chan &c = d.c[k.col][k.s];
    while (qref(c).q.size() >= 4 || !(free_bd[c.col] & 0xffff)) {
      // the channel on this tile whose oldest task ends first, before k starts
      const chan *best = NULL;
      int best_c1 = 0;
      for (int a = 0; a < 4; a++) {
        const q_t &qq = q[c.col][a];
        if (qq.q.empty())
          continue;
        const task &o = v[qq.q.front().first];
        if (o.c1 <= k.c0 && (!best || o.c1 < best_c1)) {
          best = &d.c[o.col][o.s];
          best_c1 = o.c1;
        }
      }
      if (!best)
        return -1;
      sync_oldest(*best);
    }
    const int bd = __builtin_ctz(free_bd[c.col]);
    free_bd[c.col] &= ~(1 << bd);
    uint32_t w[8] = {k.len, 0, 0, 0, 3u << 30, 2u << 24, 0, 1u << 25};
    if (k.d0) {
      w[3] = (k.d0 & 0x3ff) << 20;
      if (k.d1n > 1)
        w[4] |= (k.d1n & 0x3ff) << 20 | ((k.d1s - 1) & 0xfffff);
      else
        w[4] |= 1u << 20;
      w[5] |= (k.d2s - 1) & 0xfffff;
    }
    if (k.itn > 1)
      w[6] = ((k.itn - 1) & 0x3f) << 20 | ((k.its - 1) & 0xfffff);
    const uint32_t a = tile(c.col) + 0x1D000 + bd * 0x20;
    t.blockwrite(a, w);
    t.patch(a + 4, k.arg, k.off * 4);
    q_t &qq = qref(c);
    if (!qq.used) {
      t.maskwrite(ctrl_reg(c), d.ctrl_id, 0x1F00);
      qq.used = true;
    }
    t.write32(ctrl_reg(c) + 4, bd | (k.itn > 1 ? (k.itn - 1) << 16 : 0) | 0x80000000u);
    qq.q.push_back({(int)i, bd});
  }

  for (int stream : {S_RX, S_OUT})
    for (int col = 0; col < g.cols; ++col)
      while (!qref(d.c[col][stream]).q.empty())
        sync_oldest(d.c[col][stream]);
  t.finish();
  return t.w.size() * 4 <= cap ? 0 : -1;
}


// one cache line to the NPU: a streaming store, so there is nothing to flush before the run
static inline void stream_line(uint32_t *dst, const uint32_t *src)
{
#if defined(__AVX512F__)
  _mm512_stream_si512((__m512i *)dst, _mm512_load_si512(src));
#else
  for (int i = 0; i < 4; i++)
    _mm_stream_si128((__m128i *)dst + i, _mm_load_si128((const __m128i *)src + i));
#endif
}

// a row of n REs into a record, in whole lines: src[i], or src[map[i]] with a RE map, whose entries are below end (nothing
// is read from src + end on: it may be the end of rxdataF)
static void stream_row(uint32_t *dst, const uint32_t *src, const uint16_t *map, uint32_t n, uint32_t end)
{
  for (uint32_t i = 0; i < n; i += 16) {
    const uint32_t m = std::min(16u, n - i);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const auto lanes = [](uint32_t k) { return (__mmask16)(k >= 16 ? 0xffff : (1u << k) - 1); };
    const __mmask16 k = lanes(m);
    __m512i v;
    if (!map) {
      v = _mm512_maskz_loadu_epi32(k, src + i);
    } else {
      // DMRS and PTRS maps keep 16 REs within 32: a permutation of two vectors, otherwise a gather
      const uint32_t b = map[i];
      const __m512i idx = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(k, map + i));
      const __m512i d = _mm512_maskz_sub_epi32(k, idx, _mm512_set1_epi32(b));
      if (_mm512_cmplt_epu32_mask(d, _mm512_set1_epi32(32)) == 0xffff) {
        const uint32_t left = end - b;
        const __m512i lo = _mm512_maskz_loadu_epi32(lanes(left), src + b);
        const __m512i hi = left > 16 ? _mm512_maskz_loadu_epi32(lanes(left - 16), src + b + 16) : _mm512_setzero_si512();
        v = _mm512_permutex2var_epi32(lo, d, hi);
      } else {
        v = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k, idx, src, 4);
      }
    }
    _mm512_stream_si512((__m512i *)(dst + i), v);
#else
    (void)end;
    alignas(64) uint32_t v[16] = {0};
    for (uint32_t l = 0; l < m; l++)
      v[l] = src[map ? map[i + l] : i + l];
    stream_line(dst + i, v);
#endif
  }
}

// drops the cache lines of n int16 the NPU wrote (_mm_mfence before reading them)
static void invalidate(const int16_t *p, size_t n)
{
  const char *e = (const char *)(p + n);
  for (const char *c = (const char *)((uintptr_t)p & ~(uintptr_t)63); c < e; c += 64)
    _mm_clflushopt((void *)c);
}

// n LLRs of an output element into the codeword, out of the kernel's slots of 8 per RE with slot8 (single-layer 64QAM: the
// last pair is a filler). An element is a page, where the hardware prefetchers stop: the next one is prefetched here.
static void read_llrs(int16_t *dst, const int16_t *src, size_t n, bool slot8, const int16_t *next)
{
  size_t j = 0;
#if defined(__AVX512BW__)
  if (slot8) {
    alignas(64) static const uint16_t keep[32] = {0,  1,  2,  3,  4,  5,  8,  9,  10, 11, 12, 13, 16, 17, 18, 19,
                                                  20, 21, 24, 25, 26, 27, 28, 29, 0,  0,  0,  0,  0,  0,  0,  0};
    const __m512i idx = _mm512_load_si512(keep);
    for (; j + 32 <= n; j += 24, src += 32, next += 32) { // the 8 LLRs past the 24 are overwritten next
      _mm_prefetch((const char *)next, _MM_HINT_T0);
      _mm512_storeu_si512(dst + j, _mm512_permutexvar_epi16(idx, _mm512_loadu_si512(src)));
    }
  } else {
    for (; j + 32 <= n; j += 32, src += 32, next += 32) {
      _mm_prefetch((const char *)next, _MM_HINT_T0);
      _mm512_storeu_si512(dst + j, _mm512_loadu_si512(src));
    }
  }
#endif
  (void)next;
  if (!slot8)
    memcpy(dst + j, src, (n - j) * 2);
  else
    for (; j < n; j += 6, src += 8)
      memcpy(dst + j, src, 12);
}

// same channel window for the same REs: the channel estimate and the RE map of two symbols
static bool same_channel(const nr_irx_sym_t *a, const nr_irx_sym_t *b)
{
  return a->chF == b->chF && a->ch_stride == b->ch_stride && a->length == b->length && !a->re_map == !b->re_map
         && (!a->re_map || a->re_map == b->re_map || memcmp(a->re_map, b->re_map, a->length * sizeof(*a->re_map)) == 0);
}

// the layout of classes of nsym[i] symbols of range[i] ranges, at most m symbols per window; the units on the column that
// is free first
static void make_layout(layout &L, const int *nsym, const uint32_t *range, int ncls, int m, const uint32_t *load)
{
  const uint32_t C = g.cols, R = g.rows;
  L.nparts = 0;
  for (int len = m; len > 0; len--)
    for (int i = 0; i < ncls; i++) {
      const int q = (nsym[i] + m - 1) / m, lo = nsym[i] / q, nhi = nsym[i] % q; // nhi parts of lo + 1, q - nhi of lo
      const int n = len == lo + 1 ? nhi : len == lo ? q - nhi : 0, s0 = len == lo ? nhi * (lo + 1) : 0;
      for (int j = 0; j < n; j++)
        L.parts[L.nparts++] = {(uint8_t)i, (uint8_t)(s0 + j * len), (uint8_t)len, 0};
    }
  L.nlanes = 0;
  for (int i = 0; i < L.nparts; i++) {
    L.parts[i].lane = L.nlanes;
    L.nlanes += range[L.parts[i].cls];
  }
  L.nunits = (L.nlanes + R - 1) / R;
  std::copy(load, load + C, L.load);
  std::fill(L.in, L.in + C, 0);
  std::fill(L.out, L.out + C, 0);
  for (uint32_t u = 0, i = 0; u < L.nunits; u++) {
    while (i + 1 < (uint32_t)L.nparts && L.parts[i + 1].lane <= u * R)
      i++;
    const uint32_t c = std::min_element(L.load, L.load + C) - L.load, len = L.parts[i].len;
    L.units[u] = {(uint8_t)c, (uint8_t)len, L.in[c], L.out[c]};
    L.in[c] += (1 + len) * R;
    L.out[c] += len * R;
    L.load[c] += 1 + len;
  }
  L.end = *std::max_element(L.load, L.load + C);
}

// the batch of context x appended to the run P: its records after P's in each column, its LLRs into its slice of the
// output. On failure, P is left as it was.
static int plan_add(nr_irx_ctx_t *x, plan &P, const nr_irx_sym_t *sym, int nsym, const nr_irx_params_t *p)
{
  if (nsym < 1 || nsym > NR_IRX_MAX_SYM || !nr_irx_supported(p->nb_layers, p->nb_rx, p->mod_order, p->detector))
    return -1;
  const uint32_t qm = p->mod_order, nb_rx = p->nb_rx, C = g.cols, R = g.rows;
  uint32_t *stage = (uint32_t *)x->stage_h;
  const uint32_t *scr = stage + g.o_scr;

  // the symbols: validated, the rows their REs come from, their classes
  struct {
    const uint32_t *rx[NRX], *ch;
    const uint16_t *rx_map; // of the RX: NULL when extracted (staging)
    uint32_t end; // allocation REs its map reaches
  } src[NR_IRX_MAX_SYM];
  int ncls = 0, cls_sym[NR_IRX_MAX_SYM][NR_IRX_MAX_SYM], cls_n[NR_IRX_MAX_SYM];
  uint32_t cls_range[NR_IRX_MAX_SYM];
  for (int k = 0; k < nsym; k++) {
    const nr_irx_sym_t *s = &sym[k];
    auto &e = src[k];
    const bool direct = s->rx_ant[0] != NULL;
    const long rx = direct ? g.o_rx : stage_off(x, s->rxF, g.o_rx, NR_IRX_MAX_SYM * g.rx_sz);
    const long ch = stage_off(x, s->chF, g.o_ch, NR_IRX_MAX_CH * g.ch_sz);
    if (rx < 0 || (rx - g.o_rx) % g.rx_sz || ch < 0 || s->length == 0 || s->length > s->stride || s->stride > g.stride
        || s->ch_stride > g.stride || ch + nb_rx * s->ch_stride > g.o_map
        || (s->re_map && stage_off(x, s->re_map, g.o_map, NR_IRX_MAX_SYM * g.map_sz) < 0)
        || (s->scramble
            && (stage_off(x, s->scramble, g.o_scr, g.scr_sz) != g.o_scr || s->scramble_offset + s->length * qm > g.scr_sz * 32)))
      return -1;
    e.end = s->length;
    if (s->re_map) {
      uint16_t last = 0;
      for (uint32_t i = 0; i < s->length; i++)
        last = std::max(last, s->re_map[i]);
      e.end = last + 1;
    }
    if (e.end > s->ch_stride)
      return -1;
    for (uint32_t a = 0; a < nb_rx; a++) {
      e.rx[a] = direct ? (const uint32_t *)s->rx_ant[a] : stage + rx + a * s->stride;
      if (!e.rx[a])
        return -1;
    }
    e.rx_map = direct ? s->re_map : NULL;
    e.ch = stage + ch;
    int i = 0;
    while (i < ncls && !same_channel(&sym[cls_sym[i][0]], s))
      i++;
    if (i == ncls) {
      cls_n[ncls] = 0;
      cls_range[ncls++] = (s->length + T - 1) / T;
    }
    cls_sym[i][cls_n[i]++] = k;
  }

  // the symbols per window: a window more often keeps the columns even, less often saves records
  layout &L = x->lay;
  nr_irx_ctx_t::shape shape = {};
  shape.ncls = ncls;
  std::copy(cls_n, cls_n + ncls, shape.nsym);
  std::copy(cls_range, cls_range + ncls, shape.range);
  std::copy(P.load, P.load + C, shape.load);
  if (memcmp(&shape, &x->lay_of, sizeof(shape)) != 0) {
    const int most = *std::max_element(cls_n, cls_n + ncls);
    int best = 0;
    uint32_t end = 0, nunits = 0;
    for (int m = 1; m <= most; m++) {
      make_layout(L, cls_n, cls_range, ncls, m, P.load);
      if (!best || L.end < end || (L.end == end && L.nunits < nunits)) {
        best = m;
        end = L.end;
        nunits = L.nunits;
      }
    }
    make_layout(L, cls_n, cls_range, ncls, best, P.load);
    x->lay_of = shape;
  }

  uint32_t in0[MAX_COL + 1] = {0}, out0[MAX_COL + 1] = {0}; // the records of a column contiguous, so its LLRs
  for (uint32_t c = 0; c < C; c++) {
    in0[c + 1] = in0[c] + L.in[c];
    out0[c + 1] = out0[c] + L.out[c];
  }
  if (in0[C] > g.max_in || out0[C] > g.max_out)
    return -1;
  // record j (0: the channel) of a lane, and the output element of its record j > 0
  const auto record = [&](uint32_t lane, uint32_t j) {
    const auto &u = L.units[lane / R];
    return stage + g.o_rec + (size_t)(in0[u.col] + u.in + j * R + lane % R) * REC_WORDS;
  };
  const auto element = [&](uint32_t lane, uint32_t j) {
    const auto &u = L.units[lane / R];
    return out0[u.col] + u.out + (j - 1) * R + lane % R;
  };
  const auto channel_header = [&](uint32_t lane) {
    alignas(64) uint32_t ctl[HDRW] = {0};
    ctl[NR_IRX_AIE_HDR_EXTRA] = L.units[lane / R].len;
    stream_line(record(lane, 0) + OFF_CTRL, ctl);
  };
  const auto fillers = [&](uint32_t lane, uint32_t j) { // records j.. of the lane: headers with n 0
    alignas(64) static const uint32_t none[HDRW] = {0};
    for (; j <= L.units[lane / R].len; j++)
      stream_line(record(lane, j) + OFF_CTRL, none);
  };

  for (int i = 0; i < L.nparts; i++) {
    const auto &pt = L.parts[i];
    const int k0 = cls_sym[pt.cls][pt.s0];
    const nr_irx_sym_t *s0 = &sym[k0];
    const uint32_t length = s0->length;
    for (uint32_t r = 0, i0 = 0; i0 < length; r++, i0 += T) {
      uint32_t *rec = record(pt.lane + r, 0);
      const uint32_t n = std::min((uint32_t)T, length - i0);
      for (uint32_t a = 0; a < nb_rx; a++) {
        const uint32_t *ch = src[k0].ch + a * s0->ch_stride;
        if (s0->re_map)
          stream_row(rec + a * T, ch, s0->re_map + i0, n, src[k0].end);
        else
          stream_row(rec + a * T, ch + i0, NULL, n, n);
      }
      channel_header(pt.lane + r);
      fillers(pt.lane + r, pt.len + 1);
    }
    for (int j = 0; j < pt.len; j++) {
      const int k = cls_sym[pt.cls][pt.s0 + j];
      const nr_irx_sym_t *s = &sym[k];
      const auto &e = src[k];
      for (uint32_t r = 0, i0 = 0; i0 < length; r++, i0 += T) {
        const uint32_t n = std::min((uint32_t)T, length - i0), b0 = (s->scramble ? s->scramble_offset : 0) + i0 * qm;
        const uint32_t el = element(pt.lane + r, j + 1);
        uint32_t *rec = record(pt.lane + r, j + 1);
        for (uint32_t a = 0; a < nb_rx; a++)
          if (e.rx_map)
            stream_row(rec + a * T, e.rx[a], e.rx_map + i0, n, e.end);
          else
            stream_row(rec + a * T, e.rx[a] + i0, NULL, n, n);
        alignas(64) uint32_t ctl[CTRL_WORDS];
        nr_irx_aie_hdr_t *h = (nr_irx_aie_hdr_t *)ctl;
        *h = {};
        h->n = n;
        h->i0 = i0;
        h->length = length;
        h->flags = NR_IRX_AIE_CONTIG | (s->scramble ? NR_IRX_AIE_SCR : 0);
        h->scr_shift = b0 & 31;
        h->qm = qm;
        h->sh = p->output_shift;
        h->nb_rx = nb_rx;
        h->cpe_r = s->cpe.r;
        h->cpe_i = s->cpe.i;
        h->scr_off = HDRW;
        h->sym = k;
        h->out = el;
        uint32_t words = HDRW;
        if (s->scramble) {
          const uint32_t nw = (h->scr_shift + n * qm) / 32 + 2;
          memcpy(ctl + HDRW, scr + b0 / 32, nw * 4);
          words += nw;
        }
        for (uint32_t w = 0; w < words; w += 16)
          stream_line(rec + OFF_CTRL + w, ctl + w);
        P.chunks.push_back({s->llr_cw + (size_t)i0 * qm, (size_t)(x->obase + el) * OUTW * 2, (size_t)n * qm, qm == 6});
      }
    }
  }
  for (uint32_t lane = L.nlanes; lane < L.nunits * R; lane++) { // the cores without a lane in the last unit
    channel_header(lane);
    fillers(lane, 1);
  }
  _mm_sfence();

  // per column: the LLRs of the batch's records into the context's slice, ahead of their inputs, as the kernel writes them
  // (single-layer 64QAM: a slot of 4 LLR pairs per RE, compacted by the host; a strided output DMA dropping the filler
  // pair made the run ~3.5x slower)
  for (int s : {S_OUT, S_RX})
    for (uint32_t c = 0; c < C; c++) {
      const int c0 = P.cnt[c], c1 = c0 + (int)L.out[c];
      if (!L.out[c])
        continue;
      if (s == S_OUT)
        P.tasks.push_back(
            {(int)c, S_OUT, c0, c1, 1, (x->obase + out0[c]) * OUTW, L.out[c] * OUTW, OUTW / 2, 2, OUTW / 2, OUTW});
      else
        P.tasks.push_back({(int)c, S_RX, c0, c1, 0, x->base + g.o_rec + in0[c] * REC_WORDS, L.in[c] * REC_WORDS});
    }
  for (uint32_t c = 0; c < C; c++) {
    P.cnt[c] += L.out[c];
    P.load[c] = L.load[c];
  }
  P.layers |= 1u << p->nb_layers;
  return 0;
}

// runs P with the instruction buffer of context x, the LLRs copied into the codewords
static int execute(plan &P, nr_irx_ctx_t *x)
{
  if ((P.layers & 6) == 6 && !g.combined)
    return -1;
  pthread_mutex_lock(&g.dev_lock);
  design *d = use_design(P.layers & 4 ? 2 : 1);
  if (!d || build_txn(*d, P, x->instr.size()) != 0) {
    pthread_mutex_unlock(&g.dev_lock);
    return -1;
  }
  try {
    memcpy(x->instr.map<uint32_t *>(), P.t.w.data(), P.t.w.size() * 4);
    x->instr.sync(XCL_BO_SYNC_BO_TO_DEVICE, P.t.w.size() * 4, 0);
    auto run = d->k(3, x->instr, (unsigned)(P.t.w.size() * 4), g.stage, g.out, g.stage);
    if (run.wait(std::chrono::milliseconds(2000)) != ERT_CMD_STATE_COMPLETED) {
      fprintf(stderr, "[inner_rx_aie] run did not complete: the module is disabled\n");
      g.failed = true;
      pthread_mutex_unlock(&g.dev_lock);
      return -1;
    }
    g.last_run_ns = now_ns();
    pthread_mutex_unlock(&g.dev_lock);
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] run: %s\n", e.what());
    g.failed = true;
    pthread_mutex_unlock(&g.dev_lock);
    return -1;
  }
  // the lines of the LLRs only (an output element holds 8 per RE, whatever Qm): what bo.sync does, on whole elements
  for (const auto &c : P.chunks)
    invalidate(g.out_h + c.src, c.slot8 ? c.n / 6 * 8 : c.n);
  _mm_mfence();
  for (size_t i = 0; i < P.chunks.size(); i++) {
    const auto &c = P.chunks[i];
    read_llrs(c.dst, g.out_h + c.src, c.n, c.slot8, g.out_h + P.chunks[std::min(i + 1, P.chunks.size() - 1)].src);
  }
  return 0;
}

extern "C" {

int nr_irx_run(nr_irx_ctx_t *x, const nr_irx_sym_t *sym, int nsym, const nr_irx_params_t *p)
{
  x->pl.clear();
  return plan_add(x, x->pl, sym, nsym, p) == 0 ? execute(x->pl, x) : -1;
}

int nr_irx_submit(nr_irx_ctx_t *x, const nr_irx_sym_t *sym, int nsym, const nr_irx_params_t *p)
{
  if (nsym < 1 || nsym > NR_IRX_MAX_SYM || !nr_irx_supported(p->nb_layers, p->nb_rx, p->mod_order, p->detector))
    return -1;
  memcpy(x->sym, sym, nsym * sizeof(*sym));
  x->p = *p;
  x->nsym = nsym;
  return 0;
}

// the submitted batches in one run (the combined design; otherwise a run per batch)
int nr_irx_flush(nr_irx_ctx_t *const *ctx, int n, int *ret)
{
  int fails = 0;
  plan *P = NULL;
  nr_irx_ctx_t *x0 = NULL;
  for (int i = 0; i < n; i++) {
    nr_irx_ctx_t *x = ctx[i];
    ret[i] = 0;
    if (!x->nsym)
      continue;
    if (!g.combined) {
      ret[i] = nr_irx_run(x, x->sym, x->nsym, &x->p);
      fails += ret[i] != 0;
      x->nsym = 0;
      continue;
    }
    if (!P) {
      x0 = x;
      P = &x->pl;
      P->clear();
    }
    if (plan_add(x, *P, x->sym, x->nsym, &x->p) != 0) {
      ret[i] = -1;
      fails++;
      x->nsym = 0;
    }
  }
  if (P && !P->tasks.empty() && execute(*P, x0) != 0)
    for (int i = 0; i < n; i++)
      if (ctx[i]->nsym) {
        ret[i] = -1;
        fails++;
      }
  for (int i = 0; i < n; i++)
    ctx[i]->nsym = 0;
  return fails ? -1 : 0;
}

} // extern "C"
