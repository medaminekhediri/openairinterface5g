/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Inner-RX offload module on the AMD XDNA NPU (AIE2P, Ryzen AI): lib inner_rx_aie.so, --loader.inner_rx.shlibversion _aie.
 * 1 layer, QPSK to 256QAM, 1 / 2 / 4 Rx, and 2 layers, QPSK / 16QAM, 2 / 4 Rx, in one NPU design: PUSCHs of either kind share
 * a run. On COLS columns of ROWS compute tiles, over chunks of T REs; see nr_irx_aie.py for the dataflow. The DMA offsets and
 * sizes follow each batch, so the host writes the NPU instruction stream of every run itself, in the encoding of mlir-aie
 * (AIEDmaToNpu.cpp, AIETargetNPU.cpp); the one aiecc generates only gives the transaction header and the shim channel of each
 * stream. The records are written while the NPU starts the run, and the LLRs are read in parts while it computes the next ones
 * (SIG_BELL, SIG_RUN).
 *
 * The records of a run are of one size: the channel records of a range of T REs (the layers x nb_rx rows, NRX per record),
 * then the RX records (the antennas' RX rows, header and scrambling words) of the symbols that use this window, on the same
 * core. Both are gathered through the symbol's RE map here, so the kernel only sees contiguous REs, and the scrambling words
 * start at the chunk's first LLR, a bit per slot of its output.
 *
 * Environment: NR_IRX_AIE_DIR, directory of nr_irx_aie.xclbin and nr_irx_aie_insts.bin (default: nr_irx_aie/ next to the
 * module); NR_IRX_AIE_KEEPALIVE_US: idle time after which an empty run keeps the NPU awake (default 500, 0: none).
 */

#include <dlfcn.h>
#include <immintrin.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <memory>
#include <mutex>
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

constexpr int NRX = NR_IRX_AIE_NRX; // antennas of the design (fewer: the BDs read 4 rows, the kernel uses nb_rx)
constexpr int T = NR_IRX_AIE_T;
constexpr uint32_t HDRW = NR_IRX_AIE_HDR;
constexpr uint32_t VEC = 32; // REs per vector of the kernel
static_assert(T % VEC == 0);
constexpr uint32_t OUTW = T * 4;
static_assert(OUTW == 1024); // LLR words per chunk
constexpr uint32_t PAD = 4 * NRX * (T + VEC); // words past each staging region a window or chunk may read
constexpr uint32_t GUARD = 1024; // words around the records, out of reach of the prefetchers: a record in the caches is stale

constexpr int MAX_NL = 2; // layers
constexpr uint32_t MAX_CHREC = NR_IRX_AIE_MAX_CHREC;
static_assert(MAX_CHREC == MAX_NL);

constexpr int COLS = 8, ROWS = 4; // the array of cores (nr_irx_aie.py)

// a record, of either type (nr_irx_aie_rec.h): NRX rows of T REs, then the control words
constexpr uint32_t CTRL_WORDS = NR_IRX_AIE_CTRL;
constexpr uint32_t OFF_CTRL = NR_IRX_AIE_OFF_HDR;
constexpr uint32_t REC_WORDS = OFF_CTRL + CTRL_WORDS;
static_assert(REC_WORDS % 16 == 0 && sizeof(nr_irx_aie_hdr_t) == HDRW * 4);
static_assert(HDRW + T * 8 / 32 <= CTRL_WORDS);

// streams of a column: records, LLRs
enum { S_RX = 0, S_OUT, S_N };
constexpr int MM2S = 1, S2MM = 0; // npu.sync direction

// A run and the host signal each other with cache lines the NPU copies from host memory to host memory, so that a copy shows
// what precedes it in the transaction. BELL: the last run whose records are all in memory, copied ahead of the first record.
// The host writes the records while the run starts, some 50 us, and repeats a run that turns out to have started too early.
// RUN: the current run, copied after each part of the LLRs. The host reads a part while the next ones are computed, and the
// last one some 20 us before the driver reports the end of the run.
enum { SIG_BELL = 0, SIG_RUN, SIG_N };
constexpr uint32_t LINE = 16; // words
constexpr uint32_t PARTS = 3; // of the LLRs of a run, or as many as it has batches
constexpr uint32_t SIG_LINES = 64; // the copy of BELL, those of RUN
constexpr int QUEUE = 4; // tasks a shim DMA channel queues

struct chan {
  int col, dir, ch;
};

constexpr uint32_t tile(int col)
{
  return (uint32_t)col << 25;
}
constexpr uint32_t ctrl_reg(const chan &c)
{
  return tile(c.col) + 0x1D200 + (c.dir == MM2S ? 0x10 : 0) + c.ch * 8;
}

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
  // buffer descriptor id of the shim tile of col: len words at offset off (words) of argument arg, itn times, len further each
  // time it is used
  void bd(int col, int id, int arg, uint32_t off, uint32_t len, uint32_t itn = 1)
  {
    const uint32_t a = tile(col) + 0x1D000 + id * 0x20;
    w.insert(w.end(), {1u, 0u, a, 48u, len, 0u, 0u, 0u, 3u << 30, 2u << 24, itn > 1 ? (itn - 1) << 20 | (len - 1) : 0u, 1u << 25});
    nops++;
    patch(a + 4, arg, off * 4);
  }
  // task: the BD, repeated times, with a token at its end
  void push(const chan &c, int id, uint32_t times = 1)
  {
    write32(ctrl_reg(c) + 4, id | (times - 1) << 16 | 0x80000000u);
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

struct design {
  std::unique_ptr<xrt::hw_context> hw; // none: not loaded
  xrt::kernel k;
  uint32_t h0, h1, ctrl_id; // transaction header, controller id field of the channels' control registers
  chan c[COLS][S_N];
  chan sig_in, sig_out; // the signal lines
};

// one NPU run: one batch, or the batches of several contexts
struct plan {
  txn t;
  struct col {
    struct batch { // one shim DMA task each way
      uint32_t in, nin; // records: offset in the stage buffer, words
      uint32_t out, end; // LLRs: offset in the output buffer (words), chunks of the column up to the batch's last
    };
    std::vector<batch> batches;
    struct llrs { // of a chunk: n int16 into dst (n 0: a filler)
      int16_t *dst;
      uint32_t n;
      bool slot8; // single-layer 64QAM: the kernel's 4-pair slot per RE, the last pair a filler
    };
    std::vector<llrs> chunks; // in the order of the column's LLR stream
    struct part { // of the LLR stream, one per flag: chunks up to end from offset out (words) of the output buffer
      uint32_t out, end;
    };
    std::vector<part> parts;
  } cols[COLS];
  uint32_t load[COLS]; // records per core of each column
  uint32_t nflags;
  uint32_t kind; // of what the time of the run depends on
  void clear()
  {
    for (auto &c : cols) {
      c.batches.clear();
      c.chunks.clear();
    }
    std::fill(load, load + COLS, 0);
    kind = 0;
  }
};

// The records of a batch on the array. A lane is a unit of one core: the channel records of a range of T REs, then the
// RX records of the symbols of a part, all sharing that window. The lanes of a part are consecutive, one per range; R
// consecutive lanes make a unit of a column, as long as its longest lane (fillers complete the others). Longest parts
// first, so that the lanes of a unit are of similar length.
struct layout {
  struct part {
    uint8_t cls, s0, len; // symbols [s0, s0 + len) of the class
    uint32_t lane; // its first lane
  } parts[NR_IRX_MAX_SYM];
  int nparts;
  uint32_t nlanes, nunits;
  uint32_t end; // records per core of the longest column
  uint32_t load[COLS]; // records per core of each column, those of the run's previous batches included
  struct unit {
    uint8_t col, len;
    uint32_t in, out; // first record and output element, from the column's
  } units[NR_IRX_MAX_SYM * (65536 / T) / 4 + 1];
  uint32_t in[COLS], out[COLS]; // records and output elements of each column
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
    int ncls, nsym[NR_IRX_MAX_SYM], chrec;
    uint32_t range[NR_IRX_MAX_SYM], load[COLS];
  } lay_of;
  xrt::run run; // the last run on its buffers, which may not be complete yet when its LLRs are read
  bool busy;
  // the batch: submitted (nsym 0: none), then planned
  int nsym;
  nr_irx_sym_t sym[NR_IRX_MAX_SYM];
  nr_irx_params_t p;
  struct {
    const uint32_t *rx[NRX], *ch;
    const uint16_t *rx_map; // of the RX: NULL when extracted (staging)
    uint32_t end; // allocation REs its map reaches
  } src[NR_IRX_MAX_SYM]; // the rows the REs of each symbol come from
  int cls_sym[NR_IRX_MAX_SYM][NR_IRX_MAX_SYM]; // the symbols of each class
  uint32_t in0[COLS + 1], out0[COLS + 1]; // the records of a column are contiguous, so its LLRs: the first ones
};

constexpr int FIRST_RUNS = 5; // of a kind, to learn its timing
constexpr int MIN_PATIENCE = 16, MAX_PATIENCE = 1024;

static struct {
  xrt::device dev;
  design d;
  nr_irx_ctx_t *ctx;
  int n;
  int max_nb_rx;
  uint32_t stride; // REs per staging row
  uint32_t max_in, max_out; // records and output elements per batch
  // staging regions (words) in the stage buffer
  uint32_t rx_sz, ch_sz, map_sz, scr_sz; // per symbol (RX and control rows, REMAP), per estimate (CH), per batch (SCRAMBLE)

  uint32_t o_rx, o_ch, o_map, o_scr, o_rec, stage_words;
  // the contexts' staging and output, one buffer object each (kernel arguments 3 and 4), sliced per context
  xrt::bo stage, out;
  int16_t *out_h;
  uint32_t o_sig_in, o_sig_out; // the signal lines (words) in the stage and the output buffer, after the contexts' slices
  uint32_t *sig_in;
  volatile uint32_t *sig_out;
  uint32_t run_id;
  // The runs still to submit after their records are written, not before. That many after a run that started too early, which
  // is some 1 in 2000: few, as each is later by the time to write the records, but more every time it happens again soon.
  int patient, patience;
  int ahead; // runs submitted ahead of their records since the last one that started too early
  // when to look for the first LLRs of a kind of run, in ns from its submission (read_run)
  struct {
    uint32_t kind;
    int n; // runs seen, up to FIRST_RUNS
    int32_t start, ready[FIRST_RUNS];
  } timing[64];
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

// the transaction header, the controller id and the shim channel of each stream from aiecc's instruction stream: per fill and
// drain of nr_irx_aie.py (the records of each column, the LLRs of each column, the signals in and out) a BD, its address
// patch, the control register's controller id and the queue push
static bool parse_template(const std::vector<uint32_t> &v, design &d)
{
  if (v.size() < 4 || v[3] != v.size() * 4)
    return false;
  d.h0 = v[0];
  d.h1 = v[1];
  d.ctrl_id = 0;
  int s = 0;
  const int n = 2 * COLS + 2;
  for (size_t i = 4, op = 0; op < v[2] && i < v.size(); op++) {
    const uint32_t code = v[i] & 0xff;
    if (code == 0) { // write32: a queue push
      const uint32_t a = v[i + 2], o = (a & 0x1ffffff) - 0x1D204;
      if (o <= 0x18 && o % 8 == 0) {
        const chan c = {(int)(a >> 25), o >= 0x10 ? MM2S : S2MM, (int)(o % 16 / 8)};
        const bool in = s < COLS || s == 2 * COLS;
        if (s >= n || c.col >= COLS || c.dir != (in ? MM2S : S2MM) || (s < 2 * COLS && c.col != s % COLS))
          return false;
        (s < COLS ? d.c[s][S_RX] : s < 2 * COLS ? d.c[s - COLS][S_OUT] : in ? d.sig_in : d.sig_out) = c;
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
  return s == n && d.ctrl_id != 0 && d.sig_in.col == d.sig_out.col;
}

// the device and the design, loaded on the first call; NULL if none. Under dev_lock.
static design *open_device(void)
{
  design &d = g.d;
  if (d.hw)
    return &d;
  if (!g.dev_open) {
    try {
      g.dev = xrt::device(0);
    } catch (const std::exception &e) {
      fprintf(stderr, "[inner_rx_aie] no NPU: %s\n", e.what());
      return NULL;
    }
    g.dev_open = true;
  }
  const std::string base = art_dir() + "/nr_irx_aie";
  std::vector<uint32_t> tmpl;
  if (!read_file(base + "_insts.bin", tmpl) || !parse_template(tmpl, d)) {
    fprintf(stderr, "[inner_rx_aie] no usable %s_insts.bin (set NR_IRX_AIE_DIR)\n", base.c_str());
    return NULL;
  }
  try {
    xrt::xclbin xb{base + ".xclbin"};
    g.dev.register_xclbin(xb);
    d.hw = std::make_unique<xrt::hw_context>(g.dev, xb.get_uuid());
    d.k = xrt::kernel(*d.hw, "MLIR_AIE");
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] %s.xclbin: %s\n", base.c_str(), e.what());
    d.hw.reset();
    return NULL;
  }
  return &d;
}

static int env_int(const char *name, int def)
{
  const char *e = getenv(name);
  return e && *e ? atoi(e) : def;
}

static int64_t now_ns(void)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Waits for the end of a run and drops its handle, of which other contexts may have copies. XRT may abort the process when the
// handle of a run goes that was not seen to end: that of a run that does not end is kept.
static bool end_run(xrt::run &r)
{
  if (!r)
    return true;
  static std::mutex one;
  const std::lock_guard<std::mutex> lock(one);
  try {
    if (r.wait(std::chrono::milliseconds(2000)) == ERT_CMD_STATE_COMPLETED) {
      r = xrt::run();
      return true;
    }
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] run: %s\n", e.what());
  }
  new xrt::run(std::move(r));
  fprintf(stderr, "[inner_rx_aie] run did not complete: the module is disabled\n");
  g.failed = true;
  return false;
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
      if (g.d.hw && !g.failed) {
        auto run = g.d.k(3, g.empty_instr, 16u, g.empty_arg, g.empty_arg, g.empty_arg);
        end_run(run);
      }
    } catch (const std::exception &e) {
    }
    g.last_run_ns = now_ns();
    pthread_mutex_unlock(&g.dev_lock);
  }
  g.keepalive_on = false;
}

// writes back and drops the cache lines of [p, p + bytes): the NPU reads and writes memory past the CPU caches, and a
// streaming store to a cached line stays in them
static void flush_lines(const void *p, size_t bytes)
{
  const char *e = (const char *)p + bytes;
  for (const char *c = (const char *)((uintptr_t)p & ~(uintptr_t)63); c < e; c += 64)
    _mm_clflushopt((void *)c);
}

// The keep-alive stopped, the last runs over and their handles gone: before the device and the buffers, also when the PHY exits
// without shutdown
static void stop(void)
{
  g.keepalive_stop = true;
  while (g.keepalive_on)
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  for (int c = 0; g.ctx && c < g.n; c++)
    end_run(g.ctx[c].run);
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
  g.max_nb_rx = max_nb_rx;
  g.stride = (max_re_per_symbol + 15) & ~15u;
  g.patient = 2; // the first runs touch their memory for the first time
  g.patience = MIN_PATIENCE;
  g.ahead = 0;
  // at most a window (MAX_CHREC records) per RX record; fillers: those of the longest unit, a last unit with one lane (layout)
  g.max_out = NR_IRX_MAX_SYM * ((g.stride + T - 1) / T) + ROWS * NR_IRX_MAX_SYM;
  g.max_in = (MAX_CHREC + 1) * g.max_out;
  // the antennas' rows of the PUSCH stride (up to stride), the control row after the design's NRX rows
  g.rx_sz = (NRX + 1) * g.stride + T;
  g.ch_sz = MAX_NL * max_nb_rx * g.stride;
  g.map_sz = g.stride / 2;
  g.scr_sz = NR_IRX_MAX_SYM * g.stride * 16 / 32 + 1;
  g.o_rx = 0;
  g.o_ch = g.o_rx + NR_IRX_MAX_SYM * g.rx_sz + PAD;
  g.o_map = g.o_ch + NR_IRX_MAX_CH * g.ch_sz + PAD;
  g.o_scr = g.o_map + NR_IRX_MAX_SYM * g.map_sz + PAD;
  g.o_rec = (g.o_scr + g.scr_sz + GUARD + 15u) & ~15u; // whole cache lines from here on: streaming stores

  const uint64_t words = g.o_rec + uint64_t(g.max_in) * REC_WORDS + GUARD;

  if (words * nb_ctx > UINT32_MAX / 4u)
    return -1;

  g.stage_words = uint32_t(words);
  g.ctx = new (std::nothrow) nr_irx_ctx_t[nb_ctx]();
  if (!g.ctx)
    return -1;
  g.n = nb_ctx;
  try {
    g.o_sig_in = nb_ctx * g.stage_words;
    g.o_sig_out = nb_ctx * g.max_out * OUTW;
    const size_t stage_bytes = (g.o_sig_in + SIG_N * LINE) * 4ul, out_bytes = (g.o_sig_out + SIG_LINES * LINE) * 4ul;
    g.stage = xrt::bo(g.dev, stage_bytes, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(3));
    g.out = xrt::bo(g.dev, out_bytes, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(4));
    char *stage_h = g.stage.map<char *>();
    g.out_h = g.out.map<int16_t *>();
    g.sig_in = (uint32_t *)stage_h + g.o_sig_in;
    g.sig_out = (uint32_t *)g.out_h + g.o_sig_out;
    memset(stage_h, 0, stage_bytes);
    memset(g.out_h, 0, out_bytes);
    flush_lines(stage_h, stage_bytes);
    flush_lines(g.out_h, out_bytes);
    _mm_mfence();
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
  static bool registered = false;
  if (!registered)
    registered = atexit(stop) == 0;
  const int ka = env_int("NR_IRX_AIE_KEEPALIVE_US", 500);
  if (ka > 0) {
    try {
      const uint32_t e[4] = {d->h0, d->h1, 0, 16};
      g.empty_instr = xrt::bo(g.dev, 4096, XCL_BO_FLAGS_CACHEABLE, d->k.group_id(1));
      g.empty_arg = xrt::bo(g.dev, 4096, XRT_BO_FLAGS_HOST_ONLY, d->k.group_id(3));
      memcpy(g.empty_instr.map<uint32_t *>(), e, 16);
      g.empty_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      g.keepalive_stop = false;
      g.last_run_ns = now_ns();
      g.keepalive_on = true;
      std::thread(keepalive_loop, ka).detach();
    } catch (const std::exception &e) {
      fprintf(stderr, "[inner_rx_aie] keep-alive: %s\n", e.what());
    }
  }
  fprintf(stderr,
          "[inner_rx_aie] %s: 1 layer, QPSK to 256QAM, 1 / 2 / 4 Rx, and 2 layers, QPSK / 16QAM, 2 / 4 Rx, "
          "%d x %d cores, chunks of %d REs\n",
          g.dev.get_info<xrt::info::device::name>().c_str(),
          COLS,
          ROWS,
          T);
  return 0;
}

int nr_irx_shutdown(void)
{
  stop();
  delete[] g.ctx;
  g.ctx = NULL;
  g.stage = xrt::bo();
  g.out = xrt::bo();
  g.n = 0;
  g.d.k = xrt::kernel();
  g.d.hw.reset();
  g.failed = false;
  return 0;
}

bool nr_irx_supported(int nb_layers, int nb_rx, int mod_order, int detector)
{
  (void)detector;

  if (g.failed || nb_rx > g.max_nb_rx)
    return false;
  if (nb_layers == 1)
    return (nb_rx == 1 || nb_rx == 2 || nb_rx == 4) && (mod_order == 2 || mod_order == 4 || mod_order == 6 || mod_order == 8);
  // 2 layers, QPSK / 16QAM: the exact ML, which is also the CPU's L-best; the kernel has no detector for 64 / 256QAM
  return nb_layers == 2 && (nb_rx == 2 || nb_rx == 4) && (mod_order == 2 || mod_order == 4);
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

// The transaction of a run. BELL is copied first, then the inputs start, then the outputs, whose first LLRs come some us later.
// Each column's LLRs come in parts, RUN is copied once those of the same rank have arrived in all columns. At most QUEUE tasks
// wait in a channel: the next ones follow the token of an earlier one, for inputs once the LLRs of a whole batch are there.
static int build_txn(const design &d, plan &P, size_t cap)
{
  txn &t = P.t;
  t.start(d.h0, d.h1);
  size_t most = 0;
  for (const auto &c : P.cols)
    most = std::max(most, c.chunks.size());
  const uint32_t rounds = (most / ROWS + PARTS - 1) / PARTS; // per part, but the last one of a batch

  struct push {
    uint32_t off, len, times; // of its BD, NULL times: the previous push's
    uint32_t end; // chunks of the column up to its last
    int bd;
    bool last; // use of its BD
  };
  struct queue {
    std::vector<push> v;
    size_t next = 0, done = 0;
  } q[COLS][S_N];
  uint32_t nflags = 0;
  for (int c = 0; c < COLS; c++) {
    P.cols[c].parts.clear();
    uint32_t end = 0;
    for (const auto &b : P.cols[c].batches) {
      q[c][S_RX].v.push_back({b.in, b.nin, 1, b.end, 0, true});
      const uint32_t part = rounds * ROWS, full = (b.end - end) / part;
      for (uint32_t off = b.out, i = 0; end < b.end; i++) {
        const uint32_t n = std::min(part, b.end - end);
        end += n;
        const uint32_t times = i == 0 ? std::max(full, 1u) : i == full ? 1 : 0;
        q[c][S_OUT].v.push_back({off, n * OUTW, times, end, 0, end == b.end || i + 1 == full});
        P.cols[c].parts.push_back({off, end});
        off += n * OUTW;
      }
    }
    nflags = std::max(nflags, (uint32_t)P.cols[c].parts.size());
  }
  if (nflags == 0 || nflags >= SIG_LINES)
    return -1;
  P.nflags = nflags;

  int free_bd[COLS];
  std::fill(free_bd, free_bd + COLS, 0xffff);
  enum { BD_BELL = 13, BD_RUN, BD_SIG };
  free_bd[d.sig_in.col] = (1 << BD_BELL) - 1;
  const auto describe = [&](int c, int s, size_t i) { // the BD of push i
    push &p = q[c][s].v[i];
    if (!p.times) {
      p.bd = q[c][s].v[i - 1].bd;
      return;
    }
    p.bd = __builtin_ctz(free_bd[c]);
    free_bd[c] &= ~(1 << p.bd);
    t.bd(c, p.bd, s == S_RX ? 0 : 1, p.off, p.len, p.times);
  };
  const auto feed = [&](int c, int s) {
    queue &k = q[c][s];
    for (; k.next < k.v.size() && k.next - k.done < QUEUE; k.next++) {
      describe(c, s, k.next);
      t.push(d.c[c][s], k.v[k.next].bd);
    }
  };
  const auto sync = [&](int c, int s) {
    queue &k = q[c][s];
    t.sync(d.c[c][s]);
    if (k.v[k.done].last)
      free_bd[c] |= 1 << k.v[k.done].bd;
    k.done++;
  };
  const auto control = [&](const chan &c) { t.maskwrite(ctrl_reg(c), d.ctrl_id, 0x1F00); };

  control(d.sig_out);
  control(d.sig_in);
  t.bd(d.sig_out.col, BD_SIG, 1, g.o_sig_out, LINE, 1 + nflags);
  t.push(d.sig_out, BD_SIG, 1 + nflags);
  t.bd(d.sig_in.col, BD_BELL, 0, g.o_sig_in + SIG_BELL * LINE, LINE);
  t.push(d.sig_in, BD_BELL);
  t.bd(d.sig_in.col, BD_RUN, 0, g.o_sig_in + SIG_RUN * LINE, LINE);
  for (int c = 0; c < COLS; c++)
    if (!q[c][S_RX].v.empty()) {
      control(d.c[c][S_RX]);
      describe(c, S_RX, 0);
    }
  t.sync(d.sig_in); // BELL is read
  for (int c = 0; c < COLS; c++)
    if (!q[c][S_RX].v.empty()) {
      t.push(d.c[c][S_RX], q[c][S_RX].v[0].bd);
      q[c][S_RX].next = 1;
    }
  for (int c = 0; c < COLS; c++)
    if (!q[c][S_RX].v.empty()) {
      control(d.c[c][S_OUT]);
      feed(c, S_OUT);
      feed(c, S_RX);
    }
  int copies = 0; // of RUN, queued
  for (uint32_t f = 0; f < nflags; f++) {
    for (int c = 0; c < COLS; c++) {
      queue &in = q[c][S_RX], &out = q[c][S_OUT];
      if (out.done == out.v.size())
        continue;
      const uint32_t end = out.v[out.done].end;
      sync(c, S_OUT);
      feed(c, S_OUT);
      while (in.next < in.v.size() && in.next > in.done && in.v[in.done].end <= end) {
        sync(c, S_RX);
        feed(c, S_RX);
      }
    }
    if (copies == QUEUE) {
      t.sync(d.sig_in);
      copies--;
    }
    t.push(d.sig_in, BD_RUN);
    copies++;
  }
  for (int c = 0; c < COLS; c++)
    while (q[c][S_RX].done < q[c][S_RX].v.size())
      sync(c, S_RX);
  while (copies--)
    t.sync(d.sig_in);
  t.sync(d.sig_out);
  t.finish();
  return t.w.size() * 4 <= cap ? 0 : -1;
}

// stream_line writes a line in one piece, so that the NPU never sees half a header
#if defined(__AVX512F__)
constexpr bool WHOLE_LINES = true;
#else
constexpr bool WHOLE_LINES = false;
#endif

// one cache line to the NPU: a streaming store. Nothing else touches the records, which are not in the caches then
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
// is read from src + end on: it may be the end of rxdataF); zeros up to the kernel's vector of VEC REs, over which the 16QAM
// receiver takes one shift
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
  alignas(64) static const uint32_t zeros[16] = {0};
  for (uint32_t i = (n + 15) & ~15u; i % VEC; i += 16)
    stream_line(dst + i, zeros);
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

// channel records of a window: the rows of the layers, NRX per record
static uint32_t channel_records(int nl, int nb_rx)
{
  return (nl * nb_rx + NRX - 1) / NRX;
}

// same channel window for the same REs: the channel estimate and the RE map of two symbols
static bool same_channel(const nr_irx_sym_t *a, const nr_irx_sym_t *b)
{
  return a->chF == b->chF && a->ch_stride == b->ch_stride && a->length == b->length && !a->re_map == !b->re_map
         && (!a->re_map || a->re_map == b->re_map || memcmp(a->re_map, b->re_map, a->length * sizeof(*a->re_map)) == 0);
}

// the layout of classes of nsym[i] symbols of range[i] ranges, at most m symbols per window; the units on the column that
// is free first
static void make_layout(layout &L,
                        const int *nsym,
                        const uint32_t *range,
                        int ncls,
                        int m,
                        const uint32_t *load,
                        uint32_t chrec)
{
  const uint32_t C = COLS, R = ROWS;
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
    L.in[c] += (chrec + len) * R;
    L.out[c] += len * R;
    L.load[c] += chrec + len;
  }
  L.end = *std::max_element(L.load, L.load + C);
}

// the batch of context x appended to the run P: its records after P's in each column, its LLRs into its slice of the
// output. On failure, P is left as it was.
static int plan_add(nr_irx_ctx_t *x, plan &P)
{
  const nr_irx_params_t *p = &x->p;
  const nr_irx_sym_t *sym = x->sym;
  const int nsym = x->nsym;
  if (!end_run(x->run) || !nr_irx_supported(p->nb_layers, p->nb_rx, p->mod_order, p->detector))
    return -1;
  const uint32_t nl = p->nb_layers, qm = p->mod_order, nb_rx = p->nb_rx, C = COLS, R = ROWS;
  const uint32_t bits = nl * qm, chrec = channel_records(nl, nb_rx); // bits: LLRs per RE
  uint32_t *stage = (uint32_t *)x->stage_h;

  // the symbols: validated, the rows their REs come from, their classes
  int ncls = 0, cls_n[NR_IRX_MAX_SYM];
  uint32_t cls_range[NR_IRX_MAX_SYM];
  for (int k = 0; k < nsym; k++) {
    const nr_irx_sym_t *s = &sym[k];
    auto &e = x->src[k];
    const bool direct = s->rx_ant[0] != NULL;
    const long rx = direct ? g.o_rx : stage_off(x, s->rxF, g.o_rx, NR_IRX_MAX_SYM * g.rx_sz);
    const long ch = stage_off(x, s->chF, g.o_ch, NR_IRX_MAX_CH * g.ch_sz);
    if (rx < 0 || (rx - g.o_rx) % g.rx_sz || ch < 0 || s->length == 0 || s->length > s->stride || s->stride > g.stride
        || s->ch_stride > g.stride || ch + nl * nb_rx * s->ch_stride > g.o_map
        || (s->re_map && stage_off(x, s->re_map, g.o_map, NR_IRX_MAX_SYM * g.map_sz) < 0)
        || (s->scramble
            && (stage_off(x, s->scramble, g.o_scr, g.scr_sz) != g.o_scr || s->scramble_offset + s->length * bits > g.scr_sz * 32)))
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
    while (i < ncls && !same_channel(&sym[x->cls_sym[i][0]], s))
      i++;
    if (i == ncls) {
      cls_n[ncls] = 0;
      cls_range[ncls++] = (s->length + T - 1) / T;
    }
    x->cls_sym[i][cls_n[i]++] = k;
  }

  // the symbols per window: a window more often keeps the columns even, less often saves records
  layout &L = x->lay;
  nr_irx_ctx_t::shape shape = {};
  shape.ncls = ncls;
  shape.chrec = chrec;
  std::copy(cls_n, cls_n + ncls, shape.nsym);
  std::copy(cls_range, cls_range + ncls, shape.range);
  std::copy(P.load, P.load + C, shape.load);
  if (memcmp(&shape, &x->lay_of, sizeof(shape)) != 0) {
    const int most = *std::max_element(cls_n, cls_n + ncls);
    int best = 0;
    uint32_t end = 0, nunits = 0;
    for (int m = 1; m <= most; m++) {
      make_layout(L, cls_n, cls_range, ncls, m, P.load, chrec);
      if (!best || L.end < end || (L.end == end && L.nunits < nunits)) {
        best = m;
        end = L.end;
        nunits = L.nunits;
      }
    }
    make_layout(L, cls_n, cls_range, ncls, best, P.load, chrec);
    x->lay_of = shape;
  }

  uint32_t *in0 = x->in0, *out0 = x->out0;
  in0[0] = out0[0] = 0;
  for (uint32_t c = 0; c < C; c++) {
    in0[c + 1] = in0[c] + L.in[c];
    out0[c + 1] = out0[c] + L.out[c];
  }
  if (in0[C] > g.max_in || out0[C] > g.max_out)
    return -1;

  for (uint32_t c = 0; c < C; c++) {
    if (!L.out[c])
      continue;
    auto &col = P.cols[c];
    col.chunks.resize(col.chunks.size() + L.out[c]);
    const uint32_t in = x->base + g.o_rec + in0[c] * REC_WORDS, out = (x->obase + out0[c]) * OUTW;
    col.batches.push_back({in, L.in[c] * REC_WORDS, out, (uint32_t)col.chunks.size()});
  }
  for (int i = 0; i < L.nparts; i++) {
    const auto &pt = L.parts[i];
    for (int j = 0; j < pt.len; j++) {
      const nr_irx_sym_t *s = &sym[x->cls_sym[pt.cls][pt.s0 + j]];
      for (uint32_t r = 0, i0 = 0; i0 < s->length; r++, i0 += T) {
        const uint32_t lane = pt.lane + r;
        const auto &u = L.units[lane / R];
        auto &col = P.cols[u.col].chunks;
        const uint32_t n = std::min((uint32_t)T, s->length - i0);
        const size_t at = col.size() - L.out[u.col] + u.out + j * R + lane % R;
        col[at] = {s->llr_cw + (size_t)i0 * bits, n * bits, nl == 1 && qm == 6};
      }
    }
  }
  std::copy(L.load, L.load + C, P.load);
  P.kind = (P.kind * 31 + L.end) * 31 + nl * 64 + qm * 8 + nb_rx;
  return 0;
}

// Record j of a lane (the channel records first) of the batch of x, as plan_add placed it
static uint32_t *record(const nr_irx_ctx_t *x, uint32_t lane, uint32_t j)
{
  const auto &u = x->lay.units[lane / ROWS];
  return (uint32_t *)x->stage_h + g.o_rec + (size_t)(x->in0[u.col] + u.in + j * ROWS + lane % ROWS) * REC_WORDS;
}

// n bits of bits from bit b on, to the bits 0.. of dst (whole words of 512 bits)
static void copy_bits(uint32_t *dst, const uint32_t *bits, uint32_t b, uint32_t n)
{
  const uint32_t *src = bits + b / 32, sh = b % 32;
#if defined(__AVX512F__)
  const __m128i down = _mm_cvtsi32_si128(sh), up = _mm_cvtsi32_si128(32 - sh); // a shift by 32 gives 0
  for (uint32_t w = 0; w * 32 < n; w += 16) {
    const __m512i lo = _mm512_loadu_si512(src + w), hi = _mm512_loadu_si512(src + w + 1);
    _mm512_storeu_si512(dst + w, _mm512_or_si512(_mm512_srl_epi32(lo, down), _mm512_sll_epi32(hi, up)));
  }
#else
  for (uint32_t w = 0; w * 32 < n; w++)
    dst[w] = (src[w] | (uint64_t)src[w + 1] << 32) >> sh;
#endif
}

// groups of 6 bits of src to the low bits of each byte of dst, n groups (rounded up to 64)
static void spread_bits6(uint32_t *dst, const uint32_t *src, uint32_t n)
{
#if defined(__AVX512VBMI__)
  alignas(64) static const auto bytes = [] {
    std::array<uint8_t, 64> t;
    for (int i = 0; i < 64; i++)
      t[i] = i / 8 * 6 + std::min(i % 8, 5);
    return t;
  }();
  const __m512i idx = _mm512_load_si512(bytes.data()), sh = _mm512_set1_epi64(0x2a241e18120c0600), low = _mm512_set1_epi8(0x3f);
  for (uint32_t i = 0; i < n; i += 64, src += 12, dst += 16) {
    const __m512i v = _mm512_permutexvar_epi8(idx, _mm512_maskz_loadu_epi32(0xfff, src));
    _mm512_storeu_si512(dst, _mm512_and_si512(_mm512_multishift_epi64_epi8(sh, v), low));
  }
#else
  for (uint32_t i = 0, b = 0; i < n; i += 4, b += 24) {
    const uint32_t x = b % 32 <= 8 ? src[b / 32] >> b % 32 : (src[b / 32] | (uint64_t)src[b / 32 + 1] << 32) >> b % 32;
    dst[i / 4] = (x & 0x3f) | (x & 0xfc0) << 2 | (x & 0x3f000) << 4 | (x & 0xfc0000) << 6;
  }
#endif
}

// The headers of the channel records of the batch of x: the number of records the cores expect. Ahead of the run, which would
// hang on others; it only computes other LLRs from anything else that is not there yet.
static void pack_counts(const nr_irx_ctx_t *x)
{
  const uint32_t chrec = channel_records(x->p.nb_layers, x->p.nb_rx);
  for (uint32_t lane = 0; lane < x->lay.nunits * ROWS; lane++)
    for (uint32_t c = 0; c < chrec; c++) {
      alignas(64) uint32_t ctl[HDRW] = {0};
      ctl[NR_IRX_AIE_HDR_NRXREC] = x->lay.units[lane / ROWS].len;
      ctl[NR_IRX_AIE_HDR_NCHREC] = chrec - 1;
      ctl[NR_IRX_AIE_HDR_CHIDX] = c;
      stream_line(record(x, lane, c) + OFF_CTRL, ctl);
    }
}

// the rest of the records of the batch of x
static void pack(const nr_irx_ctx_t *x)
{
  const nr_irx_params_t *p = &x->p;
  const uint32_t nl = p->nb_layers, qm = p->mod_order, nb_rx = p->nb_rx, R = ROWS;
  const uint32_t bits = nl * qm, chrec = channel_records(nl, nb_rx);
  const layout &L = x->lay;
  const uint32_t *scr = (const uint32_t *)x->stage_h + g.o_scr;
  const auto fillers = [&](uint32_t lane, uint32_t j) { // RX records j.. of the lane: headers with n 0
    alignas(64) static const uint32_t none[HDRW] = {0};
    for (; j < L.units[lane / R].len; j++)
      stream_line(record(x, lane, chrec + j) + OFF_CTRL, none);
  };

  for (int i = 0; i < L.nparts; i++) {
    const auto &pt = L.parts[i];
    const int k0 = x->cls_sym[pt.cls][pt.s0];
    const nr_irx_sym_t *s0 = &x->sym[k0];
    const uint32_t length = s0->length;
    for (uint32_t r = 0, i0 = 0; i0 < length; r++, i0 += T) {
      const uint32_t n = std::min((uint32_t)T, length - i0);
      for (uint32_t a = 0; a < nl * nb_rx; a++) { // [layer][rx]
        uint32_t *row = record(x, pt.lane + r, a / NRX) + a % NRX * T;
        const uint32_t *ch = x->src[k0].ch + a * s0->ch_stride;
        if (s0->re_map)
          stream_row(row, ch, s0->re_map + i0, n, x->src[k0].end);
        else
          stream_row(row, ch + i0, NULL, n, n);
      }
      fillers(pt.lane + r, pt.len);
    }
    for (int j = 0; j < pt.len; j++) {
      const int k = x->cls_sym[pt.cls][pt.s0 + j];
      const nr_irx_sym_t *s = &x->sym[k];
      const auto &e = x->src[k];
      for (uint32_t r = 0, i0 = 0; i0 < length; r++, i0 += T) {
        const uint32_t n = std::min((uint32_t)T, length - i0), b0 = (s->scramble ? s->scramble_offset : 0) + i0 * bits;
        uint32_t *rec = record(x, pt.lane + r, chrec + j);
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
        h->flags = (nl == 2 ? NR_IRX_AIE_2L : 0) | (s->scramble ? NR_IRX_AIE_SCR : 0);
        h->qm = qm;
        h->sh = p->output_shift;
        h->nb_rx = nb_rx;
        h->cpe_r = s->cpe.r;
        h->cpe_i = s->cpe.i;
        h->scr_off = HDRW;
        uint32_t words = HDRW;
        if (s->scramble) {
          uint32_t *d = ctl + HDRW;
          if (nl == 1 && qm == 6) { // a byte per RE, as its LLRs in the output elements
            uint32_t packed[T * 6 / 32 + 16];
            copy_bits(packed, scr, b0, n * 6);
            spread_bits6(d, packed, n);
            words += (n + 3) / 4;
          } else {
            copy_bits(d, scr, b0, n * bits);
            words += (n * bits + 31) / 32;
          }
        }
        for (uint32_t w = 0; w < words; w += 16)
          stream_line(rec + OFF_CTRL + w, ctl + w);
      }
    }
  }
  for (uint32_t lane = L.nlanes; lane < L.nunits * R; lane++) // the cores without a lane in the last unit
    fillers(lane, 0);
}

// a signal line to the NPU, after everything written before
static void signal(int line, uint32_t v)
{
  uint32_t *p = g.sig_in + line * LINE;
  _mm_sfence();
  *p = v;
  _mm_clflushopt(p);
  _mm_sfence();
}

// a signal line from the NPU
static uint32_t look(uint32_t line)
{
  volatile uint32_t *p = g.sig_out + line * LINE;
  _mm_clflushopt((void *)p);
  _mm_mfence();
  return *p;
}

// sleeps until t: past the timer slack of the thread (50 us by default)
static void sleep_until(int64_t t)
{
  const int slack = prctl(PR_GET_TIMERSLACK);
  prctl(PR_SET_TIMERSLACK, 1);
  const timespec ts = {(time_t)(t / 1000000000), (long)(t % 1000000000)};
  clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
  prctl(PR_SET_TIMERSLACK, slack);
}

// f(chunk, its LLRs in the output buffer) for the chunks of part p of all columns
template <typename F>
static void for_part(const plan &P, uint32_t p, F f)
{
  for (const auto &col : P.cols) {
    if (p >= col.parts.size())
      continue;
    const int16_t *src = g.out_h + (size_t)col.parts[p].out * 2;
    for (uint32_t i = p ? col.parts[p - 1].end : 0; i < col.parts[p].end; i++, src += OUTW * 2)
      if (col.chunks[i].n)
        f(col.chunks[i], src);
  }
}

// drops the cache lines of a chunk's LLRs
static void drop(const plan::col::llrs &l, const int16_t *src)
{
  flush_lines(src, (l.slot8 ? l.n / 6 * 8 : l.n) * 2);
}

// the LLRs of part p into the codewords
static void read_part(const plan &P, uint32_t p)
{
  for_part(P, p, drop);
  _mm_mfence();
  const plan::col::llrs *l = NULL;
  const int16_t *src = NULL;
  for_part(P, p, [&](const plan::col::llrs &next, const int16_t *next_src) {
    if (l)
      read_llrs(l->dst, src, l->n, l->slot8, next_src);
    l = &next;
    src = next_src;
  });
  if (l)
    read_llrs(l->dst, src, l->n, l->slot8, src);
}

enum { RUN_OK, RUN_EARLY, RUN_FAILED };

// The LLRs of the run id, submitted at t0, as they arrive. RUN_EARLY: it read the records before they were written.
static int read_run(const plan &P, xrt::run &run, uint32_t id, int64_t t0)
{
  // Sleeps until most LLRs are there, looks for the rest. The time to sleep is that of the first runs of the kind, then it is
  // corrected a little after each run, whatever its delay, so that one run out of four is there already.
  constexpr int32_t FIRST_NS = 40000, STEP_NS = 500, LATE_NS = 100000;
  auto &tm = g.timing[P.kind * 2654435761u >> 26];
  if (tm.kind != P.kind)
    tm = {P.kind, 0, FIRST_NS, {}};
  sleep_until(t0 + tm.start);
  bool ended = false;
  int64_t waited = 0;
  for (uint32_t p = 0; p < P.nflags; p++) {
    if (look(1 + p) != id) {
      const int64_t t = now_ns();
      do {
        if (ended)
          return RUN_FAILED;
        if (now_ns() - t0 > tm.start + LATE_NS) { // the device is busy, or gone
          if (!end_run(run))
            return RUN_FAILED;
          ended = true;
        }
      } while (look(1 + p) != id);
      waited += now_ns() - t;
    }
    if (p == 0 && look(0) != id)
      return RUN_EARLY;
    read_part(P, p);
  }
  if (tm.n < FIRST_RUNS) {
    tm.ready[tm.n++] = std::min(tm.start + waited, (int64_t)1000000);
    if (tm.n == FIRST_RUNS) {
      std::sort(tm.ready, tm.ready + FIRST_RUNS);
      tm.start = std::max(tm.ready[FIRST_RUNS / 2] - 4 * STEP_NS, FIRST_NS);
    }
  } else {
    tm.start = std::max(tm.start + (waited > STEP_NS ? STEP_NS : -3 * STEP_NS), FIRST_NS);
  }
  return RUN_OK;
}

// runs P, the batches of the contexts ctx[0..n) with nsym, with the instruction buffer of x0, one of them
static int execute(plan &P, nr_irx_ctx_t *x0, nr_irx_ctx_t *const *ctx, int n)
{
  const auto each = [&](auto f) {
    for (int i = 0; i < n; i++)
      if (ctx[i]->nsym)
        f(ctx[i]);
  };
  int r = RUN_FAILED;
  pthread_mutex_lock(&g.dev_lock);
  design *d = open_device();
  if (!d || build_txn(*d, P, x0->instr.size()) != 0) {
    pthread_mutex_unlock(&g.dev_lock);
    return -1;
  }
  const uint32_t bytes = P.t.w.size() * 4;
  try {
    memcpy(x0->instr.map<uint32_t *>(), P.t.w.data(), bytes);
    x0->instr.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
    each(pack_counts);
    bool packed = !WHOLE_LINES || g.patient > 0;
    if (packed) {
      g.patient -= g.patient > 0;
      each(pack);
    } else {
      g.ahead = std::min(g.ahead + 1, 4 * MAX_PATIENCE);
    }
    for (int tries = 0; tries < 2; tries++) {
      const uint32_t id = ++g.run_id;
      signal(SIG_RUN, id);
      if (packed)
        signal(SIG_BELL, id);
      const int64_t t0 = now_ns();
      x0->run = d->k(3, x0->instr, bytes, g.stage, g.out, g.stage);
      each([&](nr_irx_ctx_t *x) { x->run = x0->run; });
      if (!packed) {
        each(pack);
        signal(SIG_BELL, id);
        packed = true;
      }
      // the lines of the LLRs, out of the caches while nothing else is to do: read_part drops them again, in a third of the time
      for (uint32_t p = 0; p < P.nflags; p++)
        for_part(P, p, drop);
      r = read_run(P, x0->run, id, t0);
      if (r != RUN_EARLY)
        break;
      g.patience = g.ahead < 4 * g.patience ? std::min(4 * g.patience, MAX_PATIENCE) : MIN_PATIENCE;
      g.patient = g.patience;
      g.ahead = 0;
      if (!end_run(x0->run))
        break;
    }
    g.last_run_ns = now_ns();
  } catch (const std::exception &e) {
    fprintf(stderr, "[inner_rx_aie] run: %s\n", e.what());
    r = RUN_FAILED;
  }
  if (r != RUN_OK) {
    end_run(x0->run);
    each([](nr_irx_ctx_t *x) { x->run = xrt::run(); });
    fprintf(stderr, "[inner_rx_aie] no LLRs from the run: the module is disabled\n");
    g.failed = true;
  }
  pthread_mutex_unlock(&g.dev_lock);
  return r == RUN_OK ? 0 : -1;
}

extern "C" {

int nr_irx_submit(nr_irx_ctx_t *x, const nr_irx_sym_t *sym, int nsym, const nr_irx_params_t *p)
{
  if (nsym < 1 || nsym > NR_IRX_MAX_SYM || !nr_irx_supported(p->nb_layers, p->nb_rx, p->mod_order, p->detector))
    return -1;
  memcpy(x->sym, sym, nsym * sizeof(*sym));
  x->p = *p;
  x->nsym = nsym;
  return 0;
}

// the submitted batches in one run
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
    if (!P) {
      x0 = x;
      P = &x->pl;
      P->clear();
    }
    if (plan_add(x, *P) != 0) {
      ret[i] = -1;
      fails++;
      x->nsym = 0;
    }
  }
  bool any = false;
  for (int i = 0; i < n; i++)
    any |= ctx[i]->nsym != 0;
  const bool failed = any && execute(*P, x0, ctx, n) != 0;
  for (int i = 0; i < n; i++) {
    if (failed && ctx[i]->nsym) {
      ret[i] = -1;
      fails++;
    }
    ctx[i]->nsym = 0;
  }
  return fails ? -1 : 0;
}

int nr_irx_run(nr_irx_ctx_t *x, const nr_irx_sym_t *sym, int nsym, const nr_irx_params_t *p)
{
  int ret;
  return nr_irx_submit(x, sym, nsym, p) == 0 ? nr_irx_flush(&x, 1, &ret) : -1;
}

} // extern "C"
