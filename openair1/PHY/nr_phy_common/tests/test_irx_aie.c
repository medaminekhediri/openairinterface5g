/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * The AIE inner-RX module (gpu/aie_inner_rx/nr_irx_aie.cpp) through its offload interface against the production CPU
 * receivers: 1 layer (nr_channel_compensation, nr_inner_rx), QPSK to 256QAM, 1 / 2 / 4 Rx; 2 layers
 * (nr_channel_compensation, nr_qpsk_llr_2layer / nr_qam16_llr_2layer, the QPSK output shift, layer demap, descrambling),
 * QPSK / 16QAM, 2 / 4 Rx; normal, saturating and clipped channel amplitudes, per batch five symbols of 273 PRB: two without
 * RE map (one unit of the NPU), with a PTRS-like map, with the map of a DMRS symbol of type 1 (every other RE) and a 3-RE
 * one (the scalar tail of nr_compute_llr), each with its own phase error; RX through the staging and in place
 * (rxdataF-like rows of each antenna, ending at an unreadable page). The LLRs of the first run are checked as well as those
 * of the last one: the NPU is not cache coherent, and repeated runs of one input would hide data left in a cache. Then the
 * PUSCHs of a slot, layer counts mixed, a context each, in one flush, with new RX every time, and from a thread each at the
 * same time. Then random batches of 1 to 14 symbols and either layer count, of two channel estimates and three RE maps,
 * against their symbols run one by one. Passes if every LLR is the CPU's (2 layers 16QAM: the module avoids the CPU's
 * intermediate saturation, the bits the CPU gives |LLR| >= 16 with the CPU's sign for all but 0.1%); reports the best and
 * median time of 20 runs. NR_IRX_TEST_RX=1, 2 or 4 restricts the CPU comparison to that many antennas. Exit status 77
 * (skipped) without a usable NPU.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "PHY/TOOLS/tools_defs.h"
#include "nr_inner_rx_offload.h"
#include "nr_channel_compensation.h"
#include "nr_compute_llr.h"

int nr_irx_init(uint32_t, int, int);
int nr_irx_shutdown(void);
nr_irx_ctx_t *nr_irx_acquire(void);
void nr_irx_release(nr_irx_ctx_t *);
void *nr_irx_staging(nr_irx_ctx_t *, int, int);
int nr_irx_run(nr_irx_ctx_t *, const nr_irx_sym_t *, int, const nr_irx_params_t *);
int nr_irx_submit(nr_irx_ctx_t *, const nr_irx_sym_t *, int, const nr_irx_params_t *);
int nr_irx_flush(nr_irx_ctx_t *const *, int, int *);
int nr_irx_register_host(const void *, size_t);

static uint64_t rs;
static double urand(void)
{
  rs = rs * 6364136223846793005ull + 1442695040888963407ull;
  return ((double)(rs >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static double gauss(void)
{
  return sqrt(-2.0 * log(urand())) * cos(2.0 * M_PI * urand());
}

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static double cpu_now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int16_t clip16(double x)
{
  return (int16_t)lrint(fmax(-32768, fmin(32767, x)));
}

#ifndef NRE
#define NRE (273 * 12)
#endif
#define FFT 4096 // rxdataF row of a symbol: the allocation from RE 0
#define MAX_NL 2 // layers
#define NS 5 // symbols per batch
#define NRUN 20
#define NB 4 // PUSCHs (contexts) of the batch case

static void *zalloc(size_t bytes) // the CPU kernels load whole aligned vectors
{
  void *p = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
  memset(p, 0, bytes);
  return p;
}

// bytes ending at an unreadable page: a read past them faults
static void *guarded_alloc(size_t bytes)
{
  const size_t pg = sysconf(_SC_PAGESIZE), n = (bytes + pg - 1) / pg * pg;
  char *p = mmap(NULL, n + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED || mprotect(p + n, pg, PROT_NONE) != 0) {
    perror("guarded_alloc");
    exit(1);
  }
  return p + n - bytes;
}

// the production 2-layer chain of symbol s into cwr (rx [nb_rx][stride], ch [2][nb_rx][stride], map: allocation RE of
// each RE); its rows are pad = stride + 64 REs, as its kernels read whole vectors past the length
static void ref_2layer(const nr_irx_sym_t *s, const c16_t *rx, const c16_t *ch, const uint16_t *map, const uint32_t *bits,
                       int nb_rx, int qm, int shift, uint32_t stride, int16_t *cwr)
{
  const uint32_t pad = stride + 64, n = s->length;
  c16_t *chx = zalloc(sizeof(c16_t) * 2 * 4 * pad), *rxc = zalloc(sizeof(c16_t) * 4 * pad);
  c16_t *comp[2] = {zalloc(sizeof(c16_t) * (pad + 64)), zalloc(sizeof(c16_t) * (pad + 64))};
  c16_t *ma = zalloc(sizeof(c16_t) * (2 * pad + 64)), *mb = zalloc(sizeof(c16_t) * (2 * pad + 64)),
        *mc = zalloc(sizeof(c16_t) * (2 * pad + 64)), *rho = zalloc(sizeof(c16_t) * (4 * pad + 64));
  int16_t *lay[2] = {zalloc(pad * 4 * 2), zalloc(pad * 4 * 2)};
  for (int r = 0; r < 2 * nb_rx; r++)
    for (uint32_t i = 0; i < n; i++)
      chx[(size_t)r * pad + i] = ch[(size_t)r * stride + map[i]];
  for (int a = 0; a < nb_rx; a++)
    for (uint32_t i = 0; i < n; i++)
      rxc[(size_t)a * pad + i] = rx[(size_t)a * stride + i];
  c16_t *rxComp[2] = {comp[0], comp[1]};
  nr_channel_compensation(pad, pad, nb_rx, 2, (void *)rxc, (void *)chx, (void *)ma, (void *)mb, (void *)mc, rxComp, (void *)rho,
                          s->cpe, qm, 0, shift);
  for (int t = 0; t < 2; t++) { // rho [4][pad]: rho01 at 1, rho10 at 2
    if (qm == 2)
      nr_qpsk_llr_2layer(comp[t], comp[1 - t], lay[t], rho + (1 + t) * pad, n);
    else
      nr_qam16_llr_2layer(comp[t], comp[1 - t], ma + t * pad, ma + (1 - t) * pad, lay[t], rho + (1 + t) * pad, n);
  }
  const int osh = qm == 2 ? 4 : 0;
  for (uint32_t i = 0; i < n; i++)
    for (int t = 0; t < 2; t++)
      for (int p = 0; p < qm; p++) {
        const uint32_t o = (i * 2 + t) * qm + p, b = s->scramble_offset + o;
        cwr[o] = (int16_t)((int16_t)(lay[t][i * qm + p] >> osh) * ((bits[b >> 5] >> (b & 31)) & 1 ? -1 : 1));
      }
  void *f[] = {chx, rxc, comp[0], comp[1], ma, mb, mc, rho, lay[0], lay[1]};
  for (size_t k = 0; k < sizeof(f) / sizeof(f[0]); k++)
    free(f[k]);
}

// the production single-layer receiver, arguments as ref_2layer
static void ref_1layer(const nr_irx_sym_t *s,
                       const c16_t *rx,
                       const c16_t *ch,
                       const uint16_t *map,
                       const uint32_t *bits,
                       int nb_rx,
                       int qm,
                       int shift,
                       uint32_t stride,
                       int16_t *cwr)
{
  const uint32_t n = s->length;
  c16_t *chx = zalloc(sizeof(c16_t) * 4 * stride), *rxc = zalloc(sizeof(c16_t) * 4 * stride);
  c16_t *comp = zalloc(sizeof(c16_t) * stride), *ma = zalloc(sizeof(c16_t) * stride), *mb = zalloc(sizeof(c16_t) * stride),
        *mc = zalloc(sizeof(c16_t) * stride);
  int16_t *scr16 = zalloc((size_t)stride * 8 * 2), *scratch = zalloc((stride + 32) * 8 * 2);
  for (int a = 0; a < nb_rx; a++)
    for (uint32_t i = 0; i < n; i++) {
      chx[(size_t)a * stride + i] = ch[(size_t)a * stride + map[i]];
      rxc[(size_t)a * stride + i] = rx[(size_t)a * stride + i];
    }
  for (uint32_t i = 0; i < n * qm; i++) {
    const uint32_t b = s->scramble_offset + i;
    scr16[i] = (bits[b >> 5] >> (b & 31)) & 1 ? -1 : 1;
  }
  c16_t *rxComp[1] = {comp}, *mas[1] = {ma}, *mbs[1] = {mb}, *mcs[1] = {mc};
  int16_t *ls[1] = {scratch};
  nr_channel_compensation(stride, stride, nb_rx, 1, (void *)rxc, (void *)chx, (void *)ma, (void *)mb, (void *)mc, rxComp, NULL,
                          s->cpe, qm, 0, shift);
  nr_inner_rx(n, stride, nb_rx, 1, qm, (void *)rxc, (void *)chx, s->cpe, rxComp, mas, mbs, mcs, NULL, NULL, NULL, NULL, shift,
              false, 0, 0.0f, ls, scr16, cwr);
  void *f[] = {chx, rxc, comp, ma, mb, mc, scr16, scratch};
  for (size_t k = 0; k < sizeof(f) / sizeof(f[0]); k++)
    free(f[k]);
}

static int cmpd(const void *a, const void *b)
{
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// runs of a context next to those of other threads
struct ctx_thread {
  nr_irx_ctx_t *x;
  const nr_irx_sym_t *sym; // NS symbols into cw
  const nr_irx_params_t *p;
  const int16_t *ref; // the LLRs, and what is around them, of the context alone
  int16_t *cw;
  size_t n;
  int bad;
};
static void *run_ctx(void *arg)
{
  struct ctx_thread *a = arg;
  for (int it = 0; it < NRUN; it++) {
    memset(a->cw, 0x5a, a->n * sizeof(*a->cw));
    a->bad += nr_irx_run(a->x, a->sym, NS, a->p) != 0 || memcmp(a->cw, a->ref, a->n * sizeof(*a->cw)) != 0;
  }
  return NULL;
}

int main(void)
{
  const char *rx_env = getenv("NR_IRX_TEST_RX");
  const int only_rx = rx_env ? atoi(rx_env) : 0;
  if (rx_env && only_rx != 1 && only_rx != 2 && only_rx != 4) {
    fprintf(stderr, "NR_IRX_TEST_RX must be 1, 2 or 4\n");
    return 1;
  }
  // two symbols without map (sharing their channel windows on the NPU), a PTRS-like map, a DMRS of type 1, 3 REs
  const uint32_t stride = (NRE + 15) & ~15u, lens[NS] = {NRE, NRE, NRE, NRE / 2, 3};
  const c16_t cpes[NS] = {{32767, 0}, {32610, 3200}, {31000, -10600}, {32767, 0}, {31000, -10600}};
  const size_t llr_max = (size_t)NRE * 8;
  const int init = nr_irx_init(NRE, 4, NB);
  if (init != 0) {
    fprintf(stderr, "no usable NPU for the module: skipped\n");
    return 77;
  }
  uint32_t *bits = malloc(NS * llr_max / 8 + 64);
  rs = 0x5c4;
  for (size_t i = 0; i < NS * llr_max / 32 + 16; i++)
    bits[i] = (uint32_t)(urand() * 4294967296.0);
  int16_t *ref = zalloc(NS * llr_max * 2), *cw = malloc(NS * llr_max * 2), *cw1 = malloc(NS * llr_max * 2);
  // rxdataF of 4 antennas, up to the last RE of the last symbol
  const size_t rxd_len = (NS - 1) * FFT + lens[NS - 1];
  c16_t *rxd[4];
  for (int a = 0; a < 4; a++)
    rxd[a] = guarded_alloc(rxd_len * sizeof(c16_t));
  const int nmode = nr_irx_register_host(rxd[0], rxd_len * sizeof(c16_t)) == 0 ? 2 : 1;
  c16_t *rxtmp = zalloc(sizeof(c16_t) * NS * 4 * stride);
  int fails = 0;
  for (int mode = 0; mode < nmode; mode++)
  for (int nl = 1; nl <= MAX_NL; nl++)
   for (int qm = 2; qm <= (nl == 1 ? 8 : 4); qm += 2)
    for (int nb_rx = nl; nb_rx <= 4; nb_rx *= 2)
      for (int ia = 0; ia < 3 && (!only_rx || nb_rx == only_rx); ia++) {
        const double amp = (double[]){1500, 12000, 60000}[ia];
        // 2 layers: the matched-filter shift of the channel power (as log2_maxh), the outputs at ~2^12
        const double top = fmin(amp, 32767);
        const int shift = nl == 1 ? (nb_rx == 1 ? 7 : 8) : (int)lrint(log2(top * top * nl * nb_rx)) - 12, M = 1 << (qm / 2);
        rs = 0x1A7u + qm * 31 + nb_rx * 7 + (int)amp + nl * 1013;
        nr_irx_ctx_t *x = nr_irx_acquire();
        if (!x)
          return 1;
        c16_t *ch = nr_irx_staging(x, 0, NR_IRX_STAGING_CH); // one estimate [nl][nb_rx][stride]
        for (int a = 0; a < nl * nb_rx; a++)
          for (int i = 0; i < NRE; i++)
            ch[(size_t)a * stride + i] = (c16_t){clip16(gauss() * amp), clip16(gauss() * amp)};
        nr_irx_sym_t sym[NS];
        const c16_t *rx_ref[NS];
        uint16_t *maps[NS];
        uint32_t bit = 0;
        for (int k = 0; k < NS; k++) {
          uint16_t *map = maps[k] = nr_irx_staging(x, k, NR_IRX_STAGING_REMAP);
          uint32_t len = 0;
          for (uint32_t i = 0; i < NRE && len < lens[k]; i++)
            if (k == 2 ? i % 25 != 3 : k == 3 ? (i & 1) == 1 : 1)
              map[len++] = i;
          // in place: the reference RX apart, the staging rows junk the module must overwrite
          c16_t *rx = mode ? rxtmp + (size_t)k * 4 * stride : nr_irx_staging(x, k, NR_IRX_STAGING_RX);
          if (mode)
            memset(nr_irx_staging(x, k, NR_IRX_STAGING_RX), 0x5a, sizeof(c16_t) * 4 * stride);
          rx_ref[k] = rx;
          for (uint32_t i = 0; i < len; i++) {
            double xr[MAX_NL], xi[MAX_NL];
            for (int l = 0; l < nl; l++) {
              xr[l] = (2 * (int)(urand() * M) - M + 1) * (nl == 1 ? 0.7 : 0.5);
              xi[l] = (2 * (int)(urand() * M) - M + 1) * (nl == 1 ? 0.7 : 0.5);
            }
            for (int a = 0; a < nb_rx; a++) {
              double yr = gauss() * amp * 0.05, yi = gauss() * amp * 0.05;
              for (int l = 0; l < nl; l++) {
                const c16_t h = ch[(size_t)(l * nb_rx + a) * stride + map[i]];
                yr += (h.r * xr[l] - h.i * xi[l]) / M;
                yi += (h.r * xi[l] + h.i * xr[l]) / M;
              }
              rx[(size_t)a * stride + i] = (c16_t){clip16(yr), clip16(yi)};
              if (mode)
                rxd[a][k * FFT + map[i]] = rx[(size_t)a * stride + i];
            }
          }
          sym[k] = (nr_irx_sym_t){.rxF = rx,
                                  .chF = ch,
                                  .re_map = k < 2 ? NULL : map,
                                  .scramble = nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE),
                                  .scramble_offset = bit,
                                  .llr_cw = cw + k * llr_max,
                                  .length = len,
                                  .stride = stride,
                                  .ch_stride = stride,
                                  .cpe = cpes[k]};
          if (mode) {
            sym[k].rxF = NULL;
            for (int a = 0; a < nb_rx; a++)
              sym[k].rx_ant[a] = rxd[a] + k * FFT;
          }
          bit += len * nl * qm;
        }
        memcpy(nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE), bits, (bit + 31) / 32 * 4);
        for (int k = 0; k < NS; k++)
          (nl == 1 ? ref_1layer : ref_2layer)(&sym[k], rx_ref[k], ch, maps[k], bits, nb_rx, qm, shift, stride, ref + k * llr_max);
        const bool approx = nl == 2 && qm == 4;
        const nr_irx_params_t p =
            {.nb_layers = nl, .nb_rx = nb_rx, .mod_order = qm, .detector = NR_IRX_DET_LBEST, .output_shift = shift};
        // best and median of NRUN runs: the NPU's clock follows its load
        double tg[NRUN], cg[NRUN];
        memset(cw, 0x5a, NS * llr_max * 2);
        int r = nr_irx_run(x, sym, NS, &p);
        memcpy(cw1, cw, NS * llr_max * 2);
        for (int it = 0; it < NRUN && r == 0; it++) {
          const double t0 = now(), c0 = cpu_now();
          r = nr_irx_run(x, sym, NS, &p);
          tg[it] = now() - t0;
          cg[it] = cpu_now() - c0;
        }
        qsort(tg, NRUN, sizeof(double), cmpd);
        qsort(cg, NRUN, sizeof(double), cmpd);
        nr_irx_release(x);
        // the LLRs of the first run, the memory around them included, as those of the last one
        const bool first = memcmp(cw1, cw, NS * llr_max * 2) != 0;
        long diff = 0, flip = 0;
        size_t nllr = 0;
        for (int k = 0; k < NS && r == 0; k++) {
          const int16_t *g = sym[k].llr_cw, *rf = ref + k * llr_max;
          for (uint32_t i = 0; i < sym[k].length * nl * qm; i++) {
            if (g[i] != rf[i] && diff < 4 && !approx)
              printf("  symbol %d LLR %u (RE %u): %d, CPU %d\n", k, i, i / (nl * qm), g[i], rf[i]);
            diff += g[i] != rf[i];
            flip += (g[i] < 0) != (rf[i] < 0) && abs(rf[i]) >= 16; // the bits the CPU is sure of
          }
          nllr += sym[k].length * nl * qm;
        }
        printf("%s %dL Qm %d %d rx amp %5.0f shift %2d: %s%ld/%zu LLRs differ, %ld signs | run %.0f us, median %.0f us "
               "(CPU %.0f / %.0f us)%s\n",
               mode ? "in place" : "staging ",
               nl,
               qm,
               nb_rx,
               amp,
               shift,
               r ? "RUN FAILED " : "",
               diff,
               nllr,
               flip,
               tg[0] * 1e6,
               tg[NRUN / 2] * 1e6,
               cg[0] * 1e6,
               cg[NRUN / 2] * 1e6,
               first ? " FIRST RUN DIFFERS" : "");
        fails += r != 0 || first || (approx ? flip * 1000 > (long)nllr : diff != 0);
      }

  // the PUSCHs of a slot (modulation, Rx and sizes mixed) in one flush: the LLRs of each context's own run, which the
  // cases above check against the CPU
  {
    const struct {
      int nl, qm, nb_rx, nre;
    } cf[NB] = {{1, 8, 4, NRE}, {2, 4, 4, NRE / 3}, {1, 6, 2, 5 * 12}, {2, 2, 2, NRE < 25 * 12 ? NRE : 25 * 12}};
    nr_irx_ctx_t *xs[NB];
    nr_irx_sym_t sym[NB][NS];
    nr_irx_params_t pb[NB];
    int16_t *cwb = malloc(NB * NS * llr_max * 2), *one = malloc(NB * NS * llr_max * 2);
    double t1[NRUN], tb[NRUN], cb[NRUN];
    int r = 0, ret[NB];
    long diff = 0;
    for (int b = 0; b < NB; b++) {
      xs[b] = nr_irx_acquire();
      if (!xs[b])
        return 1;
    }
    for (int it = 0; it < NRUN && r == 0; it++) {
      for (int b = 0; b < NB; b++) {
        nr_irx_ctx_t *x = xs[b];
        c16_t *ch = nr_irx_staging(x, 0, NR_IRX_STAGING_CH);
        for (int a = 0; a < cf[b].nl * cf[b].nb_rx; a++)
          for (int i = 0; i < cf[b].nre; i++)
            ch[(size_t)a * stride + i] = (c16_t){clip16(gauss() * 3000), clip16(gauss() * 3000)};
        uint32_t bit = 0;
        for (int k = 0; k < NS; k++) {
          const uint32_t want = (const uint32_t[]){cf[b].nre, cf[b].nre, cf[b].nre, cf[b].nre / 2, 3}[k];
          uint16_t *map = nr_irx_staging(x, k, NR_IRX_STAGING_REMAP);
          uint32_t len = 0;
          for (uint32_t i = 0; i < (uint32_t)cf[b].nre && len < want; i++)
            if (k == 2 ? i % 25 != 3 : k == 3 ? (i & 1) == 1 : 1)
              map[len++] = i;
          c16_t *rx = nr_irx_staging(x, k, NR_IRX_STAGING_RX);
          for (int a = 0; a < cf[b].nb_rx; a++)
            for (uint32_t i = 0; i < len; i++)
              rx[(size_t)a * stride + i] = (c16_t){clip16(gauss() * 3000), clip16(gauss() * 3000)};
          sym[b][k] = (nr_irx_sym_t){.rxF = rx,
                                     .chF = ch,
                                     .re_map = k < 2 ? NULL : map,
                                     .scramble = nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE),
                                     .scramble_offset = bit,
                                     .llr_cw = cwb + (b * NS + k) * llr_max,
                                     .length = len,
                                     .stride = stride,
                                     .ch_stride = stride,
                                     .cpe = cpes[k]};
          bit += len * cf[b].nl * cf[b].qm;
        }
        memcpy(nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE), bits, (bit + 31) / 32 * 4);
        pb[b] = (nr_irx_params_t){.nb_layers = cf[b].nl,
                                  .nb_rx = cf[b].nb_rx,
                                  .mod_order = cf[b].qm,
                                  .detector = NR_IRX_DET_LBEST,
                                  .output_shift = cf[b].nl == 1 ? 8 : 12};
      }
      // the flush first: nothing of these inputs has gone through the module yet
      memset(cwb, 0x5a, NB * NS * llr_max * 2);
      const double t0 = now(), c0 = cpu_now();
      for (int b = 0; b < NB && r == 0; b++)
        r = nr_irx_submit(xs[b], sym[b], NS, &pb[b]);
      r = r ? r : nr_irx_flush(xs, NB, ret);
      tb[it] = now() - t0;
      cb[it] = cpu_now() - c0;
      memcpy(one, cwb, NB * NS * llr_max * 2);
      memset(cwb, 0x5a, NB * NS * llr_max * 2);
      const double t2 = now();
      for (int b = 0; b < NB && r == 0; b++)
        r = nr_irx_run(xs[b], sym[b], NS, &pb[b]);
      t1[it] = now() - t2;
      for (size_t i = 0; i < NB * NS * llr_max; i++) // the codeword around the LLRs too
        diff += one[i] != cwb[i];
    }
    struct ctx_thread th[NB];
    pthread_t id[NB];
    int bad = 0;
    for (int b = 0; b < NB && r == 0; b++) {
      for (int k = 0; k < NS; k++)
        sym[b][k].llr_cw = one + (b * NS + k) * llr_max;
      const size_t n = NS * llr_max;
      th[b] = (struct ctx_thread){.x = xs[b], .sym = sym[b], .p = &pb[b], .ref = cwb + b * n, .cw = one + b * n, .n = n};
      if (pthread_create(&id[b], NULL, run_ctx, &th[b]) != 0)
        return 1;
    }
    for (int b = 0; b < NB && r == 0; b++) {
      pthread_join(id[b], NULL);
      bad += th[b].bad;
    }
    for (int b = 0; b < NB; b++)
      nr_irx_release(xs[b]);
    qsort(t1, NRUN, sizeof(double), cmpd);
    qsort(tb, NRUN, sizeof(double), cmpd);
    qsort(cb, NRUN, sizeof(double), cmpd);
    printf("%d PUSCHs, new RX per run: %s%ld LLRs differ | one by one median %.0f us, one flush median %.0f us (CPU %.0f us)\n",
           NB,
           r ? "RUN FAILED " : "",
           diff,
           t1[NRUN / 2] * 1e6,
           tb[NRUN / 2] * 1e6,
           cb[NRUN / 2] * 1e6);
    printf("a thread per context: %d of %d runs with other LLRs\n", bad, NB * NRUN);
    fails += r != 0 || diff != 0 || bad != 0;
    free(one);
    free(cwb);
  }

  // random batches: every symbol as when it runs alone, a batch without any window to share
  {
    nr_irx_ctx_t *x = nr_irx_acquire();
    if (!x)
      return 1;
    const size_t cwl = NR_IRX_MAX_SYM * llr_max;
    int16_t *all = malloc(cwl * 2), *one = malloc(cwl * 2);
    long diff = 0;
    int r = 0, nbatch = 60;
    for (int b = 0; b < nbatch && r == 0; b++) {
      const int nsym = 1 + (int)(urand() * NR_IRX_MAX_SYM), nl = 1 + (int)(urand() * 2),
                qm = 2 + 2 * (int)(urand() * (nl == 1 ? 4 : 2)), nb_rx = nl << (int)(urand() * (nl == 1 ? 3 : 2));
      const uint32_t nre = 12 * (1 + (uint32_t)(urand() * (NRE / 12)));
      for (int c = 0; c < 2; c++) {
        c16_t *ch = nr_irx_staging(x, c, NR_IRX_STAGING_CH);
        for (size_t i = 0; i < (size_t)nl * nb_rx * stride; i++)
          ch[i] = (c16_t){clip16(gauss() * 3000), clip16(gauss() * 3000)};
      }
      memcpy(nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE), bits, NS * llr_max / 8);
      nr_irx_sym_t sym[NR_IRX_MAX_SYM];
      for (int k = 0; k < nsym; k++) {
        const int kind = (int)(urand() * 5); // 0: PTRS-like, 1: DMRS-like, else no map
        uint16_t *map = nr_irx_staging(x, k, NR_IRX_STAGING_REMAP);
        uint32_t len = 0;
        for (uint32_t i = 0; i < nre; i++)
          if (kind == 0 ? i % 25 != 3 : kind == 1 ? (i & 1) == 1 : 1)
            map[len++] = i;
        c16_t *rx = nr_irx_staging(x, k, NR_IRX_STAGING_RX);
        for (size_t i = 0; i < (size_t)nb_rx * stride; i++)
          rx[i] = (c16_t){clip16(gauss() * 3000), clip16(gauss() * 3000)};
        sym[k] = (nr_irx_sym_t){.rxF = rx,
                                .chF = nr_irx_staging(x, urand() < 0.5, NR_IRX_STAGING_CH),
                                .re_map = kind < 2 ? map : NULL,
                                .scramble = nr_irx_staging(x, 0, NR_IRX_STAGING_SCRAMBLE),
                                .scramble_offset = (uint32_t)(urand() * 1000),
                                .llr_cw = all + k * llr_max,
                                .length = len,
                                .stride = stride,
                                .ch_stride = stride,
                                .cpe = cpes[k % NS]};
      }
      const nr_irx_params_t p =
          {.nb_layers = nl, .nb_rx = nb_rx, .mod_order = qm, .detector = NR_IRX_DET_LBEST, .output_shift = nl == 1 ? 8 : 12};
      memset(all, 0x5a, cwl * 2);
      memset(one, 0x5a, cwl * 2);
      r = nr_irx_run(x, sym, nsym, &p);
      for (int k = 0; k < nsym && r == 0; k++) {
        sym[k].llr_cw = one + k * llr_max;
        r = nr_irx_run(x, &sym[k], 1, &p);
      }
      for (size_t i = 0; i < cwl; i++)
        diff += all[i] != one[i];
    }
    nr_irx_release(x);
    printf("%d random batches: %s%ld LLRs differ from the symbols one by one\n", nbatch, r ? "RUN FAILED " : "", diff);
    fails += r != 0 || diff != 0;
    free(all);
    free(one);
  }

  nr_irx_shutdown();
  puts(fails ? "FAILED 1- and 2-layer AIE test" : "PASSED 1- and 2-layer AIE test");
  return fails ? 1 : 0;
}
