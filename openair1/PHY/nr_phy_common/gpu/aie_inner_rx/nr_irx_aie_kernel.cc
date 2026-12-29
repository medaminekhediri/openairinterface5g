/*
 * SPDX-License-Identifier: LicenseRef-CSSL-1.0
 *
 * Tile kernel of the inner-RX design (nr_irx_aie.py): a core gets the channel records of a unit, then the RX records that use
 * them. The LLRs are those of the CPU receivers (nr_compute_llr.c) bit for bit, except with 2 layers and 16QAM, where the CPU
 * clips intermediate sums and the kernel does not. Arranged for the AIE2P pipeline: loops over the vectors of a whole chunk
 * that the compiler can overlap, and the terms of the channel alone computed once per unit. The vector adds, compares, selects
 * and shuffles share one issue slot, the conversions from accumulators and the stores another: these two bound the loops.
 */

#include <stdint.h>
#include <algorithm>
#include <aie_api/aie.hpp>
#include "nr_irx_aie_rec.h"

constexpr int NRX = NR_IRX_AIE_NRX; // rows of a record
constexpr int T = NR_IRX_AIE_T; // REs per chunk
constexpr int V = 32; // REs per vector
constexpr int NV = T / V;
static_assert(NRX == 4 && T == 256);

using v16 = aie::vector<int16_t, V>;
using v16x2 = aie::vector<int16_t, 2 * V>;

#define NOINLINE __attribute__((noinline))
#define PRAGMA(x) _Pragma(#x)
#define LOOP(n) PRAGMA(clang loop min_iteration_count(n))

// rows of T int16 in the core's work buffer (nr_irx_aie.py). Complex rows are 2 T long, the real parts of V REs, then their
// imaginary parts, and so on
enum {
  W_Z = 0, // matched filter outputs per layer (complex)
  W_CH = 4, // of the channel alone. 1 layer: a magnitude per PAM level; 2 layers: rho rr, ri of layer 0, of layer 1, magnitudes
  W_TMP = 9, // scratch
  W_ROWS = 22,
};

static inline v16 load(const int16_t *p)
{
  return aie::load_v<V>(p);
}
static inline void store(int16_t *p, v16 x)
{
  aie::store_v(p, x);
}
static inline v16 bcst(int16_t x)
{
  return aie::broadcast<int16_t, V>(x);
}
static inline v16 neg(v16 x) // wraps
{
  return aie::sub(aie::zeros<int16_t, V>(), x);
}
static inline v16 mulhi(v16 a, int16_t k)
{
  return aie::mul(a, k).to_vector<int16_t>(16);
}
static inline v16 twice(v16 x)
{
  return aie::add(x, x);
}
static inline v16 shr(v16 x, int s)
{
  return aie::from_vector<acc32>(x).to_vector<int16_t>(s);
}
// a c + b d >> s, saturated; the sum wraps to 32 bits as the CPU's, which is for four times -32768 only
static inline v16 dot(v16 a, v16 b, v16 c, v16 d, int s)
{
  return aie::mac(aie::mul(a, c), b, d).to_vector<int16_t>(s);
}
// saturating, through an accumulator
static inline v16 adds(v16 a, v16 b)
{
  return aie::add(aie::from_vector<acc32>(a), b).to_vector<int16_t>(0);
}
static inline v16 subs(v16 a, v16 b)
{
  return aie::sub(aie::from_vector<acc32>(a), b).to_vector<int16_t>(0);
}

// the channel of the unit, a complex row per layer x nb_rx + antenna
alignas(64) static int16_t window[NR_IRX_AIE_MAX_CHREC * NRX][2 * T];
static int32_t window_key, rotated_key; // what the terms of the channel alone, and the rotated channel are for, 0: none

// interleaved to complex rows
extern "C" void nr_irx_aie_channel(int32_t *rec)
{
  const int16_t *__restrict p = (const int16_t *)rec;
  int16_t *__restrict w = window[rec[NR_IRX_AIE_OFF_HDR + NR_IRX_AIE_HDR_CHIDX] * NRX];
  LOOP(32)
  for (int i = 0; i < NRX * NV; i++) {
    const auto [re, im] = aie::interleave_unzip(load(p), load(p + V), 1);
    store(w, re), store(w + V, im);
    p += 2 * V, w += 2 * V;
  }
  window_key = rotated_key = 0;
}

// c = h cpe of nr complex rows
NOINLINE static void rotate(const int16_t *__restrict h, int nr, int16_t cr, int16_t ci, int16_t *__restrict c)
{
  const v16 vr = bcst(cr), vi = bcst(ci);
  LOOP(8)
  for (int i = 0; i < nr * NV; i++) {
    const v16 hr = load(h), hi = load(h + V);
    store(c, aie::mac(aie::mul(hr, vr), neg(hi), vi).to_vector<int16_t>(15));
    store(c + V, aie::mac(aie::mul(hi, vr), hr, vi).to_vector<int16_t>(15));
    h += 2 * V, c += 2 * V;
  }
}

// t = conj(c) y >> sh of na antennas, a complex row each; y interleaved. Apart from the sum over the antennas: with it, the
// compiler does not overlap the iterations
NOINLINE static void matched_filter(const int16_t *__restrict y, const int16_t *__restrict c, int na, int sh, int16_t *__restrict t)
{
  LOOP(8)
  for (int i = 0; i < na * NV; i++) {
    const auto [yr, yi] = aie::interleave_unzip(load(y), load(y + V), 1);
    const v16 cr = load(c), ci = load(c + V);
    store(t, dot(cr, ci, yr, yi, sh)), store(t + V, dot(neg(ci), cr, yr, yi, sh));
    y += 2 * V, c += 2 * V, t += 2 * V;
  }
}

// z = the sum of 2 or 4 complex rows
NOINLINE static void sum2(const int16_t *__restrict t, int16_t *__restrict z)
{
  LOOP(16)
  for (int i = 0; i < 2 * NV; i++) {
    store(z, aie::add(load(t), load(t + 2 * T)));
    t += V, z += V;
  }
}
NOINLINE static void sum4(const int16_t *__restrict t, int16_t *__restrict z)
{
  LOOP(16)
  for (int i = 0; i < 2 * NV; i++) {
    store(z, aie::add(aie::add(load(t), load(t + 2 * T)), aie::add(load(t + 4 * T), load(t + 6 * T))));
    t += V, z += V;
  }
}

// p = |h|^2 >> sh of na complex rows, rows of T
NOINLINE static void power(const int16_t *__restrict h, int na, int sh, int16_t *__restrict p)
{
  LOOP(8)
  for (int i = 0; i < na * NV; i++) {
    const v16 hr = load(h), hi = load(h + V);
    store(p, dot(hr, hi, hr, hi, sh));
    h += 2 * V, p += V;
  }
}

// m = the sum of round(p amp / 2^15) over 4 rows
NOINLINE static void magnitude(const int16_t *__restrict p, int16_t amp, int16_t *__restrict m)
{
  const auto half = aie::from_vector<acc32>(bcst(0x4000));
  const v16 va = bcst(amp);
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const auto term = [&](int a) { return aie::mac(half, load(p + a * T), va).to_vector<int16_t>(15); };
    store(m, aie::add(aie::add(term(0), term(1)), aie::add(term(2), term(3))));
    p += V, m += V;
  }
}

// rho = h0^H h1 and h1^H h0, whose real parts are the same, += one antenna, saturating: r rows rr, ri of layer 0, ri of layer 1
NOINLINE static void cross_correlation(const int16_t *__restrict h0,
                                       const int16_t *__restrict h1,
                                       int sh,
                                       const int16_t *__restrict ri,
                                       int16_t *__restrict r)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const v16 ar = load(h0), ai = load(h0 + V), br = load(h1), bi = load(h1 + V);
    const v16 q = dot(ar, ai, br, bi, sh), q0 = dot(neg(ai), ar, br, bi, sh), q1 = dot(neg(bi), br, ar, ai, sh);
    store(r, adds(q, load(ri))), store(r + T, adds(q0, load(ri + T))), store(r + 2 * T, adds(q1, load(ri + 2 * T)));
    h0 += 2 * V, h1 += 2 * V, r += V, ri += V;
  }
}

// per vector i of the rows x, x + d, x + e and x + d + e, step apart, the maxima of |x|, |-32768| = 32768, in m[i][0..3]
NOINLINE static void maxima(const int16_t *__restrict x, int d, int e, int step, uint16_t (*__restrict m)[V])
{
  using u16 = aie::vector<uint16_t, V>;
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const auto mag = [&](int r) { return aie::abs(load(x + r)).cast_to<uint16_t>(); };
    const auto fold = [](u16 a, u16 b, int step) {
      const auto [p, q] = aie::interleave_zip(a, b, step);
      return aie::max(p, q);
    };
    u16 v = fold(fold(mag(0), mag(d), 1), fold(mag(e), mag(d + e), 1), 2);
    v = aie::max(v, aie::shuffle_down(v, 16));
    v = aie::max(v, aie::shuffle_down(v, 8));
    v = aie::max(v, aie::shuffle_down(v, 4));
    aie::store_v(m[i], v);
    x += step;
  }
}

// ---- 2 layers, QPSK: exact max-log ML (nr_qpsk_llr_2layer) ----

constexpr int16_t QPSK_K = 23170; // round(2^16 / (2 sqrt(2)))

// rows rr, ri0, ri1 to rho_p, rho_m of layer 0, of layer 1
NOINLINE static void qpsk_channel(const int16_t *__restrict ri, int16_t *__restrict r)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const v16 rr = load(ri), r0 = load(ri + T), r1 = load(ri + 2 * T);
    store(r, mulhi(adds(rr, r0), QPSK_K)), store(r + T, mulhi(subs(rr, r0), QPSK_K));
    store(r + 2 * T, mulhi(adds(rr, r1), QPSK_K)), store(r + 3 * T, mulhi(subs(rr, r1), QPSK_K));
    r += V, ri += V;
  }
}

// y0 = 2 floor(z K / 2^16) and y1 = z >> 1 of both layers
NOINLINE static void qpsk_scale(const int16_t *__restrict z, int16_t *__restrict y0, int16_t *__restrict y1)
{
  LOOP(32)
  for (int i = 0; i < 4 * NV; i++) {
    const v16 x = load(z);
    store(y0, twice(mulhi(x, QPSK_K))), store(y1, shr(x, 1));
    z += V, y0 += V, y1 += V;
  }
}

// sat(|rho -+ y1r| + |rho' -+ y1i|) of the 4 hypotheses, whose inner sums cannot overflow
NOINLINE static void qpsk_distances(const int16_t *__restrict rho, const int16_t *__restrict y1, int16_t *__restrict s)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const v16 p = load(rho), m = load(rho + T), y = load(y1), w = load(y1 + V);
    const auto dist = [](v16 a, v16 b) {
      return aie::min(aie::add(aie::abs(a), aie::abs(b)).cast_to<uint16_t>(), (uint16_t)32767).cast_to<int16_t>();
    };
    store(s, dist(aie::sub(p, y), aie::sub(m, w)));
    store(s + T, dist(aie::sub(m, y), aie::add(p, w)));
    store(s + 2 * T, dist(aie::add(m, y), aie::sub(p, w)));
    store(s + 3 * T, dist(aie::add(p, y), aie::add(m, w)));
    rho += V, y1 += 2 * V, s += V;
  }
}

// the metrics sat(sat(s +- y0r) +- y0i) and the LLRs of the I and Q bits, >> 4, in rows 0 and 1 of each vector's block of 4
NOINLINE static void qpsk_llr(const int16_t *__restrict s, const int16_t *__restrict y0, int16_t *__restrict llr)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const v16 yr = load(y0), yi = load(y0 + V);
    const v16 pp = adds(adds(load(s), yr), yi), pm = subs(adds(load(s + T), yr), yi);
    const v16 mp = adds(subs(load(s + 2 * T), yr), yi), mm = subs(subs(load(s + 3 * T), yr), yi);
    store(llr, shr(subs(aie::max(pp, pm), aie::max(mp, mm)), 4));
    store(llr + V, shr(subs(aie::max(pp, mp), aie::max(pm, mm)), 4));
    s += V, y0 += 2 * V, llr += 4 * V;
  }
}

// ---- 2 layers, 16QAM: max-log ML (nr_qam16_llr_2layer) in block floating point ----
//
// AIE2P has no saturating int16 vector add, so nothing may overflow: the inputs of each vector are shifted right by the fewest
// bits s for that, and the LLRs back left, saturating. The metrics are at most 2 (R + Z) + 2 S + Y + C, and every step before
// them is below that: |rho_rs| <= R <= |rr| + |ri|, |z1| <= Z for the other layer's matched filter, S <= 0.72 mag for the
// powers |a|^2 on the other layer, |y0_s| <= Y <= |zr| + |zi| and chm <= C <= 1.43 mag on the target layer (rx_2layer).

constexpr int16_t ONE_OVER_SQRT_10 = 20724, ONE_OVER_SQRT_10_Q15 = 10362, THREE_OVER_SQRT_10 = 31086;
constexpr int16_t SQRT_10_OVER_FOUR = 25905, ONE_OVER_TWO_SQRT_10 = 10362, NINE_OVER_TWO_SQRT_10 = 23315;

// inputs of a target layer on the vector of REs it is at: matched filters of the target and of the other layer (re, im), their
// magnitudes, rho
struct ml16_in {
  const int16_t *zt, *zo, *mt, *mo, *rr, *ri;
};

// The 16 metrics are 2 (f(|rho_rs -+ z1r|) + f(|rho_rs' -+ z1i|)) +- y0_s - chm over the 8 rows rho_rs of rho, where rho_rs' is
// the one 4 rows away: the target's (I, Q) are (1, 1), (1, 3), (3, 1), (3, 3), (1, -1), (3, -1), (1, -3), (3, -3) and their
// negatives. b: +- y0_s - chm
NOINLINE static void qam16_rows(const ml16_in &in, int s, int16_t *__restrict rho, int16_t *__restrict b)
{
  const v16 rr = shr(load(in.rr), s), ri = shr(load(in.ri), s);
  const v16 rp = aie::add(rr, ri), rm = aie::sub(rr, ri);
  store(rho, mulhi(rp, ONE_OVER_SQRT_10)), store(rho + 4 * V, mulhi(rm, ONE_OVER_SQRT_10));
  store(rho + 3 * V, twice(mulhi(rp, THREE_OVER_SQRT_10))), store(rho + 7 * V, twice(mulhi(rm, THREE_OVER_SQRT_10)));
  const v16 r1 = mulhi(rr, ONE_OVER_SQRT_10), i3 = twice(mulhi(ri, THREE_OVER_SQRT_10));
  store(rho + V, aie::add(r1, i3)), store(rho + 6 * V, aie::sub(r1, i3));
  const v16 r3 = twice(mulhi(rr, THREE_OVER_SQRT_10)), i1 = mulhi(ri, ONE_OVER_SQRT_10);
  store(rho + 2 * V, aie::add(r3, i1)), store(rho + 5 * V, aie::sub(r3, i1));
  const v16 zr = shr(load(in.zt), s), zi = shr(load(in.zt + V), s), mag = shr(load(in.mt), s);
  const v16 a1 = mulhi(zr, ONE_OVER_SQRT_10), b1 = mulhi(zi, ONE_OVER_SQRT_10);
  const v16 a3 = twice(mulhi(zr, THREE_OVER_SQRT_10)), b3 = twice(mulhi(zi, THREE_OVER_SQRT_10));
  // -chm, in accumulators: Peano makes the vector adds of -2 x and -4 x a multiplication it has no instruction for
  const auto minus = [](v16 x, int sh) { return aie::neg(aie::from_vector<acc32>(x, sh)).to_vector<int16_t>(0); };
  const v16 n0 = neg(mulhi(mag, ONE_OVER_TWO_SQRT_10)), n1 = minus(mulhi(mag, SQRT_10_OVER_FOUR), 1);
  const v16 n3 = minus(mulhi(mag, NINE_OVER_TWO_SQRT_10), 2);
  const auto put = [&](int m, v16 y, v16 n) { store(b + 2 * m * V, aie::add(n, y)), store(b + (2 * m + 1) * V, aie::sub(n, y)); };
  put(0, aie::add(a1, b1), n0), put(4, aie::sub(a1, b1), n0);
  put(1, aie::add(a1, b3), n1), put(6, aie::sub(a1, b3), n1);
  put(2, aie::add(a3, b1), n1), put(5, aie::sub(a3, b1), n1);
  put(3, aie::add(a3, b3), n3), put(7, aie::sub(a3, b3), n3);
}

// psi = |rho_rs -+ z1| of each metric, I and Q, each twice in a row: psi[metric][4][V]
NOINLINE static void qam16_psi(const ml16_in &in, int s, const int16_t *__restrict rho, int16_t *__restrict psi)
{
  const v16 zr = shr(load(in.zo), s), zi = shr(load(in.zo + V), s);
  const auto put = [&](int i, v16 x) { store(psi + i * V, x), store(psi + (i + 1) * V, x); };
  LOOP(4)
  for (int m = 0; m < 4; m++) {
    const v16 r = load(rho), q = load(rho + 4 * V);
    put(0, aie::abs(aie::sub(r, zr))), put(4, aie::abs(aie::add(r, zr)));
    put(2, aie::abs(aie::sub(q, zi))), put(6, aie::abs(aie::add(q, zi)));
    put(32, aie::abs(aie::sub(q, zr))), put(36, aie::abs(aie::add(q, zr)));
    put(34, aie::abs(aie::add(r, zi))), put(38, aie::abs(aie::sub(r, zi)));
    rho += V, psi += 8 * V;
  }
}

// f(psi) = floor(psi a) - a^2 / 2, a the interfering amplitude (1 or 3) / sqrt(10) nearest to psi; the metrics m
NOINLINE static void qam16_metrics(const ml16_in &in,
                                   int s,
                                   const int16_t *__restrict psi,
                                   const int16_t *__restrict b,
                                   int16_t *__restrict m)
{
  constexpr int16_t A1 = ONE_OVER_SQRT_10_Q15, A3 = THREE_OVER_SQRT_10;
  constexpr int16_t q1 = (int16_t)((((int32_t)A1 * A1) >> 16) * 2), q3 = (int16_t)((((int32_t)A3 * A3) >> 16) * 2);
  constexpr int16_t s1 = (int16_t)((((int32_t)q1 * SQRT_10_OVER_FOUR) >> 16) * 2);
  constexpr int16_t s3 = (int16_t)((((int32_t)q3 * SQRT_10_OVER_FOUR) >> 16) * 2);
  const v16 mag = shr(load(in.mo), s);
  const auto sq = aie::from_vector<acc32>(aie::concat(neg(mulhi(mag, s1)), neg(mulhi(mag, s3))), 16);
  const v16x2 a = aie::concat(bcst(A1), bcst(A3));
  const auto f = [&](int i) __attribute__((always_inline)) {
    const v16x2 p = aie::load_v<2 * V>(psi + i * 2 * V);
    const v16x2 t = aie::mac(sq, p, a).to_vector<int16_t>(16);
    return aie::select(t.extract<V>(1), t.extract<V>(0), aie::lt(p.extract<V>(0), mag));
  };
  // two metrics per iteration, for their registers to live long enough to overlap iterations
  LOOP(8)
  for (int j = 0; j < 8; j++) {
    store(m, aie::add(twice(aie::add(f(0), f(1))), load(b)));
    store(m + V, aie::add(twice(aie::add(f(2), f(3))), load(b + V)));
    psi += 8 * V, b += 2 * V, m += 2 * V;
  }
}

// max-log per bit, scaled back by 2^s. m[2 j] is the metric of the target's symbol of row j of rho, m[2 j + 1] of its negative
NOINLINE static void qam16_llr(const int16_t *__restrict m, int s, int16_t *__restrict llr)
{
  const auto max4 = [&](int i, int j, int k, int l) {
    return aie::max(aie::max(load(m + i * V), load(m + j * V)), aie::max(load(m + k * V), load(m + l * V)));
  };
  const v16 a = max4(0, 2, 4, 6), b = max4(1, 3, 5, 7), d = max4(8, 10, 12, 14), e = max4(9, 11, 13, 15);
  const v16 c[4] = {max4(0, 1, 8, 9), max4(2, 3, 12, 13), max4(4, 5, 10, 11), max4(6, 7, 14, 15)};
  const auto bit = [&](int k, v16 a0, v16 a1, v16 b0, v16 b1) {
    const auto zero = aie::from_vector<acc32>(aie::max(a0, a1), s), one = aie::from_vector<acc32>(aie::max(b0, b1), s);
    store(llr + k * V, aie::sub(zero, one).to_vector<int16_t>(0));
  };
  bit(0, a, d, e, b), bit(1, a, e, d, b);
  bit(2, c[0], c[1], c[2], c[3]), bit(3, c[0], c[2], c[1], c[3]);
}

// ---- 1 layer: max-log of each PAM level ----

// QPSK: >> 4
NOINLINE static void qpsk_1layer(const int16_t *__restrict z, int16_t *__restrict o)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const auto [x0, x1] = aie::interleave_zip(shr(load(z), 4), shr(load(z + V), 4), 1);
    store(o, x0), store(o + V, x1);
    z += 2 * V, o += 2 * V;
  }
}

// the first level: z in rows 0 and 1 of blocks of nr
NOINLINE static void first_level(const int16_t *__restrict z, int nr, int16_t *__restrict o)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    store(o, load(z)), store(o + V, load(z + V));
    z += 2 * V, o += nr * V;
  }
}

// a level's rows from the previous one's: sat(m - |max(x, -32767)|); rows of blocks of nr
NOINLINE static void pam_level(const int16_t *__restrict x, int nr, const int16_t *__restrict m, int16_t *__restrict o)
{
  const auto level = [](v16 m, v16 x) { return subs(m, aie::abs(aie::max(x, (int16_t)-32767))); };
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const v16 mag = load(m);
    store(o, level(mag, load(x))), store(o + V, level(mag, load(x + V)));
    o += nr * V, x += nr * V, m += V;
  }
}

// ---- LLR order and descrambling ----

// per vector of REs, 8 or 4 rows of LLRs to the LLRs of each RE in a row, in place
NOINLINE static void interleave8(const int16_t *__restrict p, int16_t *__restrict o)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const auto [a0, a1] = aie::interleave_zip(load(p), load(p + V), 1);
    const auto [b0, b1] = aie::interleave_zip(load(p + 2 * V), load(p + 3 * V), 1);
    const auto [c0, c1] = aie::interleave_zip(load(p + 4 * V), load(p + 5 * V), 1);
    const auto [d0, d1] = aie::interleave_zip(load(p + 6 * V), load(p + 7 * V), 1);
    const auto [e0, e1] = aie::interleave_zip(a0, b0, 2);
    const auto [f0, f1] = aie::interleave_zip(c0, d0, 2);
    const auto [g0, g1] = aie::interleave_zip(a1, b1, 2);
    const auto [h0, h1] = aie::interleave_zip(c1, d1, 2);
    const auto [x0, x1] = aie::interleave_zip(e0, f0, 4);
    const auto [x2, x3] = aie::interleave_zip(e1, f1, 4);
    const auto [x4, x5] = aie::interleave_zip(g0, h0, 4);
    const auto [x6, x7] = aie::interleave_zip(g1, h1, 4);
    store(o, x0), store(o + V, x1), store(o + 2 * V, x2), store(o + 3 * V, x3);
    store(o + 4 * V, x4), store(o + 5 * V, x5), store(o + 6 * V, x6), store(o + 7 * V, x7);
    o += 8 * V, p += 8 * V;
  }
}
NOINLINE static void interleave4(const int16_t *__restrict p, int16_t *__restrict o)
{
  LOOP(8)
  for (int i = 0; i < NV; i++) {
    const auto [a0, a1] = aie::interleave_zip(load(p), load(p + V), 1);
    const auto [b0, b1] = aie::interleave_zip(load(p + 2 * V), load(p + 3 * V), 1);
    const auto [x0, x1] = aie::interleave_zip(a0, b0, 2);
    const auto [x2, x3] = aie::interleave_zip(a1, b1, 2);
    store(o, x0), store(o + V, x1), store(o + 2 * V, x2), store(o + 3 * V, x3);
    o += 4 * V, p += 4 * V;
  }
}

// negates the LLRs whose scrambling bit is 1, 32 per word
NOINLINE static void descramble(const int16_t *__restrict in, const uint32_t *__restrict scr, int nv, int16_t *__restrict out)
{
  LOOP(16)
  for (int i = 0; i < nv; i++) {
    const v16 x = load(in);
    store(out, aie::select(x, neg(x), aie::mask<V>::from_uint32(*scr++)));
    in += V, out += V;
  }
}

NOINLINE static void clear(int16_t *__restrict p, int nv)
{
  const v16 z = aie::zeros<int16_t, V>();
  LOOP(8)
  for (int i = 0; i < nv; i++, p += V)
    store(p, z);
}

// the outputs of the matched filters of a layer over na antennas, on the channel rotated by the CPE
static void combine(const int16_t *y, const int16_t *c, int na, int sh, int16_t *tmp, int16_t *z)
{
  matched_filter(y, c, na, sh, na == 1 ? z : tmp);
  if (na == 4)
    sum4(tmp, z);
  else if (na == 2)
    sum2(tmp, z);
}

// one PAM level on the symbol's last length % 4 REs, the scalar loop of nr_compute_llr: |-32768| = 32768, +-32767 clamp
static inline int16_t pam_tail(int16_t m, int16_t x)
{
  return std::clamp<int32_t>((int32_t)m - (x < 0 ? -(int32_t)x : x), -32767, 32767);
}

static const int16_t amps[3][3] = {{20724, 0, 0}, {20225, 10112, 0}, {20106, 10053, 5026}}; // 16QAM, 64QAM, 256QAM

static void rx_1layer(const nr_irx_aie_hdr_t *h, const int16_t *rx, int16_t *work, const int16_t *rot, bool fresh, int16_t *out)
{
  const int nb = h->qm / 2, na = h->nb_rx, sh = h->sh, rows = nb == 3 ? 8 : 2 * nb;
  int16_t *z = work + W_Z * T, *mag = work + W_CH * T, *tmp = work + W_TMP * T;
  if (fresh && nb > 1) {
    clear(tmp, NRX * NV);
    power(window[0], na, sh, tmp);
    for (int k = 0; k < nb - 1; k++)
      magnitude(tmp, amps[nb - 2][k], mag + k * T);
  }
  combine(rx, rot, na, sh, tmp, z);
  if (nb == 1) {
    qpsk_1layer(z, out);
    return;
  }
  first_level(z, rows, out);
  for (int k = 0; k < nb - 1; k++)
    pam_level(out + 2 * k * V, rows, mag + k * T, out + 2 * (k + 1) * V);
  if (rows == 4)
    interleave4(out, out);
  else
    interleave8(out, out);
  const int tail = (int)(h->length & ~3u) - h->i0;
  for (int l = std::max(tail, 0); l < h->n; l++)
    for (int c = 0; c < 2; c++) {
      int16_t x = z[l / V * 2 * V + c * V + l % V];
      for (int k = 1; k < nb; k++) {
        x = pam_tail(mag[(k - 1) * T + l], x);
        out[l * rows + 2 * k + c] = x;
      }
    }
}

static void rx_2layer(const nr_irx_aie_hdr_t *h, const int16_t *rx, int16_t *work, const int16_t *rot, bool fresh, int16_t *out)
{
  const int nb = h->qm / 2, na = h->nb_rx, sh = h->sh;
  int16_t *z = work + W_Z * T, *rho = work + W_CH * T, *mag = rho + 3 * T, *tmp = work + W_TMP * T;
  static int32_t bound[2][NV]; // 16QAM: the channel's part of the bound of the metrics
  if (fresh) {
    clear(rho, 3 * NV);
    for (int a = 0; a < na; a++)
      cross_correlation(window[a], window[na + a], sh, rho, rho);
    if (nb == 1) {
      qpsk_channel(rho, rho);
    } else {
      for (int l = 0; l < 2; l++) {
        clear(tmp, NRX * NV);
        power(window[l * na], na, sh, tmp);
        magnitude(tmp, amps[0][0], mag + l * T);
      }
      uint16_t (*m)[V] = (uint16_t (*)[V])tmp, (*g)[V] = m + NV;
      maxima(rho, T, 2 * T, V, m); // rr, ri0, ri1, mag0
      maxima(mag + T, 0, 0, V, g); // mag1
      for (int i = 0; i < NV; i++) {
        const int32_t c = 2 * m[i][0] + 3 * m[i][3] / 2 + 3 * g[i][0] / 2 + 16;
        bound[0][i] = c + 2 * m[i][1], bound[1][i] = c + 2 * m[i][2];
      }
    }
  }
  for (int l = 0; l < 2; l++)
    combine(rx, rot + l * na * 2 * T, na, sh, tmp, z + 2 * l * T);
  if (nb == 1) {
    int16_t *y0 = tmp, *y1 = tmp + 4 * T, *s = tmp + 8 * T;
    qpsk_scale(z, y0, y1);
    for (int l = 0; l < 2; l++) {
      qpsk_distances(rho + 2 * l * T, y1 + 2 * (1 - l) * T, s);
      qpsk_llr(s, y0 + 2 * l * T, out + 2 * l * V);
    }
    interleave4(out, out);
    return;
  }
  uint16_t (*m)[V] = (uint16_t (*)[V])tmp;
  maxima(z, V, 2 * T, 2 * V, m);
  int32_t shift[NV][2]; // the fewest bits the inputs are shifted right by for no metric to overflow
  for (int i = 0; i < NV; i++)
    for (int l = 0; l < 2; l++) {
      const uint16_t *t = m[i] + 2 * l, *o = m[i] + 2 * (1 - l);
      const int32_t b = bound[l][i] + 2 * std::max(o[0], o[1]) + t[0] + t[1];
      shift[i][l] = b < 32768 ? 0 : 17 - __builtin_clz(b);
    }
  int16_t *rows = tmp, *b = rows + 8 * V, *psi = b + 16 * V, *met = psi + 64 * V;
  for (int i = 0; i * V < h->n; i++)
    for (int l = 0; l < 2; l++) {
      const int o = i * V, s = shift[i][l];
      const int16_t *zi = z + 2 * o;
      const int16_t *zt = zi + 2 * l * T, *zo = zi + 2 * (1 - l) * T, *mt = mag + l * T + o, *mo = mag + (1 - l) * T + o;
      const ml16_in in = {zt, zo, mt, mo, rho + o, rho + (1 + l) * T + o};
      qam16_rows(in, s, rows, b);
      qam16_psi(in, s, rows, psi);
      qam16_metrics(in, s, psi, b, met);
      qam16_llr(met, s, out + (8 * i + 4 * l) * V);
    }
  interleave8(out, out);
}

// work [W_ROWS][T] and rot [8][2 T] keep the terms of the channel alone, and the rotated channel, from one RX record of a unit
// to the next
extern "C" void nr_irx_aie_rx(int32_t *rec, int16_t *out, int16_t *work, int16_t *rot)
{
  aie::set_rounding(aie::rounding_mode::floor);
  aie::set_saturation(aie::saturation_mode::saturate);
  const int32_t *ctl = rec + NR_IRX_AIE_OFF_HDR;
  const nr_irx_aie_hdr_t *h = (const nr_irx_aie_hdr_t *)ctl;
  if (!h->n) // a filler
    return;
  const bool two = h->flags & NR_IRX_AIE_2L;
  const int32_t key = 1 | two << 1 | h->qm << 4 | h->nb_rx << 8 | h->sh << 12;
  const bool fresh = key != window_key;
  window_key = key;
  const int32_t cpe = (uint16_t)h->cpe_r | h->cpe_i << 16;
  if (fresh || cpe != rotated_key) {
    rotate(window[0], (two ? 2 : 1) * h->nb_rx, h->cpe_r, h->cpe_i, rot);
    rotated_key = cpe;
  }
  (two ? rx_2layer : rx_1layer)(h, (const int16_t *)rec, work, rot, fresh, out);
  if (h->flags & NR_IRX_AIE_SCR) {
    const int slots = two ? 2 * h->qm : h->qm == 6 ? 8 : h->qm; // LLRs per RE in out
    descramble(out, (const uint32_t *)(ctl + h->scr_off), slots * NV, out);
  }
}
