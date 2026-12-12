// Fused quantized mat-vec (QMatMul for small batch, the decode path). The
// weight stays quantized in memory.
//
// Two paths:
//  - `candle_sycl_mmvq_q8` (preferred): the activation is quantized to int8
//    once per call (per-256 for K-quants, as the CPU `BlockQ8K::from_float`;
//    per-32 for Q4_0/Q8_0) and each weight block is dotted against it in
//    integer arithmetic, matching the CPU `vec_dot` numerics.
//  - `candle_sycl_mmvq`: dequantize each block to f32 and float-dot; the
//    fallback for types without an integer kernel.
//
// Both launch one work-item per (output row, chunk of `ch` weight blocks),
// which writes a partial sum to `tmp`, then one per output row to sum its
// chunks. `ch` is picked by the caller to bound `tmp`; 1 is fastest.
// `candle_sycl_mmvq_q8_one` serves a single activation row (decode) of 32-wide
// blocks with work-groups that split each row over threads, and Q8_0 up to 8
// rows (a speculative verify) with the same per-row arithmetic.
//
// Q8_0 weights are in the device layout (`Blocks` in quant_blocks.hpp).
#include "quant_blocks.hpp"

#include <algorithm>
#include <type_traits>

namespace {
constexpr int MAX_M = 8; // batch bound of the float path

// `item(mi, row, b)` -> the dot of weight block `row*nblk + b` against
// activation row `mi`. Writes `out[mi*n + row]`.
template <typename Item>
void launch_chunked(sycl::queue &q, size_t n, size_t m, size_t nblk, size_t ch, float *tmp,
                    void *out, bool out_f16, Item item) {
  size_t nch = (nblk + ch - 1) / ch;
  // A 3D range rather than folding (mi, row) into one index: Xe has no hardware
  // integer divide, so recovering them with `/ n` and `% n` costs more than the
  // dot product it indexes for. `ch == 1` gets its own body so the dot is not
  // buried in a loop whose trip count the compiler cannot see.
  if (ch == 1) {
    q.parallel_for(sycl::range<3>(m, n, nch), [=](sycl::id<3> id) {
      size_t mi = id[0], row = id[1], c = id[2];
      tmp[(mi * n + row) * nch + c] = item(mi, row, c);
    });
  } else {
    q.parallel_for(sycl::range<3>(m, n, nch), [=](sycl::id<3> id) {
      size_t mi = id[0], row = id[1], c = id[2];
      size_t b1 = sycl::min((c + 1) * ch, nblk);
      float acc = 0.f;
      for (size_t b = c * ch; b < b1; ++b) acc += item(mi, row, b);
      tmp[(mi * n + row) * nch + c] = acc;
    });
  }
  q.parallel_for(sycl::range<2>(m, n), [=](sycl::id<2> id) {
    size_t mr = id[0] * n + id[1];
    float acc = 0.f;
    for (size_t c = 0; c < nch; ++c) acc += tmp[mr * nch + c];
    if (out_f16)
      static_cast<f16 *>(out)[mr] = (f16)acc;
    else
      static_cast<float *>(out)[mr] = acc;
  });
}

template <typename Blk, int BLK, typename Deq>
int run_mmvq(CandleSyclQueue *q, const void *w, const float *act, float *out, size_t n,
             size_t k, size_t m, float *tmp, size_t ch, Deq deq) {
  size_t nblk = k / BLK;
  const Blocks<Blk> wb(w, n * nblk);
  try {
    launch_chunked(q->q, n, m, nblk, ch, tmp, out, false, [=](size_t mi, size_t row, size_t b) {
      float blk[BLK];
      deq(wb[row * nblk + b], blk);
      const float *a = act + mi * k + b * BLK;
      float s = 0.f;
      for (int j = 0; j < BLK; ++j) s += blk[j] * a[j];
      return s;
    });
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_LAUNCH;
  }
}

// ---- integer path ----------------------------------------------------------

// Quantize activation block `i` (`BLK` values of `act`, f32 or f16 when
// `act_f16`) into `y`, its dequant scale `*d` and, for `BLK == QK_K`, the
// per-32 int sums `s[0..8]` the K-quant `min` terms need. Shared by
// `quantize_act` and the single-row mat-vec so both round identically.
template <int BLK>
inline void quantize_block(const void *act, bool act_f16, size_t i, int8_t *y, float *d,
                           int32_t *s) {
  float xw[BLK];
  const float *x;
  if (act_f16) {
    const f16 *h = static_cast<const f16 *>(act) + i * BLK;
    for (int j = 0; j < BLK; ++j) xw[j] = (float)h[j];
    x = xw;
  } else {
    x = static_cast<const float *>(act) + i * BLK;
  }
  if constexpr (BLK == QK_K) {
    // BlockQ8K::from_float: scale by the signed max-magnitude value.
    float amax = 0.f, max = 0.f;
    for (int j = 0; j < QK_K; ++j) {
      float ax = sycl::fabs(x[j]);
      if (amax < ax) {
        amax = ax;
        max = x[j];
      }
    }
    if (amax == 0.f) {
      *d = 0.f;
      for (int j = 0; j < QK_K; ++j) y[j] = 0;
    } else {
      float iscale = -127.f / max;
      for (int j = 0; j < QK_K; ++j) {
        float v = sycl::round(iscale * x[j]);
        y[j] = (int8_t)sycl::clamp(v, -128.f, 127.f);
      }
      *d = 1.f / iscale;
    }
    for (int g = 0; g < 8; ++g) {
      int32_t sum = 0;
      for (int j = 0; j < 32; ++j) sum += y[g * 32 + j];
      s[g] = sum;
    }
  } else {
    // BlockQ8_0::from_float, but with an f32 scale.
    float amax = 0.f;
    for (int j = 0; j < QK; ++j) amax = sycl::fmax(amax, sycl::fabs(x[j]));
    float dq = amax / 127.f;
    float id_ = dq != 0.f ? 1.f / dq : 0.f;
    for (int j = 0; j < QK; ++j) y[j] = (int8_t)sycl::round(x[j] * id_);
    *d = dq;
  }
}

// Quantize `m` rows of `k` f32s into `blk`-wide int8 blocks: `q8[m*k]`,
// `d8[m*nblk]` (dequant scale), and for `blk == 256` the per-32 int sums
// `s32[m*nblk*8]` the K-quant `min` terms need. `act` is f32, or f16 when
// `act_f16`, in which case it is widened per block.
int quantize_act(sycl::queue &q, int blk, const void *act, bool act_f16, size_t k, size_t m,
                 int8_t *q8, float *d8, int32_t *s32) {
  size_t nblk = k / blk;
  if (blk == QK_K) {
    q.parallel_for(sycl::range<1>(m * nblk), [=](sycl::id<1> id) {
      size_t i = id[0];
      quantize_block<QK_K>(act, act_f16, i, q8 + i * QK_K, d8 + i, s32 + i * 8);
    });
  } else {
    q.parallel_for(sycl::range<1>(m * nblk), [=](sycl::id<1> id) {
      size_t i = id[0];
      quantize_block<QK>(act, act_f16, i, q8 + i * QK, d8 + i, nullptr);
    });
  }
  return CANDLE_SYCL_OK;
}

// One weight block against one quantized activation block. `y` is `BLK` int8s,
// `d` its scale, `s` (K-quants only) its 8 per-32 sums.
//
// The quant bytes are read as wide words and unpacked in registers rather than
// read through the `uint8_t[]` members, which compiles to one scattered byte
// load per element. Alignment bounds the width per type: a block array starts
// at a USM device allocation (>= 16 B aligned), so member `p` of block `i` sits
// at `sizeof(Blk)*i + offsetof(p)`:
//   Q4_K  144 B block, qs @16, scales @4  -> qs is always 16 B aligned: vec4.
//   Q5_K  176 B block, qh @16, qs @48     -> both 16 B aligned: vec4.
//   Q6_K  210 B block                     -> only ever 2 B aligned: uint16.
//   Q4_0   18 B block, qs @2              -> 2 B aligned: uint16.
//   Q8_0   34 B block, qs @2              -> 2 B aligned: uint16.
// Do not widen a load past what this table allows: a misaligned vector load is
// undefined behaviour in SPIR-V, not merely slow.

inline float dot_blk(const BQ4_0 &x, const int8_t *y, float d, const int32_t *) {
  const uint16_t *q = reinterpret_cast<const uint16_t *>(x.qs); // 8 x u16 = 16 B
  int32_t sum = 0;
  for (int w = 0; w < 8; ++w) {
    uint32_t v = q[w];
    for (int b = 0; b < 2; ++b) {
      uint32_t byte = (v >> (8 * b)) & 0xFF;
      int j = 2 * w + b;
      sum += ((int)(byte & 0xF) - 8) * (int)y[j];
      sum += ((int)(byte >> 4) - 8) * (int)y[j + 16];
    }
  }
  return (float)x.d * d * (float)sum;
}

// Four int8 products of two packed words, summed.
inline int32_t dot4(uint32_t a, uint32_t b) {
  int32_t s = 0;
  for (int i = 0; i < 4; ++i) s += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
  return s;
}

inline float dot_blk(const BQ8_0 &x, const int8_t *y, float d, const int32_t *) {
  const uint16_t *q = reinterpret_cast<const uint16_t *>(x.qs); // 16 x u16 = 32 B
  int32_t sum = 0;
  for (int w = 0; w < 16; ++w) {
    uint32_t v = q[w];
    sum += (int)(int8_t)(v & 0xFF) * (int)y[2 * w];
    sum += (int)(int8_t)((v >> 8) & 0xFF) * (int)y[2 * w + 1];
  }
  return (float)x.d * d * (float)sum;
}

// One lane's share of a Q4_0 block dot in `run_mmvq_q8_one`: part `p` of
// `ONE_LPB`, 8 quants, scaled.
// Q4_0: bytes `4p..4p+3` of `qs`, whose low nibbles are quants `4p..` and
// high nibbles quants `16 + 4p..`.
inline float dot_part(const BQ4_0 &x, const int8_t *y, float d, size_t p) {
  const uint16_t *q = reinterpret_cast<const uint16_t *>(x.qs) + 2 * p; // 4 B
  int32_t sum = 0;
  for (int w = 0; w < 2; ++w) {
    const uint32_t v = q[w];
    for (int b = 0; b < 2; ++b) {
      const uint32_t byte = (v >> (8 * b)) & 0xFF;
      const size_t j = 4 * p + 2 * w + b;
      sum += ((int)(byte & 0xF) - 8) * (int)y[j];
      sum += ((int)(byte >> 4) - 8) * (int)y[j + 16];
    }
  }
  return (float)x.d * d * (float)sum;
}

inline float dot_blk(const BQ4K &x, const int8_t *y, float d, const int32_t *s) {
  const sycl::vec<uint32_t, 4> *qv = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(x.qs);
  int32_t sumi = 0, summ = 0;
  for (int g = 0; g < 4; ++g) {
    const int8_t *yy = y + 64 * g;
    int32_t lo = 0, hi = 0;
    for (int v = 0; v < 2; ++v) { // 2 x 16 B covers the group's 32 quant bytes
      sycl::vec<uint32_t, 4> q4 = qv[2 * g + v];
      for (int w = 0; w < 4; ++w) {
        uint32_t vv = q4[w];
        const int8_t *ya = yy + 16 * v + 4 * w;
        const int8_t *yb = ya + 32;
        for (int b = 0; b < 4; ++b) {
          uint32_t byte = (vv >> (8 * b)) & 0xFF;
          lo += (int)(byte & 0xF) * (int)ya[b];
          hi += (int)(byte >> 4) * (int)yb[b];
        }
      }
    }
    uint8_t sc, mn;
    get_scale_min_k4(2 * g, x.scales, sc, mn);
    sumi += sc * lo;
    summ += mn * s[2 * g];
    get_scale_min_k4(2 * g + 1, x.scales, sc, mn);
    sumi += sc * hi;
    summ += mn * s[2 * g + 1];
  }
  return d * ((float)x.d * (float)sumi - (float)x.dmin * (float)summ);
}

inline float dot_blk(const BQ5K &x, const int8_t *y, float d, const int32_t *s) {
  const sycl::vec<uint32_t, 4> *qv = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(x.qs);
  const sycl::vec<uint32_t, 4> *hv = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(x.qh);
  int32_t sumi = 0, summ = 0;
  for (int g = 0; g < 4; ++g) {
    const int8_t *yy = y + 64 * g;
    const int sh1 = 2 * g, sh2 = 2 * g + 1;
    int32_t lo = 0, hi = 0;
    for (int v = 0; v < 2; ++v) {
      sycl::vec<uint32_t, 4> q4 = qv[2 * g + v];
      sycl::vec<uint32_t, 4> h4 = hv[v]; // qh is the same 32 B for every group
      for (int w = 0; w < 4; ++w) {
        uint32_t qq = q4[w], hh = h4[w];
        const int8_t *ya = yy + 16 * v + 4 * w;
        const int8_t *yb = ya + 32;
        for (int b = 0; b < 4; ++b) {
          uint32_t qb = (qq >> (8 * b)) & 0xFF;
          uint32_t hb = (hh >> (8 * b)) & 0xFF;
          lo += (int)((qb & 0xF) + (((hb >> sh1) & 1) << 4)) * (int)ya[b];
          hi += (int)((qb >> 4) + (((hb >> sh2) & 1) << 4)) * (int)yb[b];
        }
      }
    }
    uint8_t sc, mn;
    get_scale_min_k4(2 * g, x.scales, sc, mn);
    sumi += sc * lo;
    summ += mn * s[2 * g];
    get_scale_min_k4(2 * g + 1, x.scales, sc, mn);
    sumi += sc * hi;
    summ += mn * s[2 * g + 1];
  }
  return d * ((float)x.d * (float)sumi - (float)x.dmin * (float)summ);
}

inline float dot_blk(const BQ6K &x, const int8_t *y, float d, const int32_t *) {
  // Element p = 128*h + 32*qd + l: low 4 bits from ql[64h + l + 32*(qd&1)]
  // (nibble qd>>1), high 2 bits from qh[32h + l] >> 2*qd; scale per 16.
  int32_t sumi = 0;
  for (int h = 0; h < 2; ++h) {
    const uint8_t *ql = x.ql + 64 * h;
    const uint8_t *qh = x.qh + 32 * h;
    for (int qd = 0; qd < 4; ++qd) {
      const uint8_t *qlo = ql + 32 * (qd & 1);
      const int nsh = 4 * (qd >> 1), hsh = 2 * qd;
      const int8_t *yy = y + 128 * h + 32 * qd;
      int32_t a = 0, b = 0;
      for (int l = 0; l < 16; ++l)
        a += ((int)(((qlo[l] >> nsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4)) - 32) * yy[l];
      for (int l = 16; l < 32; ++l)
        b += ((int)(((qlo[l] >> nsh) & 0xF) | (((qh[l] >> hsh) & 3) << 4)) - 32) * yy[l];
      sumi += x.scales[8 * h + 2 * qd] * a + x.scales[8 * h + 2 * qd + 1] * b;
    }
  }
  return (float)x.d * d * (float)sumi;
}

template <typename Blk, int BLK, typename Dot>
int run_mmvq_q8(CandleSyclQueue *cq, const void *w, const void *act, bool act_f16, void *out,
                bool out_f16, size_t n, size_t k, size_t m, int8_t *q8, float *d8, int32_t *s32,
                float *tmp, size_t ch, Dot dot) {
  size_t nblk = k / BLK;
  const Blocks<Blk> wb(w, n * nblk);
  try {
    quantize_act(cq->q, BLK, act, act_f16, k, m, q8, d8, s32);
    launch_chunked(cq->q, n, m, nblk, ch, tmp, out, out_f16, [=](size_t mi, size_t row, size_t b) {
      size_t yb = mi * nblk + b;
      return dot(wb[row * nblk + b], q8 + yb * BLK, d8[yb], s32 + yb * 8);
    });
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_LAUNCH;
  }
}

// Lanes that share one 32-wide block in `run_mmvq_q8_one`: each takes 8
// consecutive quants, so a sub-group reads 4 whole consecutive blocks.
constexpr size_t ONE_LPB = 4;

// Threads that share one row in `run_mmvq_q8_one`: one sub-group, or 128
// threads for rows of 256 blocks and more, which are too few to fill the
// device a sub-group each. It depends on `nblk` alone, so a row's sum does not
// depend on which rows share its work-group.
inline size_t one_row_threads(size_t nblk) { return nblk >= 256 ? 128 : 16; }

// Bytes of the `scratch` that `run_mmvq_q8_one` needs for a `k`-wide row:
// the quantized row (`k` int8) then one f32 scale per 32.
inline size_t one_scratch_bytes(size_t k) { return k + k / QK * sizeof(float); }

// One lane's share of block `g` (of the whole tensor) in `run_mmvq_q8_one`:
// quants `8p..8p+7`, against activation block `y` with scale `dy`.
template <typename Blk> struct OneRow;
template <> struct OneRow<BQ8_0> {
  // Reordered (`Blocks<BQ8_0>`): the 8 quants are one aligned 8-byte load.
  const uint8_t *qs;
  const f16 *d;
  OneRow(const void *w, size_t n_blocks)
      : qs(static_cast<const uint8_t *>(w)),
        d(reinterpret_cast<const f16 *>(static_cast<const uint8_t *>(w) + n_blocks * QK)) {}
  float operator()(size_t g, const int8_t *y, float dy, size_t p) const {
    const sycl::uint2 wv = *reinterpret_cast<const sycl::uint2 *>(qs + g * QK + 8 * p);
    const sycl::uint2 yv = *reinterpret_cast<const sycl::uint2 *>(y + 8 * p);
    return (float)d[g] * dy * (float)(dot4(wv.x(), yv.x()) + dot4(wv.y(), yv.y()));
  }
  // The same quants against the block's float activations `y[0..32]`.
  float operator()(size_t g, const float *y, size_t p) const {
    const sycl::float4 *yv = reinterpret_cast<const sycl::float4 *>(y + 8 * p);
    return dot8(g, p, yv[0], yv[1]);
  }
  // ... and against f16 ones (one 16-byte load).
  float operator()(size_t g, const f16 *y, size_t p) const {
    const sycl::vec<f16, 8> v = *reinterpret_cast<const sycl::vec<f16, 8> *>(y + 8 * p);
    return dot8(g, p, sycl::float4(v[0], v[1], v[2], v[3]), sycl::float4(v[4], v[5], v[6], v[7]));
  }

  // Lane `p`'s 8 quants of block `g` and the block's scale, loaded once for
  // several activation rows (`run_mmvq_q8_rows`).
  sycl::uint2 quants(size_t g, size_t p) const {
    return *reinterpret_cast<const sycl::uint2 *>(qs + g * QK + 8 * p);
  }
  float scale(size_t g) const { return (float)d[g]; }
  // `dot8` on preloaded quants and scale: the same arithmetic.
  static float dot8w(sycl::uint2 wv, float dg, sycl::float4 lo, sycl::float4 hi) {
    const float s = float(int8_t(wv.x())) * lo.x() + float(int8_t(wv.x() >> 8)) * lo.y() +
                    float(int8_t(wv.x() >> 16)) * lo.z() + float(int8_t(wv.x() >> 24)) * lo.w() +
                    float(int8_t(wv.y())) * hi.x() + float(int8_t(wv.y() >> 8)) * hi.y() +
                    float(int8_t(wv.y() >> 16)) * hi.z() + float(int8_t(wv.y() >> 24)) * hi.w();
    return dg * s;
  }
  // Lane `p`'s 8 activations of a 32-wide block, as floats.
  static void load8(const float *y, size_t p, sycl::float4 &lo, sycl::float4 &hi) {
    const sycl::float4 *yv = reinterpret_cast<const sycl::float4 *>(y + 8 * p);
    lo = yv[0];
    hi = yv[1];
  }
  static void load8(const f16 *y, size_t p, sycl::float4 &lo, sycl::float4 &hi) {
    const sycl::vec<f16, 8> v = *reinterpret_cast<const sycl::vec<f16, 8> *>(y + 8 * p);
    lo = sycl::float4(v[0], v[1], v[2], v[3]);
    hi = sycl::float4(v[4], v[5], v[6], v[7]);
  }

private:
  float dot8(size_t g, size_t p, sycl::float4 lo, sycl::float4 hi) const {
    return dot8w(quants(g, p), scale(g), lo, hi);
  }
};
template <> struct OneRow<BQ4_0> {
  const BQ4_0 *b;
  OneRow(const void *w, size_t) : b(static_cast<const BQ4_0 *>(w)) {}
  float operator()(size_t g, const int8_t *y, float dy, size_t p) const {
    return dot_part(b[g], y, dy, p);
  }
};

// `M` activation rows (2..8: a speculative verify) against Q8_0 weights, as
// `run_mmvq_q8_one` does one: every row of the output is computed with
// exactly its arithmetic (the same threads per weight row, blocks in the same
// order, the same reductions), so row `mi` equals the mat-vec of activation
// row `mi` alone, bit for bit. Each lane loads a weight block's quants and
// scale once and dots them with all `M` rows, so the weights stream once.
// The activations, `M * k` values, are reread per weight row from cache.
template <int M, typename Y>
void run_mmvq_q8_rows(sycl::queue &q, const OneRow<BQ8_0> wr, const Y *act, void *out,
                      bool out_f16, size_t n, size_t k) {
  constexpr size_t SG = 16;
  const size_t nblk = k / QK;
  const size_t T = one_row_threads(nblk), S = T / SG;
  size_t frows = 1;
  while (frows * T < 512 && frows * 64 <= n) frows *= 2;
  const size_t FWG = frows * T;
  const size_t fgroups = (n + frows - 1) / frows;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> part(sycl::range<1>(frows * S * M), h);
    h.parallel_for(sycl::nd_range<1>(fgroups * FWG, FWG),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const size_t lid = it.get_local_linear_id();
      const size_t r = lid / T, t = lid - r * T;
      const size_t row = it.get_group_linear_id() * frows + r;
      float acc[M];
#pragma unroll
      for (int mi = 0; mi < M; ++mi) acc[mi] = 0.f;
      if (row < n) {
        const size_t p = t % ONE_LPB;
        for (size_t b = t / ONE_LPB; b < nblk; b += T / ONE_LPB) {
          const size_t g = row * nblk + b;
          const sycl::uint2 wv = wr.quants(g, p);
          const float dg = wr.scale(g);
#pragma unroll
          for (int mi = 0; mi < M; ++mi) {
            sycl::float4 lo, hi;
            OneRow<BQ8_0>::load8(act + mi * k + b * QK, p, lo, hi);
            acc[mi] += OneRow<BQ8_0>::dot8w(wv, dg, lo, hi);
          }
        }
      }
      // Per activation row, `row_sum` of `run_mmvq_q8_one`: a sub-group
      // reduction, then the row's sub-groups added in order.
      const auto sg = it.get_sub_group();
#pragma unroll
      for (int mi = 0; mi < M; ++mi) {
        acc[mi] = sycl::reduce_over_group(sg, acc[mi], sycl::plus<float>());
        if (S > 1 && t % SG == 0) part[(mi * frows + r) * S + t / SG] = acc[mi];
      }
      if (S > 1) {
        sycl::group_barrier(it.get_group());
        if (t == 0) {
#pragma unroll
          for (int mi = 0; mi < M; ++mi) {
            float a = 0.f;
            for (size_t s = 0; s < S; ++s) a += part[(mi * frows + r) * S + s];
            acc[mi] = a;
          }
        }
      }
      if (t == 0 && row < n) {
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
          if (out_f16)
            static_cast<f16 *>(out)[mi * n + row] = (f16)acc[mi];
          else
            static_cast<float *>(out)[mi * n + row] = acc[mi];
        }
      }
    });
  });
}

// `run_mmvq_q8_rows` for `m` in 2..`ONE_MAX_M`.
constexpr size_t ONE_MAX_M = 8;
template <typename Y>
void run_mmvq_q8_rows_m(sycl::queue &q, const OneRow<BQ8_0> wr, const Y *act, void *out,
                        bool out_f16, size_t n, size_t k, size_t m) {
  switch (m) {
  case 2: return run_mmvq_q8_rows<2>(q, wr, act, out, out_f16, n, k);
  case 3: return run_mmvq_q8_rows<3>(q, wr, act, out, out_f16, n, k);
  case 4: return run_mmvq_q8_rows<4>(q, wr, act, out, out_f16, n, k);
  case 5: return run_mmvq_q8_rows<5>(q, wr, act, out, out_f16, n, k);
  case 6: return run_mmvq_q8_rows<6>(q, wr, act, out, out_f16, n, k);
  case 7: return run_mmvq_q8_rows<7>(q, wr, act, out, out_f16, n, k);
  default: return run_mmvq_q8_rows<8>(q, wr, act, out, out_f16, n, k);
  }
}

// One activation row (decode) against 32-wide blocks, where `run_mmvq_q8`
// takes three launches plus scratch at any batch. Q8_0 weights take one
// launch, which dots the weights with the activations as they are (f32 or
// f16, read straight from global memory, where they stay cached), with work-
// groups of up to 512 threads while there are 64 rows a group. For Q4_0 a
// first kernel quantizes
// the row into `scratch` with `quantize_block`, one work-item per block. In
// the second each work-group copies it to local memory, and
// `one_row_threads` threads take each weight row, `ONE_LPB` per block: thread
// `t` sums its share of blocks `t / ONE_LPB`, `+ T / ONE_LPB`, ... in order,
// a sub-group reduction sums the sub-group, and a row's sub-groups are added
// in order. Rows per work-group grow with `n` (up to 512 threads), which
// changes no row's arithmetic.
template <typename Blk>
int run_mmvq_q8_one(CandleSyclQueue *cq, const void *w, const void *act, bool act_f16,
                    void *out, bool out_f16, size_t n, size_t k, size_t m, void *scratch) {
  constexpr size_t SG = 16;
  const size_t nblk = k / QK;
  const size_t T = one_row_threads(nblk), S = T / SG;
  size_t rows = 1;
  while (rows * T < 512 && rows * 512 <= n) rows *= 2;
  const size_t WG = rows * T;
  const size_t groups = (n + rows - 1) / rows;
  const OneRow<Blk> wr(w, n * nblk);
  // A row's sub-group partials, summed in order (all threads must call it).
  auto row_sum = [=](sycl::nd_item<1> it, float acc, size_t r, size_t t, float *part) {
    acc = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
    if (S > 1) {
      if (t % SG == 0) part[r * S + t / SG] = acc;
      sycl::group_barrier(it.get_group());
      if (t == 0) {
        acc = 0.f;
        for (size_t s = 0; s < S; ++s) acc += part[r * S + s];
      }
    }
    return acc;
  };
  auto store = [=](size_t row, float acc) {
    if (out_f16)
      static_cast<f16 *>(out)[row] = (f16)acc;
    else
      static_cast<float *>(out)[row] = acc;
  };
  if constexpr (std::is_same_v<Blk, BQ8_0>) {
    if (m > 1) {
      if (m > ONE_MAX_M) return CANDLE_SYCL_ERR_INVALID;
      try {
        if (act_f16)
          run_mmvq_q8_rows_m(cq->q, wr, static_cast<const f16 *>(act), out, out_f16, n, k, m);
        else
          run_mmvq_q8_rows_m(cq->q, wr, static_cast<const float *>(act), out, out_f16, n, k, m);
        return CANDLE_SYCL_OK;
      } catch (...) {
        return CANDLE_SYCL_ERR_LAUNCH;
      }
    }
    size_t frows = 1;
    while (frows * T < 512 && frows * 64 <= n) frows *= 2;
    const size_t FWG = frows * T;
    const size_t fgroups = (n + frows - 1) / frows;
    try {
      cq->q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(frows * S), h);
        h.parallel_for(sycl::nd_range<1>(fgroups * FWG, FWG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t lid = it.get_local_linear_id();
          const size_t r = lid / T, t = lid - r * T;
          const size_t row = it.get_group_linear_id() * frows + r;
          float acc = 0.f;
          if (row < n) {
            const size_t p = t % ONE_LPB;
            auto run = [&](const auto *y) {
              for (size_t b = t / ONE_LPB; b < nblk; b += T / ONE_LPB) {
                acc += wr(row * nblk + b, y + b * QK, p);
              }
            };
            if (act_f16)
              run(static_cast<const f16 *>(act));
            else
              run(static_cast<const float *>(act));
          }
          acc = row_sum(it, acc, r, t, &part[0]);
          if (t == 0 && row < n) store(row, acc);
        });
      });
      return CANDLE_SYCL_OK;
    } catch (...) {
      return CANDLE_SYCL_ERR_LAUNCH;
    }
  }
  if (m != 1) return CANDLE_SYCL_ERR_INVALID; // Q4_0: one row only
  int8_t *q8 = static_cast<int8_t *>(scratch);
  float *d8 = reinterpret_cast<float *>(q8 + k);
  try {
    cq->q.parallel_for(sycl::range<1>(nblk), [=](sycl::id<1> i) {
      quantize_block<QK>(act, act_f16, i[0], q8 + i[0] * QK, d8 + i[0], nullptr);
    });
    cq->q.submit([&](sycl::handler &h) {
      sycl::local_accessor<sycl::int4, 1> sq(sycl::range<1>(k / 16), h);
      sycl::local_accessor<float, 1> sd(sycl::range<1>(nblk), h);
      sycl::local_accessor<float, 1> part(sycl::range<1>(rows * S), h);
      h.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t lid = it.get_local_linear_id();
        const sycl::int4 *gq = reinterpret_cast<const sycl::int4 *>(q8);
        for (size_t i = lid; i < k / 16; i += WG) sq[i] = gq[i];
        for (size_t i = lid; i < nblk; i += WG) sd[i] = d8[i];
        sycl::group_barrier(it.get_group());
        const int8_t *lq = reinterpret_cast<const int8_t *>(&sq[0]);
        const size_t r = lid / T, t = lid - r * T;
        const size_t row = it.get_group_linear_id() * rows + r;
        float acc = 0.f;
        if (row < n) {
          const size_t p = t % ONE_LPB;
          for (size_t b = t / ONE_LPB; b < nblk; b += T / ONE_LPB) {
            acc += wr(row * nblk + b, lq + b * QK, sd[b], p);
          }
        }
        acc = row_sum(it, acc, r, t, &part[0]);
        if (t == 0 && row < n) store(row, acc);
      });
    });
    return CANDLE_SYCL_OK;
  } catch (...) {
    return CANDLE_SYCL_ERR_LAUNCH;
  }
}
} // namespace

// Single-row mat-vec: `run_mmvq_q8_one`, one launch for Q8_0 (activations
// as they are) or two for Q4_0 (int8). `scratch` holds `k + k / 8` bytes (`k` int8,
// then `k / 32` f32 scales); the one-launch path does not touch it.
// `n` rows of `k` (a multiple of 32); `act` / `out` as for
// `candle_sycl_mmvq_q8`. `m` activation rows: 1, or up to 8 for Q8_0
// (`run_mmvq_q8_rows`, each row bit-identical to it alone). Returns
// CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE for types it does not cover (anything but
// Q4_0 / Q8_0) and CANDLE_SYCL_ERR_INVALID for a `k` or `m` it does not; the
// caller then uses `candle_sycl_mmvq_q8`.
extern "C" int candle_sycl_mmvq_q8_one(CandleSyclQueue *q, uint32_t dt, const void *w,
                                       const void *act, int act_f16, void *out, int out_f16,
                                       size_t n, size_t k, size_t m, void *scratch) {
  if (k == 0 || k % QK != 0 || m == 0) return CANDLE_SYCL_ERR_INVALID;
  const bool af = act_f16 != 0, of = out_f16 != 0;
  switch (dt) {
  case G_Q4_0: return run_mmvq_q8_one<BQ4_0>(q, w, act, af, out, of, n, k, m, scratch);
  case G_Q8_0: return run_mmvq_q8_one<BQ8_0>(q, w, act, af, out, of, n, k, m, scratch);
  default: return CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE;
  }
}

// Integer mat-vec. `act` / `out` are f32, or f16 when `act_f16` / `out_f16`.
// Scratch: `q8` holds `m*k` bytes, `d8` `m*(k/blk)` f32s, `s32` `m*(k/blk)*8`
// i32s (blk = 256 for K-quants, 32 otherwise), `tmp` `m*n*ceil((k/blk)/ch)`
// f32s. Returns CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE for types without an integer
// kernel; the caller then uses `candle_sycl_mmvq`.
extern "C" int candle_sycl_mmvq_q8(CandleSyclQueue *q, uint32_t dt, const void *w,
                                   const void *act, int act_f16, void *out, int out_f16,
                                   size_t n, size_t k, size_t m, int8_t *q8, float *d8,
                                   int32_t *s32, float *tmp, size_t ch) {
  const bool af = act_f16 != 0, of = out_f16 != 0;
  // `dot_blk` is overloaded on the block type, so one lambda serves every case.
  auto dot = [](const auto &x, const int8_t *y, float d, const int32_t *s) {
    return dot_blk(x, y, d, s);
  };
  switch (dt) {
  case G_Q4_0: return run_mmvq_q8<BQ4_0, QK>(q, w, act, af, out, of, n, k, m, q8, d8, s32, tmp, ch, dot);
  case G_Q8_0: return run_mmvq_q8<BQ8_0, QK>(q, w, act, af, out, of, n, k, m, q8, d8, s32, tmp, ch, dot);
  case G_Q4K: return run_mmvq_q8<BQ4K, QK_K>(q, w, act, af, out, of, n, k, m, q8, d8, s32, tmp, ch, dot);
  case G_Q5K: return run_mmvq_q8<BQ5K, QK_K>(q, w, act, af, out, of, n, k, m, q8, d8, s32, tmp, ch, dot);
  case G_Q6K: return run_mmvq_q8<BQ6K, QK_K>(q, w, act, af, out, of, n, k, m, q8, d8, s32, tmp, ch, dot);
  default: return CANDLE_SYCL_ERR_UNSUPPORTED_DTYPE;
  }
}

// Float mat-vec; `tmp` as for `candle_sycl_mmvq_q8`.
extern "C" int candle_sycl_mmvq(CandleSyclQueue *q, uint32_t dt, const void *w, const float *act,
                                float *out, size_t n, size_t k, size_t m, float *tmp,
                                size_t ch) {
  if (m > MAX_M) return CANDLE_SYCL_ERR_INVALID;
  return dispatch_blk(dt, [&](auto tag) {
    return run_mmvq<typename decltype(tag)::Blk, decltype(tag)::blk>(
        q, w, act, out, n, k, m, tmp, ch,
        [](const auto &b, float *y) { deq_blk(b, y); });
  });
}
