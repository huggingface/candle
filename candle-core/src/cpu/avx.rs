use super::{Cpu, CpuBF16, CpuF16};
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use half::{bf16, f16};

const STEP: usize = 64;
const EPR: usize = 8;
const ARR: usize = STEP / EPR;

const STEP512: usize = 128;
const EPR512: usize = 16;
const ARR512: usize = STEP512 / EPR512;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let t0 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let t1 = _mm_hadd_ps(t0, t0);
    _mm_cvtss_f32(_mm_hadd_ps(t1, t1))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_bf16x8_to_f32x8(mem_addr: *const bf16) -> __m256 {
    let bits = _mm_loadu_si128(mem_addr as *const __m128i);
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bits)))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_f32x16_to_bf16x16_rne(mem_addr: *mut bf16, lo: __m256, hi: __m256) {
    let u_lo = _mm256_castps_si256(lo);
    let abs_lo = _mm256_and_si256(u_lo, _mm256_set1_epi32(0x7FFF_FFFF));
    let nan_lo = _mm256_cmpgt_epi32(abs_lo, _mm256_set1_epi32(0x7F80_0000));
    let lsb_lo = _mm256_and_si256(_mm256_srli_epi32::<16>(u_lo), _mm256_set1_epi32(1));
    let bias_lo = _mm256_add_epi32(lsb_lo, _mm256_set1_epi32(0x7FFF));
    let added_lo = _mm256_add_epi32(u_lo, bias_lo);
    let kept_lo = _mm256_blendv_epi8(added_lo, u_lo, nan_lo);
    let q_lo = _mm256_or_si256(kept_lo, _mm256_set1_epi32(0x0040_0000));
    let res_lo = _mm256_srli_epi32::<16>(_mm256_blendv_epi8(kept_lo, q_lo, nan_lo));

    let u_hi = _mm256_castps_si256(hi);
    let abs_hi = _mm256_and_si256(u_hi, _mm256_set1_epi32(0x7FFF_FFFF));
    let nan_hi = _mm256_cmpgt_epi32(abs_hi, _mm256_set1_epi32(0x7F80_0000));
    let lsb_hi = _mm256_and_si256(_mm256_srli_epi32::<16>(u_hi), _mm256_set1_epi32(1));
    let bias_hi = _mm256_add_epi32(lsb_hi, _mm256_set1_epi32(0x7FFF));
    let added_hi = _mm256_add_epi32(u_hi, bias_hi);
    let kept_hi = _mm256_blendv_epi8(added_hi, u_hi, nan_hi);
    let q_hi = _mm256_or_si256(kept_hi, _mm256_set1_epi32(0x0040_0000));
    let res_hi = _mm256_srli_epi32::<16>(_mm256_blendv_epi8(kept_hi, q_hi, nan_hi));

    // _mm256_packus_epi32 interleaves 64-bit lanes [lo0, hi0, lo1, hi1];
    // permute4x64::<0xD8> = (0, 2, 1, 3) restores [lo0, lo1, hi0, hi1].
    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(res_lo, res_hi));
    _mm256_storeu_si256(mem_addr as *mut __m256i, packed);
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_bf16x16_to_f32x16(mem_addr: *const bf16) -> __m512 {
    let bits = _mm256_loadu_si256(mem_addr as *const __m256i);
    _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(bits)))
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn cvt_f32x16_to_bf16x16_rne(v: __m512) -> __m256i {
    let u = _mm512_castps_si512(v);
    let abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFF_FFFF));
    let is_nan = _mm512_cmpgt_epu32_mask(abs_u, _mm512_set1_epi32(0x7F80_0000));
    let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(u), _mm512_set1_epi32(1));
    let bias = _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7FFF));
    let rounded = _mm512_mask_add_epi32(u, !is_nan, u, bias);
    let qnan = _mm512_or_si512(rounded, _mm512_set1_epi32(0x0040_0000));
    let res = _mm512_mask_mov_epi32(rounded, is_nan, qnan);
    _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(res))
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_dot_f32_avx512(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut sum = [_mm512_setzero_ps(); ARR512];
    let mut i = 0;
    while i + STEP512 <= k {
        for j in 0..ARR512 {
            let va = _mm512_loadu_ps(a_row.add(i + j * EPR512));
            let vb = _mm512_loadu_ps(b_row.add(i + j * EPR512));
            sum[j] = _mm512_fmadd_ps(va, vb, sum[j]);
        }
        i += STEP512;
    }
    let a0 = _mm512_add_ps(_mm512_add_ps(sum[0], sum[1]), _mm512_add_ps(sum[2], sum[3]));
    let a1 = _mm512_add_ps(_mm512_add_ps(sum[4], sum[5]), _mm512_add_ps(sum[6], sum[7]));
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    while i + EPR512 <= k {
        let va = _mm512_loadu_ps(a_row.add(i));
        let vb = _mm512_loadu_ps(b_row.add(i));
        acc += _mm512_reduce_add_ps(_mm512_mul_ps(va, vb));
        i += EPR512;
    }
    while i < k {
        acc += *a_row.add(i) * (*b_row.add(i));
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_f32_avx2_fma(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut sum = [_mm256_setzero_ps(); ARR];
    let mut i = 0;
    while i + STEP <= k {
        for j in 0..ARR {
            let va = _mm256_loadu_ps(a_row.add(i + j * EPR));
            let vb = _mm256_loadu_ps(b_row.add(i + j * EPR));
            sum[j] = _mm256_fmadd_ps(va, vb, sum[j]);
        }
        i += STEP;
    }
    let a0 = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3]));
    let a1 = _mm256_add_ps(_mm256_add_ps(sum[4], sum[5]), _mm256_add_ps(sum[6], sum[7]));
    let mut acc = hsum256_ps(_mm256_add_ps(a0, a1));
    while i + EPR <= k {
        let va = _mm256_loadu_ps(a_row.add(i));
        let vb = _mm256_loadu_ps(b_row.add(i));
        acc += hsum256_ps(_mm256_mul_ps(va, vb));
        i += EPR;
    }
    while i < k {
        acc += *a_row.add(i) * (*b_row.add(i));
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_sum_avx512(row: *const f32, b: *mut f32, k: usize) {
    let mut sum = [_mm512_setzero_ps(); ARR512];
    let mut i = 0;
    while i + STEP512 <= k {
        for j in 0..ARR512 {
            sum[j] = _mm512_add_ps(sum[j], _mm512_loadu_ps(row.add(i + j * EPR512)));
        }
        i += STEP512;
    }
    let a0 = _mm512_add_ps(_mm512_add_ps(sum[0], sum[1]), _mm512_add_ps(sum[2], sum[3]));
    let a1 = _mm512_add_ps(_mm512_add_ps(sum[4], sum[5]), _mm512_add_ps(sum[6], sum[7]));
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    while i + EPR512 <= k {
        acc += _mm512_reduce_add_ps(_mm512_loadu_ps(row.add(i)));
        i += EPR512;
    }
    while i < k {
        acc += *row.add(i);
        i += 1;
    }
    *b = acc;
}

#[target_feature(enable = "avx2")]
unsafe fn vec_sum_avx2(row: *const f32, b: *mut f32, k: usize) {
    let mut sum = [_mm256_setzero_ps(); ARR];
    let mut i = 0;
    while i + STEP <= k {
        for j in 0..ARR {
            sum[j] = _mm256_add_ps(sum[j], _mm256_loadu_ps(row.add(i + j * EPR)));
        }
        i += STEP;
    }
    let a0 = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3]));
    let a1 = _mm256_add_ps(_mm256_add_ps(sum[4], sum[5]), _mm256_add_ps(sum[6], sum[7]));
    let mut acc = hsum256_ps(_mm256_add_ps(a0, a1));
    while i < k {
        acc += *row.add(i);
        i += 1;
    }
    *b = acc;
}

#[target_feature(enable = "avx512f,fma,f16c")]
unsafe fn vec_dot_f16_avx512_f16c(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let mut sum = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let va = _mm512_cvtph_ps(_mm256_loadu_si256(a_row.add(i + j * 16) as *const __m256i));
            let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b_row.add(i + j * 16) as *const __m256i));
            sum[j] = _mm512_fmadd_ps(va, vb, sum[j]);
        }
        i += 64;
    }
    let s01 = _mm512_add_ps(sum[0], sum[1]);
    let s23 = _mm512_add_ps(sum[2], sum[3]);
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(s01, s23));
    while i + 16 <= k {
        let va = _mm512_cvtph_ps(_mm256_loadu_si256(a_row.add(i) as *const __m256i));
        let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b_row.add(i) as *const __m256i));
        acc += _mm512_reduce_add_ps(_mm512_mul_ps(va, vb));
        i += 16;
    }
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_f16_avx2_fma(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let mut sum = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            sum[j] = CurrentCpuF16::vec_fma(
                sum[j],
                CurrentCpuF16::load(a_row.add(i + j * EPR)),
                CurrentCpuF16::load(b_row.add(i + j * EPR)),
            );
        }
        i += 32;
    }
    let s01 = _mm256_add_ps(sum[0], sum[1]);
    let s23 = _mm256_add_ps(sum[2], sum[3]);
    let mut acc = hsum256_ps(_mm256_add_ps(s01, s23));
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_f16_avx2_fma_f16c(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let mut sum = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            let va = _mm256_cvtph_ps(_mm_loadu_si128(a_row.add(i + j * EPR) as *const __m128i));
            let vb = _mm256_cvtph_ps(_mm_loadu_si128(b_row.add(i + j * EPR) as *const __m128i));
            sum[j] = _mm256_fmadd_ps(va, vb, sum[j]);
        }
        i += 32;
    }
    let s01 = _mm256_add_ps(sum[0], sum[1]);
    let s23 = _mm256_add_ps(sum[2], sum[3]);
    let mut acc = hsum256_ps(_mm256_add_ps(s01, s23));
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

/// AVX-512F + AVX-512BW + FMA BF16 dot product using lane-commutative `vpunpcklwd`/`vpunpckhwd`
/// unpacking into 512-bit `f32` lanes. Because dot-product addition is commutative,
/// matching `unpacklo`/`unpackhi` on `a` and `b` avoids `vpmovzxwd` + `vpslld`
/// port-5 serialization and achieves near-peak L1/L2 bandwidth on all AVX-512F+BW CPUs
/// (including those without `avx512bf16`).
#[target_feature(enable = "avx512f,avx512bw,fma")]
unsafe fn vec_dot_bf16_avx512_bw_fma(
    a_row: *const bf16,
    b_row: *const bf16,
    c: *mut f32,
    k: usize,
) {
    let zero = _mm512_setzero_si512();
    let mut sum = [_mm512_setzero_ps(); 8];
    let mut i = 0;
    while i + STEP512 <= k {
        for g in 0..2 {
            let base = i + g * 64;
            let ra0 = _mm512_loadu_si512(a_row.add(base) as *const _);
            let rb0 = _mm512_loadu_si512(b_row.add(base) as *const _);
            let ra1 = _mm512_loadu_si512(a_row.add(base + 32) as *const _);
            let rb1 = _mm512_loadu_si512(b_row.add(base + 32) as *const _);
            sum[g * 4] = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, ra0)),
                _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, rb0)),
                sum[g * 4],
            );
            sum[g * 4 + 1] = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, ra0)),
                _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, rb0)),
                sum[g * 4 + 1],
            );
            sum[g * 4 + 2] = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, ra1)),
                _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, rb1)),
                sum[g * 4 + 2],
            );
            sum[g * 4 + 3] = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, ra1)),
                _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, rb1)),
                sum[g * 4 + 3],
            );
        }
        i += STEP512;
    }
    let a0 = _mm512_add_ps(_mm512_add_ps(sum[0], sum[1]), _mm512_add_ps(sum[2], sum[3]));
    let a1 = _mm512_add_ps(_mm512_add_ps(sum[4], sum[5]), _mm512_add_ps(sum[6], sum[7]));
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    while i + 32 <= k {
        let ra = _mm512_loadu_si512(a_row.add(i) as *const _);
        let rb = _mm512_loadu_si512(b_row.add(i) as *const _);
        let va_lo = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, ra));
        let vb_lo = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, rb));
        let va_hi = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, ra));
        let vb_hi = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, rb));
        let prod = _mm512_fmadd_ps(va_lo, vb_lo, _mm512_mul_ps(va_hi, vb_hi));
        acc += _mm512_reduce_add_ps(prod);
        i += 32;
    }
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn vec_dot_bf16_avx512_fma(a_row: *const bf16, b_row: *const bf16, c: *mut f32, k: usize) {
    let mut sum = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let va = load_bf16x16_to_f32x16(a_row.add(i + j * 16));
            let vb = load_bf16x16_to_f32x16(b_row.add(i + j * 16));
            sum[j] = _mm512_fmadd_ps(va, vb, sum[j]);
        }
        i += 64;
    }
    let s01 = _mm512_add_ps(sum[0], sum[1]);
    let s23 = _mm512_add_ps(sum[2], sum[3]);
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(s01, s23));
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_bf16_avx2_fma(a_row: *const bf16, b_row: *const bf16, c: *mut f32, k: usize) {
    let mut sum = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            let va = load_bf16x8_to_f32x8(a_row.add(i + j * EPR));
            let vb = load_bf16x8_to_f32x8(b_row.add(i + j * EPR));
            sum[j] = _mm256_fmadd_ps(va, vb, sum[j]);
        }
        i += 32;
    }
    let s01 = _mm256_add_ps(sum[0], sum[1]);
    let s23 = _mm256_add_ps(sum[2], sum[3]);
    let mut acc = hsum256_ps(_mm256_add_ps(s01, s23));
    while i < k {
        acc += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = acc;
}

#[target_feature(enable = "avx512f,f16c")]
unsafe fn vec_add_f16_avx512_f16c(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let va = _mm512_cvtph_ps(_mm256_loadu_si256(a_row.add(i + j * 16) as *const __m256i));
            let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b_row.add(i + j * 16) as *const __m256i));
            _mm256_storeu_si256(
                c.add(i + j * 16) as *mut __m256i,
                _mm512_cvtps_ph::<0>(_mm512_add_ps(va, vb)),
            );
        }
        i += 64;
    }
    while i + 16 <= k {
        let va = _mm512_cvtph_ps(_mm256_loadu_si256(a_row.add(i) as *const __m256i));
        let vb = _mm512_cvtph_ps(_mm256_loadu_si256(b_row.add(i) as *const __m256i));
        _mm256_storeu_si256(
            c.add(i) as *mut __m256i,
            _mm512_cvtps_ph::<0>(_mm512_add_ps(va, vb)),
        );
        i += 16;
    }
    while i < k {
        *c.add(i) = f16::from_f32((*a_row.add(i)).to_f32() + (*b_row.add(i)).to_f32());
        i += 1;
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn vec_add_f16_avx2_f16c(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            let va = _mm256_cvtph_ps(_mm_loadu_si128(a_row.add(i + j * EPR) as *const __m128i));
            let vb = _mm256_cvtph_ps(_mm_loadu_si128(b_row.add(i + j * EPR) as *const __m128i));
            _mm_storeu_si128(
                c.add(i + j * EPR) as *mut __m128i,
                _mm256_cvtps_ph::<0>(_mm256_add_ps(va, vb)),
            );
        }
        i += 32;
    }
    while i < k {
        *c.add(i) = f16::from_f32((*a_row.add(i)).to_f32() + (*b_row.add(i)).to_f32());
        i += 1;
    }
}

#[target_feature(enable = "avx512f,f16c")]
unsafe fn vec_scalar_add_f16_avx512_f16c(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let sv = _mm512_set1_ps(scalar.to_f32());
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let vx = _mm512_cvtph_ps(_mm256_loadu_si256(xs.add(i + j * 16) as *const __m256i));
            _mm256_storeu_si256(
                ys.add(i + j * 16) as *mut __m256i,
                _mm512_cvtps_ph::<0>(_mm512_add_ps(vx, sv)),
            );
        }
        i += 64;
    }
    while i + 16 <= k {
        let vx = _mm512_cvtph_ps(_mm256_loadu_si256(xs.add(i) as *const __m256i));
        _mm256_storeu_si256(
            ys.add(i) as *mut __m256i,
            _mm512_cvtps_ph::<0>(_mm512_add_ps(vx, sv)),
        );
        i += 16;
    }
    let s = scalar.to_f32();
    while i < k {
        *ys.add(i) = f16::from_f32((*xs.add(i)).to_f32() + s);
        i += 1;
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn vec_scalar_add_f16_avx2_f16c(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let sv = _mm256_set1_ps(scalar.to_f32());
    let mut i = 0;
    while i + 32 <= k {
        for j in 0..4 {
            let vx = _mm256_cvtph_ps(_mm_loadu_si128(xs.add(i + j * EPR) as *const __m128i));
            _mm_storeu_si128(
                ys.add(i + j * EPR) as *mut __m128i,
                _mm256_cvtps_ph::<0>(_mm256_add_ps(vx, sv)),
            );
        }
        i += 32;
    }
    let s = scalar.to_f32();
    while i < k {
        *ys.add(i) = f16::from_f32((*xs.add(i)).to_f32() + s);
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn vec_add_bf16_avx512_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + 64 <= k {
        let a0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i) as *const __m256i),
        ));
        let b0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i) as *const __m256i),
        ));
        let s0 = _mm512_add_ps(a0, b0);

        let a1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i + 16) as *const __m256i),
        ));
        let b1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i + 16) as *const __m256i),
        ));
        let s1 = _mm512_add_ps(a1, b1);

        // _mm512_cvtne2ps_pbh(a, b) places b in lanes 0..16 and a in lanes 16..32.
        let p0 = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s1, s0));
        _mm512_storeu_si512(c.add(i) as *mut _, p0);

        let a2 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i + 32) as *const __m256i),
        ));
        let b2 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i + 32) as *const __m256i),
        ));
        let s2 = _mm512_add_ps(a2, b2);

        let a3 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i + 48) as *const __m256i),
        ));
        let b3 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i + 48) as *const __m256i),
        ));
        let s3 = _mm512_add_ps(a3, b3);

        let p1 = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s3, s2));
        _mm512_storeu_si512(c.add(i + 32) as *mut _, p1);
        i += 64;
    }
    if i + 32 <= k {
        let a0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i) as *const __m256i),
        ));
        let b0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i) as *const __m256i),
        ));
        let s0 = _mm512_add_ps(a0, b0);

        let a1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(a_row.add(i + 16) as *const __m256i),
        ));
        let b1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(b_row.add(i + 16) as *const __m256i),
        ));
        let s1 = _mm512_add_ps(a1, b1);

        let packed = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s1, s0));
        _mm512_storeu_si512(c.add(i) as *mut _, packed);
        i += 32;
    }
    if i + 16 <= k {
        for off in [0usize, 8] {
            let a = _mm256_cvtpbh_ps(core::mem::transmute::<__m128i, __m128bh>(_mm_loadu_si128(
                a_row.add(i + off) as *const __m128i,
            )));
            let b = _mm256_cvtpbh_ps(core::mem::transmute::<__m128i, __m128bh>(_mm_loadu_si128(
                b_row.add(i + off) as *const __m128i,
            )));
            let s = _mm256_add_ps(a, b);
            let p = core::mem::transmute::<__m128bh, __m128i>(_mm256_cvtneps_pbh(s));
            _mm_storeu_si128(c.add(i + off) as *mut __m128i, p);
        }
        i += 16;
    }
    while i < k {
        *c.add(i) = bf16::from_f32((*a_row.add(i)).to_f32() + (*b_row.add(i)).to_f32());
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_add_bf16_avx512(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let va = load_bf16x16_to_f32x16(a_row.add(i + j * 16));
            let vb = load_bf16x16_to_f32x16(b_row.add(i + j * 16));
            _mm256_storeu_si256(
                c.add(i + j * 16) as *mut __m256i,
                cvt_f32x16_to_bf16x16_rne(_mm512_add_ps(va, vb)),
            );
        }
        i += 64;
    }
    while i + 16 <= k {
        let va = load_bf16x16_to_f32x16(a_row.add(i));
        let vb = load_bf16x16_to_f32x16(b_row.add(i));
        _mm256_storeu_si256(
            c.add(i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_rne(_mm512_add_ps(va, vb)),
        );
        i += 16;
    }
    while i < k {
        *c.add(i) = bf16::from_f32((*a_row.add(i)).to_f32() + (*b_row.add(i)).to_f32());
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn vec_add_bf16_avx2(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + 32 <= k {
        let s0 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i)),
            load_bf16x8_to_f32x8(b_row.add(i)),
        );
        let s1 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i + 8)),
            load_bf16x8_to_f32x8(b_row.add(i + 8)),
        );
        store_f32x16_to_bf16x16_rne(c.add(i), s0, s1);

        let s2 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i + 16)),
            load_bf16x8_to_f32x8(b_row.add(i + 16)),
        );
        let s3 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i + 24)),
            load_bf16x8_to_f32x8(b_row.add(i + 24)),
        );
        store_f32x16_to_bf16x16_rne(c.add(i + 16), s2, s3);
        i += 32;
    }
    if i + 16 <= k {
        let s0 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i)),
            load_bf16x8_to_f32x8(b_row.add(i)),
        );
        let s1 = _mm256_add_ps(
            load_bf16x8_to_f32x8(a_row.add(i + 8)),
            load_bf16x8_to_f32x8(b_row.add(i + 8)),
        );
        store_f32x16_to_bf16x16_rne(c.add(i), s0, s1);
        i += 16;
    }
    while i < k {
        *c.add(i) = bf16::from_f32((*a_row.add(i)).to_f32() + (*b_row.add(i)).to_f32());
        i += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
unsafe fn vec_scalar_add_bf16_avx512_bf16(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = _mm512_set1_ps(scalar.to_f32());
    let mut i = 0;
    while i + 64 <= k {
        let x0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i) as *const __m256i),
        ));
        let s0 = _mm512_add_ps(x0, sv);
        let x1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i + 16) as *const __m256i),
        ));
        let s1 = _mm512_add_ps(x1, sv);
        let p0 = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s1, s0));
        _mm512_storeu_si512(ys.add(i) as *mut _, p0);

        let x2 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i + 32) as *const __m256i),
        ));
        let s2 = _mm512_add_ps(x2, sv);
        let x3 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i + 48) as *const __m256i),
        ));
        let s3 = _mm512_add_ps(x3, sv);
        let p1 = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s3, s2));
        _mm512_storeu_si512(ys.add(i + 32) as *mut _, p1);
        i += 64;
    }
    if i + 32 <= k {
        let x0 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i) as *const __m256i),
        ));
        let s0 = _mm512_add_ps(x0, sv);
        let x1 = _mm512_cvtpbh_ps(core::mem::transmute::<__m256i, __m256bh>(
            _mm256_loadu_si256(xs.add(i + 16) as *const __m256i),
        ));
        let s1 = _mm512_add_ps(x1, sv);
        let p0 = core::mem::transmute::<__m512bh, __m512i>(_mm512_cvtne2ps_pbh(s1, s0));
        _mm512_storeu_si512(ys.add(i) as *mut _, p0);
        i += 32;
    }
    if i + 16 <= k {
        let sv256 = _mm256_set1_ps(scalar.to_f32());
        for off in [0usize, 8] {
            let x = _mm256_cvtpbh_ps(core::mem::transmute::<__m128i, __m128bh>(_mm_loadu_si128(
                xs.add(i + off) as *const __m128i,
            )));
            let s = _mm256_add_ps(x, sv256);
            let p = core::mem::transmute::<__m128bh, __m128i>(_mm256_cvtneps_pbh(s));
            _mm_storeu_si128(ys.add(i + off) as *mut __m128i, p);
        }
        i += 16;
    }
    let s = scalar.to_f32();
    while i < k {
        *ys.add(i) = bf16::from_f32((*xs.add(i)).to_f32() + s);
        i += 1;
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn vec_scalar_add_bf16_avx512(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = _mm512_set1_ps(scalar.to_f32());
    let mut i = 0;
    while i + 64 <= k {
        for j in 0..4 {
            let vx = load_bf16x16_to_f32x16(xs.add(i + j * 16));
            _mm256_storeu_si256(
                ys.add(i + j * 16) as *mut __m256i,
                cvt_f32x16_to_bf16x16_rne(_mm512_add_ps(vx, sv)),
            );
        }
        i += 64;
    }
    while i + 16 <= k {
        let vx = load_bf16x16_to_f32x16(xs.add(i));
        _mm256_storeu_si256(
            ys.add(i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_rne(_mm512_add_ps(vx, sv)),
        );
        i += 16;
    }
    let s = scalar.to_f32();
    while i < k {
        *ys.add(i) = bf16::from_f32((*xs.add(i)).to_f32() + s);
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn vec_scalar_add_bf16_avx2(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = _mm256_set1_ps(scalar.to_f32());
    let mut i = 0;
    while i + 32 <= k {
        let s0 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i)), sv);
        let s1 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i + 8)), sv);
        store_f32x16_to_bf16x16_rne(ys.add(i), s0, s1);

        let s2 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i + 16)), sv);
        let s3 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i + 24)), sv);
        store_f32x16_to_bf16x16_rne(ys.add(i + 16), s2, s3);
        i += 32;
    }
    if i + 16 <= k {
        let s0 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i)), sv);
        let s1 = _mm256_add_ps(load_bf16x8_to_f32x8(xs.add(i + 8)), sv);
        store_f32x16_to_bf16x16_rne(ys.add(i), s0, s1);
        i += 16;
    }
    let s = scalar.to_f32();
    while i < k {
        *ys.add(i) = bf16::from_f32((*xs.add(i)).to_f32() + s);
        i += 1;
    }
}

pub struct CurrentCpu {}

impl Cpu for CurrentCpu {
    type Unit = __m256;
    type Array = [__m256; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    unsafe fn zero() -> Self::Unit {
        _mm256_setzero_ps()
    }

    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm256_set1_ps(v)
    }

    unsafe fn load(mem_addr: *const f32) -> Self::Unit {
        _mm256_loadu_ps(mem_addr)
    }

    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm256_add_ps(a, b)
    }

    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm256_add_ps(_mm256_mul_ps(b, c), a)
    }

    unsafe fn vec_store(mem_addr: *mut f32, a: Self::Unit) {
        _mm256_storeu_ps(mem_addr, a);
    }

    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        let mut offset = ARR >> 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        *y = hsum256_ps(x[0]);
    }
}

pub struct CurrentCpuF16 {}
impl CpuF16 for CurrentCpuF16 {
    type Unit = __m256;
    type Array = [__m256; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    unsafe fn zero() -> Self::Unit {
        _mm256_setzero_ps()
    }

    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm256_set1_ps(v)
    }

    #[cfg(target_feature = "f16c")]
    unsafe fn load(mem_addr: *const f16) -> Self::Unit {
        _mm256_cvtph_ps(_mm_loadu_si128(mem_addr as *const __m128i))
    }

    #[cfg(not(target_feature = "f16c"))]
    unsafe fn load(mem_addr: *const f16) -> Self::Unit {
        let mut tmp = [0.0f32; 8];
        for i in 0..8 {
            tmp[i] = (*mem_addr.add(i)).to_f32();
        }
        _mm256_loadu_ps(tmp.as_ptr())
    }

    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm256_add_ps(a, b)
    }

    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm256_add_ps(_mm256_mul_ps(b, c), a)
    }

    #[cfg(target_feature = "f16c")]
    unsafe fn vec_store(mem_addr: *mut f16, a: Self::Unit) {
        _mm_storeu_si128(mem_addr as *mut __m128i, _mm256_cvtps_ph::<0>(a))
    }

    #[cfg(not(target_feature = "f16c"))]
    unsafe fn vec_store(mem_addr: *mut f16, a: Self::Unit) {
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), a);
        for i in 0..8 {
            *mem_addr.add(i) = f16::from_f32(tmp[i]);
        }
    }

    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        let mut offset = ARR >> 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        *y = hsum256_ps(x[0]);
    }
}

pub struct CurrentCpuBF16 {}
impl CpuBF16 for CurrentCpuBF16 {
    type Unit = __m256;
    type Array = [__m256; ARR];

    const STEP: usize = STEP;
    const EPR: usize = EPR;
    const ARR: usize = ARR;

    unsafe fn zero() -> Self::Unit {
        _mm256_setzero_ps()
    }

    unsafe fn zero_array() -> Self::Array {
        [Self::zero(); ARR]
    }

    unsafe fn from_f32(v: f32) -> Self::Unit {
        _mm256_set1_ps(v)
    }

    unsafe fn load(mem_addr: *const bf16) -> Self::Unit {
        load_bf16x8_to_f32x8(mem_addr)
    }

    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm256_add_ps(a, b)
    }

    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm256_add_ps(_mm256_mul_ps(b, c), a)
    }

    unsafe fn vec_store(mem_addr: *mut bf16, a: Self::Unit) {
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), a);
        for i in 0..8 {
            *mem_addr.add(i) = bf16::from_f32(tmp[i]);
        }
    }

    unsafe fn vec_reduce(mut x: Self::Array, y: *mut f32) {
        let mut offset = ARR >> 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        offset >>= 1;
        for i in 0..offset {
            x[i] = _mm256_add_ps(x[i], x[offset + i]);
        }
        *y = hsum256_ps(x[0]);
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_dot_f32(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let f = super::features::get();
    // On x86_64 CPUs with AVX-512, 256-bit AVX2+FMA keeps peak turbo frequency for L1-resident
    // lengths while 512-bit AVX-512F+FMA saturates L2/L3 bandwidth for k >= 4096.
    if k >= 4096 && f.avx512f && f.fma {
        vec_dot_f32_avx512(a_row, b_row, c, k)
    } else if f.avx2 && f.fma {
        vec_dot_f32_avx2_fma(a_row, b_row, c, k)
    } else {
        super::scalar_vec_dot_f32(a_row, b_row, c, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_sum(row: *const f32, b: *mut f32, k: usize) {
    let f = super::features::get();
    if k >= 4096 && f.avx512f {
        vec_sum_avx512(row, b, k)
    } else if f.avx2 {
        vec_sum_avx2(row, b, k)
    } else {
        super::scalar_vec_sum(row, b, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_dot_f16(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.fma && f.f16c {
        vec_dot_f16_avx512_f16c(a_row, b_row, c, k)
    } else if f.avx2 && f.fma && f.f16c {
        vec_dot_f16_avx2_fma_f16c(a_row, b_row, c, k)
    } else if f.avx2 && f.fma {
        vec_dot_f16_avx2_fma(a_row, b_row, c, k)
    } else {
        super::scalar_vec_dot_f16(a_row, b_row, c, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_dot_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut f32, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.avx512bw && f.fma {
        vec_dot_bf16_avx512_bw_fma(a_row, b_row, c, k)
    } else if f.avx512f && f.fma {
        vec_dot_bf16_avx512_fma(a_row, b_row, c, k)
    } else if f.avx2 && f.fma {
        vec_dot_bf16_avx2_fma(a_row, b_row, c, k)
    } else {
        super::scalar_vec_dot_bf16(a_row, b_row, c, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_add_f16(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.f16c {
        vec_add_f16_avx512_f16c(a_row, b_row, c, k)
    } else if f.avx2 && f.f16c {
        vec_add_f16_avx2_f16c(a_row, b_row, c, k)
    } else {
        super::scalar_vec_add_f16(a_row, b_row, c, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_add_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.avx512bw && f.avx512vl && f.avx512bf16 {
        vec_add_bf16_avx512_bf16(a_row, b_row, c, k)
    } else if f.avx512f {
        vec_add_bf16_avx512(a_row, b_row, c, k)
    } else if f.avx2 {
        vec_add_bf16_avx2(a_row, b_row, c, k)
    } else {
        super::scalar_vec_add_bf16(a_row, b_row, c, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_scalar_add_f16(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.f16c {
        vec_scalar_add_f16_avx512_f16c(scalar, xs, ys, k)
    } else if f.avx2 && f.f16c {
        vec_scalar_add_f16_avx2_f16c(scalar, xs, ys, k)
    } else {
        super::scalar_vec_scalar_add_f16(scalar, xs, ys, k)
    }
}

#[inline(always)]
pub(crate) unsafe fn vec_scalar_add_bf16(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let f = super::features::get();
    if f.avx512f && f.avx512bw && f.avx512vl && f.avx512bf16 {
        vec_scalar_add_bf16_avx512_bf16(scalar, xs, ys, k)
    } else if f.avx512f {
        vec_scalar_add_bf16_avx512(scalar, xs, ys, k)
    } else if f.avx2 {
        vec_scalar_add_bf16_avx2(scalar, xs, ys, k)
    } else {
        super::scalar_vec_scalar_add_bf16(scalar, xs, ys, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_edge_case_f32s() -> Vec<f32> {
        let mut vals = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            1.0 + f32::from_bits(0x0000_8000), // tie -> round to even (1.0)
            1.0 + f32::from_bits(0x0000_8001), // above tie -> round up
            1.0 + f32::from_bits(0x0001_8000), // odd + tie -> round to even
            1.0 + f32::from_bits(0x0001_7FFF), // below tie -> round down
            f32::MIN_POSITIVE,
            f32::from_bits(0x0000_0001), // smallest subnormal
            f32::from_bits(0x0000_8000), // subnormal tie to 0
            f32::from_bits(0x0001_8000), // subnormal tie to even
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_0000), // canonical qNaN
            f32::from_bits(0x7F80_0001), // sNaN
            f32::from_bits(0x7FFF_FFFF), // max payload NaN
            f32::from_bits(0xFFC0_0000), // -qNaN
            f32::from_bits(0xFF80_0001), // -sNaN
        ];
        // Add a dense sweep across all exponents and rounding boundaries
        for exp in 0u32..=255 {
            for &mant in &[
                0u32, 1, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x17FFF, 0x18000, 0x7F_FFFF,
            ] {
                vals.push(f32::from_bits((exp << 23) | mant));
                vals.push(-f32::from_bits((exp << 23) | mant));
            }
        }
        // Pad to multiple of 16
        while vals.len() % 16 != 0 {
            vals.push(0.0);
        }
        vals
    }

    fn assert_bf16_match(got: bf16, expected: bf16, input: f32, label: &str) {
        if expected.is_nan() {
            assert!(
                got.is_nan(),
                "{label}: expected NaN for input 0x{:08x}, got {got:?} (0x{:04x})",
                input.to_bits(),
                got.to_bits()
            );
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{label}: mismatch for input 0x{:08x}: got {got:?} (0x{:04x}), expected {expected:?} (0x{:04x})",
                input.to_bits(),
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn bf16_rne_conversions_match_scalar_bit_for_bit() {
        let vals = bf16_edge_case_f32s();
        let f = super::super::features::get();

        if f.avx512f {
            unsafe {
                for (idx, chunk) in vals.chunks_exact(16).enumerate() {
                    let v = _mm512_loadu_ps(chunk.as_ptr());
                    let packed = cvt_f32x16_to_bf16x16_rne(v);
                    let mut out = [0u16; 16];
                    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, packed);
                    for (lane, &inp) in chunk.iter().enumerate() {
                        assert_bf16_match(
                            bf16::from_bits(out[lane]),
                            bf16::from_f32(inp),
                            inp,
                            &format!("avx512f chunk {idx} lane {lane}"),
                        );
                    }
                }
            }
        }

        if f.avx2 {
            unsafe {
                for (idx, chunk) in vals.chunks_exact(16).enumerate() {
                    let lo = _mm256_loadu_ps(chunk.as_ptr());
                    let hi = _mm256_loadu_ps(chunk.as_ptr().add(8));
                    let mut out = [bf16::ZERO; 16];
                    store_f32x16_to_bf16x16_rne(out.as_mut_ptr(), lo, hi);
                    for (lane, &inp) in chunk.iter().enumerate() {
                        assert_bf16_match(
                            out[lane],
                            bf16::from_f32(inp),
                            inp,
                            &format!("avx2 chunk {idx} lane {lane}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simd_kernels_match_scalar_across_lengths_and_paths() {
        let f = super::super::features::get();
        let lengths = [
            0usize,
            1,
            7,
            8,
            9,
            15,
            16,
            17,
            31,
            32,
            33,
            48,
            63,
            64,
            65,
            96,
            127,
            128,
            129,
            145,
            4096 + 19,
        ];

        for &k in &lengths {
            let a32: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
            let b32: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            let a16: Vec<f16> = a32.iter().map(|&x| f16::from_f32(x)).collect();
            let b16: Vec<f16> = b32.iter().map(|&x| f16::from_f32(x)).collect();
            let abf: Vec<bf16> = a32.iter().map(|&x| bf16::from_f32(x)).collect();
            let bbf: Vec<bf16> = b32.iter().map(|&x| bf16::from_f32(x)).collect();

            let ref_dot_f32: f32 = a32.iter().zip(&b32).map(|(x, y)| x * y).sum();
            let ref_sum_f32: f32 = a32.iter().sum();
            let ref_dot_f16: f32 = a16
                .iter()
                .zip(&b16)
                .map(|(x, y)| x.to_f32() * y.to_f32())
                .sum();
            let ref_dot_bf16: f32 = abf
                .iter()
                .zip(&bbf)
                .map(|(x, y)| x.to_f32() * y.to_f32())
                .sum();

            unsafe {
                if f.avx2 && f.fma {
                    let mut got = f32::NAN;
                    vec_dot_f32(a32.as_ptr(), b32.as_ptr(), &mut got, k);
                    assert!(
                        (got - ref_dot_f32).abs() <= 1e-3 * (1.0 + ref_dot_f32.abs()),
                        "vec_dot_f32 mismatch at k={k}: got {got}, expected {ref_dot_f32}"
                    );

                    let mut got = f32::NAN;
                    vec_dot_f16(a16.as_ptr(), b16.as_ptr(), &mut got, k);
                    assert!(
                        (got - ref_dot_f16).abs() <= 1e-2 * (1.0 + ref_dot_f16.abs()),
                        "vec_dot_f16 mismatch at k={k}: got {got}, expected {ref_dot_f16}"
                    );

                    let mut got = f32::NAN;
                    vec_dot_bf16(abf.as_ptr(), bbf.as_ptr(), &mut got, k);
                    assert!(
                        (got - ref_dot_bf16).abs() <= 1e-2 * (1.0 + ref_dot_bf16.abs()),
                        "vec_dot_bf16 mismatch at k={k}: got {got}, expected {ref_dot_bf16}"
                    );
                }

                if f.avx2 {
                    let mut got = f32::NAN;
                    vec_sum(a32.as_ptr(), &mut got, k);
                    assert!(
                        (got - ref_sum_f32).abs() <= 1e-3 * (1.0 + ref_sum_f32.abs()),
                        "vec_sum mismatch at k={k}: got {got}, expected {ref_sum_f32}"
                    );
                }

                if f.avx2 && f.f16c {
                    let mut out = vec![f16::ZERO; k];
                    vec_add_f16(a16.as_ptr(), b16.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = f16::from_f32(a16[i].to_f32() + b16[i].to_f32());
                        assert_eq!(out[i].to_bits(), exp.to_bits(), "vec_add_f16 k={k} i={i}");
                    }

                    let scalar = f16::from_f32(0.5);
                    let mut out = vec![f16::ZERO; k];
                    vec_scalar_add_f16(scalar, a16.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = f16::from_f32(a16[i].to_f32() + 0.5);
                        assert_eq!(
                            out[i].to_bits(),
                            exp.to_bits(),
                            "vec_scalar_add_f16 k={k} i={i}"
                        );
                    }
                }

                if f.avx2 {
                    let mut out = vec![bf16::ZERO; k];
                    vec_add_bf16(abf.as_ptr(), bbf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + bbf[i].to_f32());
                        assert_eq!(out[i].to_bits(), exp.to_bits(), "vec_add_bf16 k={k} i={i}");
                    }

                    let scalar = bf16::from_f32(0.5);
                    let mut out = vec![bf16::ZERO; k];
                    vec_scalar_add_bf16(scalar, abf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + 0.5);
                        assert_eq!(
                            out[i].to_bits(),
                            exp.to_bits(),
                            "vec_scalar_add_bf16 k={k} i={i}"
                        );
                    }
                }

                // Explicitly verify alternate BF16 paths (AVX-512F without BF16, AVX2, AVX-512BF16)
                let scalar = bf16::from_f32(0.5);
                if f.avx512f {
                    let mut got = f32::NAN;
                    vec_dot_bf16_avx512_fma(abf.as_ptr(), bbf.as_ptr(), &mut got, k);
                    assert!(
                        (got - ref_dot_bf16).abs() <= 1e-2 * (1.0 + ref_dot_bf16.abs()),
                        "vec_dot_bf16_avx512_fma mismatch at k={k}"
                    );

                    let mut out = vec![bf16::ZERO; k];
                    vec_add_bf16_avx512(abf.as_ptr(), bbf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + bbf[i].to_f32());
                        assert_eq!(out[i].to_bits(), exp.to_bits(), "vec_add_bf16_avx512");
                    }

                    let mut out = vec![bf16::ZERO; k];
                    vec_scalar_add_bf16_avx512(scalar, abf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + 0.5);
                        assert_eq!(
                            out[i].to_bits(),
                            exp.to_bits(),
                            "vec_scalar_add_bf16_avx512"
                        );
                    }
                }
                if f.avx2 && f.fma {
                    let mut got = f32::NAN;
                    vec_dot_f32_avx2_fma(a32.as_ptr(), b32.as_ptr(), &mut got, k);
                    assert!((got - ref_dot_f32).abs() <= 1e-3 * (1.0 + ref_dot_f32.abs()));

                    let mut got = f32::NAN;
                    vec_dot_bf16_avx2_fma(abf.as_ptr(), bbf.as_ptr(), &mut got, k);
                    assert!((got - ref_dot_bf16).abs() <= 1e-2 * (1.0 + ref_dot_bf16.abs()));
                }
                if f.avx2 {
                    let mut out = vec![bf16::ZERO; k];
                    vec_add_bf16_avx2(abf.as_ptr(), bbf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + bbf[i].to_f32());
                        assert_eq!(out[i].to_bits(), exp.to_bits(), "vec_add_bf16_avx2");
                    }

                    let mut out = vec![bf16::ZERO; k];
                    vec_scalar_add_bf16_avx2(scalar, abf.as_ptr(), out.as_mut_ptr(), k);
                    for i in 0..k {
                        let exp = bf16::from_f32(abf[i].to_f32() + 0.5);
                        assert_eq!(out[i].to_bits(), exp.to_bits(), "vec_scalar_add_bf16_avx2");
                    }
                }
            }
        }
    }
}
