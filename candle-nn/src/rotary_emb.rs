//! Rotary Embeddings
//!
use candle::{CpuStorage, DType, Layout, Result, Shape, Tensor, D};
use std::borrow::Cow;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct X86RopeFeatures {
    avx2: bool,
    f16c: bool,
    avx512f: bool,
    avx512bw: bool,
    avx512vl: bool,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn x86_rope_features() -> X86RopeFeatures {
    static FEATURES: std::sync::OnceLock<X86RopeFeatures> = std::sync::OnceLock::new();
    *FEATURES.get_or_init(|| X86RopeFeatures {
        avx2: std::is_x86_feature_detected!("avx2"),
        f16c: std::is_x86_feature_detected!("f16c"),
        avx512f: std::is_x86_feature_detected!("avx512f"),
        avx512bw: std::is_x86_feature_detected!("avx512bw"),
        avx512vl: std::is_x86_feature_detected!("avx512vl"),
    })
}

#[derive(Clone, Copy)]
enum RopeOrder {
    /// `(b, h, t, d)`
    Bhtd,
    /// `(b, t, h, d)`
    Bthd,
}

// ============================================================================
// Split-half (non-interleaved) SIMD row kernels: y1 = x1*c - x2*s, y2 = x1*s + x2*c
// ============================================================================

#[inline]
fn rope_split_row_scalar<T: candle::WithDType + num_traits::Float>(
    x1: &[T],
    x2: &[T],
    cos: &[T],
    sin: &[T],
    y1: &mut [T],
    y2: &mut [T],
) {
    let n = cos.len();
    debug_assert_eq!(x1.len(), n);
    debug_assert_eq!(x2.len(), n);
    debug_assert_eq!(sin.len(), n);
    debug_assert_eq!(y1.len(), n);
    debug_assert_eq!(y2.len(), n);
    for i in 0..n {
        let a = x1[i];
        let b = x2[i];
        let c = cos[i];
        let s = sin[i];
        y1[i] = a * c - b * s;
        y2[i] = a * s + b * c;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn rope_split_row_f32_avx512(
    x1: *const f32,
    x2: *const f32,
    cos: *const f32,
    sin: *const f32,
    y1: *mut f32,
    y2: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= n {
        let c0 = _mm512_loadu_ps(cos.add(i));
        let s0 = _mm512_loadu_ps(sin.add(i));
        let a0 = _mm512_loadu_ps(x1.add(i));
        let b0 = _mm512_loadu_ps(x2.add(i));
        let c1 = _mm512_loadu_ps(cos.add(i + 16));
        let s1 = _mm512_loadu_ps(sin.add(i + 16));
        let a1 = _mm512_loadu_ps(x1.add(i + 16));
        let b1 = _mm512_loadu_ps(x2.add(i + 16));

        let r10 = _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, s0));
        let r20 = _mm512_add_ps(_mm512_mul_ps(a0, s0), _mm512_mul_ps(b0, c0));
        let r11 = _mm512_sub_ps(_mm512_mul_ps(a1, c1), _mm512_mul_ps(b1, s1));
        let r21 = _mm512_add_ps(_mm512_mul_ps(a1, s1), _mm512_mul_ps(b1, c1));

        _mm512_storeu_ps(y1.add(i), r10);
        _mm512_storeu_ps(y2.add(i), r20);
        _mm512_storeu_ps(y1.add(i + 16), r11);
        _mm512_storeu_ps(y2.add(i + 16), r21);
        i += 32;
    }
    while i + 16 <= n {
        let c = _mm512_loadu_ps(cos.add(i));
        let s = _mm512_loadu_ps(sin.add(i));
        let a = _mm512_loadu_ps(x1.add(i));
        let b = _mm512_loadu_ps(x2.add(i));
        _mm512_storeu_ps(
            y1.add(i),
            _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s)),
        );
        _mm512_storeu_ps(
            y2.add(i),
            _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c)),
        );
        i += 16;
    }
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let c = _mm512_maskz_loadu_ps(mask, cos.add(i));
        let s = _mm512_maskz_loadu_ps(mask, sin.add(i));
        let a = _mm512_maskz_loadu_ps(mask, x1.add(i));
        let b = _mm512_maskz_loadu_ps(mask, x2.add(i));
        _mm512_mask_storeu_ps(
            y1.add(i),
            mask,
            _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s)),
        );
        _mm512_mask_storeu_ps(
            y2.add(i),
            mask,
            _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c)),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rope_split_row_f32_avx2(
    x1: *const f32,
    x2: *const f32,
    cos: *const f32,
    sin: *const f32,
    y1: *mut f32,
    y2: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let c = _mm256_loadu_ps(cos.add(i));
        let s = _mm256_loadu_ps(sin.add(i));
        let a = _mm256_loadu_ps(x1.add(i));
        let b = _mm256_loadu_ps(x2.add(i));
        _mm256_storeu_ps(
            y1.add(i),
            _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)),
        );
        _mm256_storeu_ps(
            y2.add(i),
            _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)),
        );
        i += 8;
    }
    while i < n {
        let a = *x1.add(i);
        let b = *x2.add(i);
        let c = *cos.add(i);
        let s = *sin.add(i);
        *y1.add(i) = a * c - b * s;
        *y2.add(i) = a * s + b * c;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn rope_split_row_f64_avx512(
    x1: *const f64,
    x2: *const f64,
    cos: *const f64,
    sin: *const f64,
    y1: *mut f64,
    y2: *mut f64,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let c = _mm512_loadu_pd(cos.add(i));
        let s = _mm512_loadu_pd(sin.add(i));
        let a = _mm512_loadu_pd(x1.add(i));
        let b = _mm512_loadu_pd(x2.add(i));
        _mm512_storeu_pd(
            y1.add(i),
            _mm512_sub_pd(_mm512_mul_pd(a, c), _mm512_mul_pd(b, s)),
        );
        _mm512_storeu_pd(
            y2.add(i),
            _mm512_add_pd(_mm512_mul_pd(a, s), _mm512_mul_pd(b, c)),
        );
        i += 8;
    }
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask8 = ((1u16 << rem) - 1) as __mmask8;
        let c = _mm512_maskz_loadu_pd(mask, cos.add(i));
        let s = _mm512_maskz_loadu_pd(mask, sin.add(i));
        let a = _mm512_maskz_loadu_pd(mask, x1.add(i));
        let b = _mm512_maskz_loadu_pd(mask, x2.add(i));
        _mm512_mask_storeu_pd(
            y1.add(i),
            mask,
            _mm512_sub_pd(_mm512_mul_pd(a, c), _mm512_mul_pd(b, s)),
        );
        _mm512_mask_storeu_pd(
            y2.add(i),
            mask,
            _mm512_add_pd(_mm512_mul_pd(a, s), _mm512_mul_pd(b, c)),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn rope_split_row_f16_avx512(
    x1: *const half::f16,
    x2: *const half::f16,
    cos: *const half::f16,
    sin: *const half::f16,
    y1: *mut half::f16,
    y2: *mut half::f16,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let c = _mm512_cvtph_ps(_mm256_loadu_si256(cos.add(i) as *const __m256i));
        let s = _mm512_cvtph_ps(_mm256_loadu_si256(sin.add(i) as *const __m256i));
        let a = _mm512_cvtph_ps(_mm256_loadu_si256(x1.add(i) as *const __m256i));
        let b = _mm512_cvtph_ps(_mm256_loadu_si256(x2.add(i) as *const __m256i));
        let r1 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
        let r2 = _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c));
        _mm256_storeu_si256(
            y1.add(i) as *mut __m256i,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r1),
        );
        _mm256_storeu_si256(
            y2.add(i) as *mut __m256i,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r2),
        );
        i += 16;
    }
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let c = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, cos.add(i) as *const i16));
        let s = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, sin.add(i) as *const i16));
        let a = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1.add(i) as *const i16));
        let b = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2.add(i) as *const i16));
        let r1 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
        let r2 = _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c));
        _mm256_mask_storeu_epi16(
            y1.add(i) as *mut i16,
            mask,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r1),
        );
        _mm256_mask_storeu_epi16(
            y2.add(i) as *mut i16,
            mask,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r2),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn rope_split_row_f16_avx2(
    x1: *const half::f16,
    x2: *const half::f16,
    cos: *const half::f16,
    sin: *const half::f16,
    y1: *mut half::f16,
    y2: *mut half::f16,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let c = _mm256_cvtph_ps(_mm_loadu_si128(cos.add(i) as *const __m128i));
        let s = _mm256_cvtph_ps(_mm_loadu_si128(sin.add(i) as *const __m128i));
        let a = _mm256_cvtph_ps(_mm_loadu_si128(x1.add(i) as *const __m128i));
        let b = _mm256_cvtph_ps(_mm_loadu_si128(x2.add(i) as *const __m128i));
        let r1 = _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s));
        let r2 = _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c));
        _mm_storeu_si128(
            y1.add(i) as *mut __m128i,
            _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r1),
        );
        _mm_storeu_si128(
            y2.add(i) as *mut __m128i,
            _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(r2),
        );
        i += 8;
    }
    while i < n {
        let a = (*x1.add(i)).to_f32();
        let b = (*x2.add(i)).to_f32();
        let c = (*cos.add(i)).to_f32();
        let s = (*sin.add(i)).to_f32();
        *y1.add(i) = half::f16::from_f32(a * c - b * s);
        *y2.add(i) = half::f16::from_f32(a * s + b * c);
        i += 1;
    }
}

/// Exact IEEE round-to-nearest-even conversion from 16 f32 lanes to 16 bf16 lanes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn cvt_f32x16_to_bf16x16_rne(v: std::arch::x86_64::__m512) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let bits = _mm512_castps_si512(v);
    let abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fff_ffff));
    let is_nan = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_set1_epi32(0x7f80_0000));
    let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(bits), _mm512_set1_epi32(1));
    let rounded = _mm512_add_epi32(_mm512_add_epi32(bits, _mm512_set1_epi32(0x7fff)), lsb);
    let nan_val = _mm512_or_si512(_mm512_srli_epi32::<16>(bits), _mm512_set1_epi32(0x0040));
    let merged = _mm512_mask_mov_epi32(rounded, is_nan, nan_val);
    _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(merged))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn rope_split_row_bf16_avx512(
    x1: *const half::bf16,
    x2: *const half::bf16,
    cos: *const half::bf16,
    sin: *const half::bf16,
    y1: *mut half::bf16,
    y2: *mut half::bf16,
    n: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn load_bf16x16(ptr: *const half::bf16) -> __m512 {
        let raw = _mm256_loadu_si256(ptr as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(raw)))
    }

    let mut i = 0usize;
    while i + 16 <= n {
        let c = load_bf16x16(cos.add(i));
        let s = load_bf16x16(sin.add(i));
        let a = load_bf16x16(x1.add(i));
        let b = load_bf16x16(x2.add(i));
        let r1 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
        let r2 = _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c));
        _mm256_storeu_si256(y1.add(i) as *mut __m256i, cvt_f32x16_to_bf16x16_rne(r1));
        _mm256_storeu_si256(y2.add(i) as *mut __m256i, cvt_f32x16_to_bf16x16_rne(r2));
        i += 16;
    }
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let c = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(mask, cos.add(i) as *const i16),
        )));
        let s = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(mask, sin.add(i) as *const i16),
        )));
        let a = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(mask, x1.add(i) as *const i16),
        )));
        let b = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(mask, x2.add(i) as *const i16),
        )));
        let r1 = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
        let r2 = _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c));
        _mm256_mask_storeu_epi16(y1.add(i) as *mut i16, mask, cvt_f32x16_to_bf16x16_rne(r1));
        _mm256_mask_storeu_epi16(y2.add(i) as *mut i16, mask, cvt_f32x16_to_bf16x16_rne(r2));
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cvt_f32x16_to_bf16x16_avx2_rne(
    lo_f: std::arch::x86_64::__m256,
    hi_f: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn to_u16_in_u32(v: __m256) -> __m256i {
        let bits = _mm256_castps_si256(v);
        let abs_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff_ffff));
        let is_nan = _mm256_cmpgt_epi32(abs_bits, _mm256_set1_epi32(0x7f80_0000));
        let lsb = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
        let rounded = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), lsb);
        let nan_val = _mm256_or_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(0x0040));
        let merged = _mm256_blendv_epi8(rounded, nan_val, is_nan);
        _mm256_srli_epi32::<16>(merged)
    }
    let packed = _mm256_packus_epi32(to_u16_in_u32(lo_f), to_u16_in_u32(hi_f));
    _mm256_permute4x64_epi64::<0xD8>(packed)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rope_split_row_bf16_avx2(
    x1: *const half::bf16,
    x2: *const half::bf16,
    cos: *const half::bf16,
    sin: *const half::bf16,
    y1: *mut half::bf16,
    y2: *mut half::bf16,
    n: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn load_bf16x8(ptr: *const half::bf16) -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(ptr as *const __m128i),
        )))
    }

    let mut i = 0usize;
    while i + 16 <= n {
        let c0 = load_bf16x8(cos.add(i));
        let s0 = load_bf16x8(sin.add(i));
        let a0 = load_bf16x8(x1.add(i));
        let b0 = load_bf16x8(x2.add(i));
        let c1 = load_bf16x8(cos.add(i + 8));
        let s1 = load_bf16x8(sin.add(i + 8));
        let a1 = load_bf16x8(x1.add(i + 8));
        let b1 = load_bf16x8(x2.add(i + 8));

        let r10 = _mm256_sub_ps(_mm256_mul_ps(a0, c0), _mm256_mul_ps(b0, s0));
        let r20 = _mm256_add_ps(_mm256_mul_ps(a0, s0), _mm256_mul_ps(b0, c0));
        let r11 = _mm256_sub_ps(_mm256_mul_ps(a1, c1), _mm256_mul_ps(b1, s1));
        let r21 = _mm256_add_ps(_mm256_mul_ps(a1, s1), _mm256_mul_ps(b1, c1));

        _mm256_storeu_si256(
            y1.add(i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_avx2_rne(r10, r11),
        );
        _mm256_storeu_si256(
            y2.add(i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_avx2_rne(r20, r21),
        );
        i += 16;
    }
    while i < n {
        let a = (*x1.add(i)).to_f32();
        let b = (*x2.add(i)).to_f32();
        let c = (*cos.add(i)).to_f32();
        let s = (*sin.add(i)).to_f32();
        *y1.add(i) = half::bf16::from_f32(a * c - b * s);
        *y2.add(i) = half::bf16::from_f32(a * s + b * c);
        i += 1;
    }
}

#[inline]
fn rope_split_row_f32(
    x1: *const f32,
    x2: *const f32,
    cos: *const f32,
    sin: *const f32,
    y1: *mut f32,
    y2: *mut f32,
    n: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = x86_rope_features();
        if f.avx512f && f.avx512vl {
            unsafe { rope_split_row_f32_avx512(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
        if f.avx2 {
            unsafe { rope_split_row_f32_avx2(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
    }
    let x1 = unsafe { std::slice::from_raw_parts(x1, n) };
    let x2 = unsafe { std::slice::from_raw_parts(x2, n) };
    let cos = unsafe { std::slice::from_raw_parts(cos, n) };
    let sin = unsafe { std::slice::from_raw_parts(sin, n) };
    let y1 = unsafe { std::slice::from_raw_parts_mut(y1, n) };
    let y2 = unsafe { std::slice::from_raw_parts_mut(y2, n) };
    rope_split_row_scalar(x1, x2, cos, sin, y1, y2);
}

#[inline]
fn rope_split_row_f64(
    x1: *const f64,
    x2: *const f64,
    cos: *const f64,
    sin: *const f64,
    y1: *mut f64,
    y2: *mut f64,
    n: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = x86_rope_features();
        if f.avx512f && f.avx512vl {
            unsafe { rope_split_row_f64_avx512(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
    }
    let x1 = unsafe { std::slice::from_raw_parts(x1, n) };
    let x2 = unsafe { std::slice::from_raw_parts(x2, n) };
    let cos = unsafe { std::slice::from_raw_parts(cos, n) };
    let sin = unsafe { std::slice::from_raw_parts(sin, n) };
    let y1 = unsafe { std::slice::from_raw_parts_mut(y1, n) };
    let y2 = unsafe { std::slice::from_raw_parts_mut(y2, n) };
    rope_split_row_scalar(x1, x2, cos, sin, y1, y2);
}

#[inline]
fn rope_split_row_f16(
    x1: *const half::f16,
    x2: *const half::f16,
    cos: *const half::f16,
    sin: *const half::f16,
    y1: *mut half::f16,
    y2: *mut half::f16,
    n: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = x86_rope_features();
        if f.avx512f && f.avx512bw && f.avx512vl && f.f16c {
            unsafe { rope_split_row_f16_avx512(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
        if f.avx2 && f.f16c {
            unsafe { rope_split_row_f16_avx2(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
    }
    for i in 0..n {
        unsafe {
            let a = (*x1.add(i)).to_f32();
            let b = (*x2.add(i)).to_f32();
            let c = (*cos.add(i)).to_f32();
            let s = (*sin.add(i)).to_f32();
            *y1.add(i) = half::f16::from_f32(a * c - b * s);
            *y2.add(i) = half::f16::from_f32(a * s + b * c);
        }
    }
}

#[inline]
fn rope_split_row_bf16(
    x1: *const half::bf16,
    x2: *const half::bf16,
    cos: *const half::bf16,
    sin: *const half::bf16,
    y1: *mut half::bf16,
    y2: *mut half::bf16,
    n: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let f = x86_rope_features();
        if f.avx512f && f.avx512bw && f.avx512vl {
            unsafe { rope_split_row_bf16_avx512(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
        if f.avx2 {
            unsafe { rope_split_row_bf16_avx2(x1, x2, cos, sin, y1, y2, n) };
            return;
        }
    }
    for i in 0..n {
        unsafe {
            let a = (*x1.add(i)).to_f32();
            let b = (*x2.add(i)).to_f32();
            let c = (*cos.add(i)).to_f32();
            let s = (*sin.add(i)).to_f32();
            *y1.add(i) = half::bf16::from_f32(a * c - b * s);
            *y2.add(i) = half::bf16::from_f32(a * s + b * c);
        }
    }
}

// ============================================================================
// Interleaved SIMD row kernels:
//   y[2k]   = x[2k] * c[k] - x[2k+1] * s[k]
//   y[2k+1] = x[2k] * s[k] + x[2k+1] * c[k]
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
unsafe fn rope_split_row_f32_avx512_inline(
    x1: *const f32,
    x2: *const f32,
    cos: *const f32,
    sin: *const f32,
    y1: *mut f32,
    y2: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 32 <= n {
        let c0 = _mm512_loadu_ps(cos.add(i));
        let s0 = _mm512_loadu_ps(sin.add(i));
        let a0 = _mm512_loadu_ps(x1.add(i));
        let b0 = _mm512_loadu_ps(x2.add(i));
        let c1 = _mm512_loadu_ps(cos.add(i + 16));
        let s1 = _mm512_loadu_ps(sin.add(i + 16));
        let a1 = _mm512_loadu_ps(x1.add(i + 16));
        let b1 = _mm512_loadu_ps(x2.add(i + 16));

        let r10 = _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, s0));
        let r20 = _mm512_add_ps(_mm512_mul_ps(a0, s0), _mm512_mul_ps(b0, c0));
        let r11 = _mm512_sub_ps(_mm512_mul_ps(a1, c1), _mm512_mul_ps(b1, s1));
        let r21 = _mm512_add_ps(_mm512_mul_ps(a1, s1), _mm512_mul_ps(b1, c1));

        _mm512_storeu_ps(y1.add(i), r10);
        _mm512_storeu_ps(y2.add(i), r20);
        _mm512_storeu_ps(y1.add(i + 16), r11);
        _mm512_storeu_ps(y2.add(i + 16), r21);
        i += 32;
    }
    while i + 16 <= n {
        let c = _mm512_loadu_ps(cos.add(i));
        let s = _mm512_loadu_ps(sin.add(i));
        let a = _mm512_loadu_ps(x1.add(i));
        let b = _mm512_loadu_ps(x2.add(i));
        _mm512_storeu_ps(
            y1.add(i),
            _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s)),
        );
        _mm512_storeu_ps(
            y2.add(i),
            _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c)),
        );
        i += 16;
    }
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let c = _mm512_maskz_loadu_ps(mask, cos.add(i));
        let s = _mm512_maskz_loadu_ps(mask, sin.add(i));
        let a = _mm512_maskz_loadu_ps(mask, x1.add(i));
        let b = _mm512_maskz_loadu_ps(mask, x2.add(i));
        _mm512_mask_storeu_ps(
            y1.add(i),
            mask,
            _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s)),
        );
        _mm512_mask_storeu_ps(
            y2.add(i),
            mask,
            _mm512_add_ps(_mm512_mul_ps(a, s), _mm512_mul_ps(b, c)),
        );
    }
}

/// Applies split-half RoPE to `n_heads` contiguous rows sharing the same `cos`/`sin` vector,
/// pinning `cos`/`sin` in ZMM registers for standard `head_dim` (`half_d = 64` or `32`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_split_heads_same_cs_f32_avx512(
    mut src: *const f32,
    src_row_stride: usize,
    mut dst: *mut f32,
    dst_row_stride: usize,
    cos: *const f32,
    sin: *const f32,
    n_heads: usize,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    if half_d == 64 {
        let c0 = _mm512_loadu_ps(cos);
        let c1 = _mm512_loadu_ps(cos.add(16));
        let c2 = _mm512_loadu_ps(cos.add(32));
        let c3 = _mm512_loadu_ps(cos.add(48));
        let s0 = _mm512_loadu_ps(sin);
        let s1 = _mm512_loadu_ps(sin.add(16));
        let s2 = _mm512_loadu_ps(sin.add(32));
        let s3 = _mm512_loadu_ps(sin.add(48));
        let mut h = 0usize;
        while h + 2 <= n_heads {
            let s_a = src;
            let d_a = dst;
            let s_b = src.add(src_row_stride);
            let d_b = dst.add(dst_row_stride);

            let a0 = _mm512_loadu_ps(s_a);
            let b0 = _mm512_loadu_ps(s_a.add(64));
            _mm512_storeu_ps(
                d_a,
                _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, s0)),
            );
            _mm512_storeu_ps(
                d_a.add(64),
                _mm512_add_ps(_mm512_mul_ps(a0, s0), _mm512_mul_ps(b0, c0)),
            );

            let a1 = _mm512_loadu_ps(s_a.add(16));
            let b1 = _mm512_loadu_ps(s_a.add(80));
            _mm512_storeu_ps(
                d_a.add(16),
                _mm512_sub_ps(_mm512_mul_ps(a1, c1), _mm512_mul_ps(b1, s1)),
            );
            _mm512_storeu_ps(
                d_a.add(80),
                _mm512_add_ps(_mm512_mul_ps(a1, s1), _mm512_mul_ps(b1, c1)),
            );

            let a2 = _mm512_loadu_ps(s_a.add(32));
            let b2 = _mm512_loadu_ps(s_a.add(96));
            _mm512_storeu_ps(
                d_a.add(32),
                _mm512_sub_ps(_mm512_mul_ps(a2, c2), _mm512_mul_ps(b2, s2)),
            );
            _mm512_storeu_ps(
                d_a.add(96),
                _mm512_add_ps(_mm512_mul_ps(a2, s2), _mm512_mul_ps(b2, c2)),
            );

            let a3 = _mm512_loadu_ps(s_a.add(48));
            let b3 = _mm512_loadu_ps(s_a.add(112));
            _mm512_storeu_ps(
                d_a.add(48),
                _mm512_sub_ps(_mm512_mul_ps(a3, c3), _mm512_mul_ps(b3, s3)),
            );
            _mm512_storeu_ps(
                d_a.add(112),
                _mm512_add_ps(_mm512_mul_ps(a3, s3), _mm512_mul_ps(b3, c3)),
            );

            let p0 = _mm512_loadu_ps(s_b);
            let q0 = _mm512_loadu_ps(s_b.add(64));
            _mm512_storeu_ps(
                d_b,
                _mm512_sub_ps(_mm512_mul_ps(p0, c0), _mm512_mul_ps(q0, s0)),
            );
            _mm512_storeu_ps(
                d_b.add(64),
                _mm512_add_ps(_mm512_mul_ps(p0, s0), _mm512_mul_ps(q0, c0)),
            );

            let p1 = _mm512_loadu_ps(s_b.add(16));
            let q1 = _mm512_loadu_ps(s_b.add(80));
            _mm512_storeu_ps(
                d_b.add(16),
                _mm512_sub_ps(_mm512_mul_ps(p1, c1), _mm512_mul_ps(q1, s1)),
            );
            _mm512_storeu_ps(
                d_b.add(80),
                _mm512_add_ps(_mm512_mul_ps(p1, s1), _mm512_mul_ps(q1, c1)),
            );

            let p2 = _mm512_loadu_ps(s_b.add(32));
            let q2 = _mm512_loadu_ps(s_b.add(96));
            _mm512_storeu_ps(
                d_b.add(32),
                _mm512_sub_ps(_mm512_mul_ps(p2, c2), _mm512_mul_ps(q2, s2)),
            );
            _mm512_storeu_ps(
                d_b.add(96),
                _mm512_add_ps(_mm512_mul_ps(p2, s2), _mm512_mul_ps(q2, c2)),
            );

            let p3 = _mm512_loadu_ps(s_b.add(48));
            let q3 = _mm512_loadu_ps(s_b.add(112));
            _mm512_storeu_ps(
                d_b.add(48),
                _mm512_sub_ps(_mm512_mul_ps(p3, c3), _mm512_mul_ps(q3, s3)),
            );
            _mm512_storeu_ps(
                d_b.add(112),
                _mm512_add_ps(_mm512_mul_ps(p3, s3), _mm512_mul_ps(q3, c3)),
            );

            src = src.add(2 * src_row_stride);
            dst = dst.add(2 * dst_row_stride);
            h += 2;
        }
        if h < n_heads {
            let a0 = _mm512_loadu_ps(src);
            let b0 = _mm512_loadu_ps(src.add(64));
            _mm512_storeu_ps(
                dst,
                _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, s0)),
            );
            _mm512_storeu_ps(
                dst.add(64),
                _mm512_add_ps(_mm512_mul_ps(a0, s0), _mm512_mul_ps(b0, c0)),
            );

            let a1 = _mm512_loadu_ps(src.add(16));
            let b1 = _mm512_loadu_ps(src.add(80));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_sub_ps(_mm512_mul_ps(a1, c1), _mm512_mul_ps(b1, s1)),
            );
            _mm512_storeu_ps(
                dst.add(80),
                _mm512_add_ps(_mm512_mul_ps(a1, s1), _mm512_mul_ps(b1, c1)),
            );

            let a2 = _mm512_loadu_ps(src.add(32));
            let b2 = _mm512_loadu_ps(src.add(96));
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_sub_ps(_mm512_mul_ps(a2, c2), _mm512_mul_ps(b2, s2)),
            );
            _mm512_storeu_ps(
                dst.add(96),
                _mm512_add_ps(_mm512_mul_ps(a2, s2), _mm512_mul_ps(b2, c2)),
            );

            let a3 = _mm512_loadu_ps(src.add(48));
            let b3 = _mm512_loadu_ps(src.add(112));
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_sub_ps(_mm512_mul_ps(a3, c3), _mm512_mul_ps(b3, s3)),
            );
            _mm512_storeu_ps(
                dst.add(112),
                _mm512_add_ps(_mm512_mul_ps(a3, s3), _mm512_mul_ps(b3, c3)),
            );
        }
        return;
    }
    if half_d == 32 {
        let c0 = _mm512_loadu_ps(cos);
        let c1 = _mm512_loadu_ps(cos.add(16));
        let s0 = _mm512_loadu_ps(sin);
        let s1 = _mm512_loadu_ps(sin.add(16));
        for _ in 0..n_heads {
            let a0 = _mm512_loadu_ps(src);
            let b0 = _mm512_loadu_ps(src.add(32));
            _mm512_storeu_ps(
                dst,
                _mm512_sub_ps(_mm512_mul_ps(a0, c0), _mm512_mul_ps(b0, s0)),
            );
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_add_ps(_mm512_mul_ps(a0, s0), _mm512_mul_ps(b0, c0)),
            );

            let a1 = _mm512_loadu_ps(src.add(16));
            let b1 = _mm512_loadu_ps(src.add(48));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_sub_ps(_mm512_mul_ps(a1, c1), _mm512_mul_ps(b1, s1)),
            );
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_add_ps(_mm512_mul_ps(a1, s1), _mm512_mul_ps(b1, c1)),
            );

            src = src.add(src_row_stride);
            dst = dst.add(dst_row_stride);
        }
        return;
    }
    for _ in 0..n_heads {
        rope_split_row_f32_avx512_inline(
            src,
            src.add(half_d),
            cos,
            sin,
            dst,
            dst.add(half_d),
            half_d,
        );
        src = src.add(src_row_stride);
        dst = dst.add(dst_row_stride);
    }
}

/// Applies interleaved RoPE to `n_heads` rows sharing the same `cos`/`sin` vector, pinning
/// duplicated `cos`/`sin` in ZMM registers for `half_d = 64` / `32` and hoisting `dup_idx` once.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_interleaved_heads_same_cs_f32_avx512(
    mut src: *const f32,
    src_row_stride: usize,
    mut dst: *mut f32,
    dst_row_stride: usize,
    cos: *const f32,
    sin: *const f32,
    n_heads: usize,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let odd_mask: __mmask16 = 0xAAAA;
    let dup_idx = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
        _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
    );
    #[inline(always)]
    unsafe fn step_m512(x: __m512, c: __m512, s: __m512, odd_mask: __mmask16) -> __m512 {
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        _mm512_mask_add_ps(_mm512_sub_ps(t1, t2), odd_mask, t1, t2)
    }

    if half_d == 64 {
        let c0 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos));
        let c1 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(8)));
        let c2 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(16)));
        let c3 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(24)));
        let c4 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(32)));
        let c5 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(40)));
        let c6 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(48)));
        let c7 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(56)));
        let s0 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin));
        let s1 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(8)));
        let s2 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(16)));
        let s3 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(24)));
        let s4 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(32)));
        let s5 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(40)));
        let s6 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(48)));
        let s7 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(56)));
        for _ in 0..n_heads {
            _mm512_storeu_ps(dst, step_m512(_mm512_loadu_ps(src), c0, s0, odd_mask));
            _mm512_storeu_ps(
                dst.add(16),
                step_m512(_mm512_loadu_ps(src.add(16)), c1, s1, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(32),
                step_m512(_mm512_loadu_ps(src.add(32)), c2, s2, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(48),
                step_m512(_mm512_loadu_ps(src.add(48)), c3, s3, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(64),
                step_m512(_mm512_loadu_ps(src.add(64)), c4, s4, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(80),
                step_m512(_mm512_loadu_ps(src.add(80)), c5, s5, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(96),
                step_m512(_mm512_loadu_ps(src.add(96)), c6, s6, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(112),
                step_m512(_mm512_loadu_ps(src.add(112)), c7, s7, odd_mask),
            );
            src = src.add(src_row_stride);
            dst = dst.add(dst_row_stride);
        }
        return;
    }
    if half_d == 32 {
        let c0 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos));
        let c1 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(8)));
        let c2 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(16)));
        let c3 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(24)));
        let s0 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin));
        let s1 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(8)));
        let s2 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(16)));
        let s3 = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(24)));
        for _ in 0..n_heads {
            _mm512_storeu_ps(dst, step_m512(_mm512_loadu_ps(src), c0, s0, odd_mask));
            _mm512_storeu_ps(
                dst.add(16),
                step_m512(_mm512_loadu_ps(src.add(16)), c1, s1, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(32),
                step_m512(_mm512_loadu_ps(src.add(32)), c2, s2, odd_mask),
            );
            _mm512_storeu_ps(
                dst.add(48),
                step_m512(_mm512_loadu_ps(src.add(48)), c3, s3, odd_mask),
            );
            src = src.add(src_row_stride);
            dst = dst.add(dst_row_stride);
        }
        return;
    }
    for _ in 0..n_heads {
        rope_interleaved_row_f32_avx512(src, cos, sin, dst, half_d);
        src = src.add(src_row_stride);
        dst = dst.add(dst_row_stride);
    }
}

/// Whole-chunk BHTD AVX-512 kernels to hoist ISA checks and avoid per-row `vzeroupper`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn rope_bhtd_chunk_f32_avx512(
    interleaved: bool,
    src_p: *const f32,
    cos_p: *const f32,
    sin_p: *const f32,
    mut dst_p: *mut f32,
    row_start: usize,
    row_end: usize,
    t: usize,
    h: usize,
    d: usize,
    cs_batch_stride: usize,
) {
    let half_d = d / 2;
    let mut row = row_start;
    while row < row_end {
        let bh_i = row / t;
        let t_start = row % t;
        let t_end = (row_end - bh_i * t).min(t);
        let b_i = bh_i / h;
        let src_base = src_p.add(bh_i * t * d);
        let cos_base = cos_p.add(b_i * cs_batch_stride);
        let sin_base = sin_p.add(b_i * cs_batch_stride);
        for ti in t_start..t_end {
            let s_row = src_base.add(ti * d);
            let c_row = cos_base.add(ti * half_d);
            let s_row_sin = sin_base.add(ti * half_d);
            if interleaved {
                rope_interleaved_row_f32_avx512(s_row, c_row, s_row_sin, dst_p, half_d);
            } else {
                rope_split_row_f32_avx512_inline(
                    s_row,
                    s_row.add(half_d),
                    c_row,
                    s_row_sin,
                    dst_p,
                    dst_p.add(half_d),
                    half_d,
                );
            }
            dst_p = dst_p.add(d);
        }
        row = bh_i * t + t_end;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn rope_interleaved_row_f32_avx512(
    src: *const f32,
    cos: *const f32,
    sin: *const f32,
    dst: *mut f32,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let odd_mask: __mmask16 = 0xAAAA;
    let dup_idx = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
        _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
    );
    let mut i = 0usize;
    while i + 8 <= half_d {
        let c = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(cos.add(i)));
        let s = _mm512_permutexvar_ps(dup_idx, _mm512_loadu_ps(sin.add(i)));
        let x = _mm512_loadu_ps(src.add(2 * i));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm512_storeu_ps(dst.add(2 * i), res);
        i += 8;
    }
    let rem = half_d - i;
    if rem > 0 {
        let c_mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let x_mask: __mmask16 = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let c = _mm512_permutexvar_ps(dup_idx, _mm512_maskz_loadu_ps(c_mask, cos.add(i)));
        let s = _mm512_permutexvar_ps(dup_idx, _mm512_maskz_loadu_ps(c_mask, sin.add(i)));
        let x = _mm512_maskz_loadu_ps(x_mask, src.add(2 * i));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm512_mask_storeu_ps(dst.add(2 * i), x_mask, res);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rope_interleaved_row_f32_avx2(
    src: *const f32,
    cos: *const f32,
    sin: *const f32,
    dst: *mut f32,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= half_d {
        let c_lo = _mm_permute_ps::<0x50>(_mm_loadu_ps(cos.add(i)));
        let c_hi = _mm_permute_ps::<0x50>(_mm_loadu_ps(cos.add(i + 2)));
        let c = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c_lo), c_hi);
        let s_lo = _mm_permute_ps::<0x50>(_mm_loadu_ps(sin.add(i)));
        let s_hi = _mm_permute_ps::<0x50>(_mm_loadu_ps(sin.add(i + 2)));
        let s = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(s_lo), s_hi);
        let x = _mm256_loadu_ps(src.add(2 * i));
        let x_swap = _mm256_permute_ps::<0xB1>(x);
        let t1 = _mm256_mul_ps(x, c);
        let t2 = _mm256_mul_ps(x_swap, s);
        let res = _mm256_blend_ps::<0xAA>(_mm256_sub_ps(t1, t2), _mm256_add_ps(t1, t2));
        _mm256_storeu_ps(dst.add(2 * i), res);
        i += 4;
    }
    while i < half_d {
        let x0 = *src.add(2 * i);
        let x1 = *src.add(2 * i + 1);
        let c = *cos.add(i);
        let s = *sin.add(i);
        *dst.add(2 * i) = x0 * c - x1 * s;
        *dst.add(2 * i + 1) = x0 * s + x1 * c;
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn rope_interleaved_row_f64_avx512(
    src: *const f64,
    cos: *const f64,
    sin: *const f64,
    dst: *mut f64,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let odd_mask: __mmask8 = 0xAA;
    let dup_idx = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_setr_epi64x(0, 0, 1, 1)),
        _mm256_setr_epi64x(2, 2, 3, 3),
    );
    let mut i = 0usize;
    while i + 4 <= half_d {
        let c = _mm512_permutexvar_pd(dup_idx, _mm512_loadu_pd(cos.add(i)));
        let s = _mm512_permutexvar_pd(dup_idx, _mm512_loadu_pd(sin.add(i)));
        let x = _mm512_loadu_pd(src.add(2 * i));
        let x_swap = _mm512_permutex_pd::<0xB1>(x);
        let t1 = _mm512_mul_pd(x, c);
        let t2 = _mm512_mul_pd(x_swap, s);
        let diff = _mm512_sub_pd(t1, t2);
        let res = _mm512_mask_add_pd(diff, odd_mask, t1, t2);
        _mm512_storeu_pd(dst.add(2 * i), res);
        i += 4;
    }
    let rem = half_d - i;
    if rem > 0 {
        let c_mask: __mmask8 = ((1u16 << rem) - 1) as __mmask8;
        let x_mask: __mmask8 = ((1u16 << (2 * rem)) - 1) as __mmask8;
        let c = _mm512_permutexvar_pd(dup_idx, _mm512_maskz_loadu_pd(c_mask, cos.add(i)));
        let s = _mm512_permutexvar_pd(dup_idx, _mm512_maskz_loadu_pd(c_mask, sin.add(i)));
        let x = _mm512_maskz_loadu_pd(x_mask, src.add(2 * i));
        let x_swap = _mm512_permutex_pd::<0xB1>(x);
        let t1 = _mm512_mul_pd(x, c);
        let t2 = _mm512_mul_pd(x_swap, s);
        let diff = _mm512_sub_pd(t1, t2);
        let res = _mm512_mask_add_pd(diff, odd_mask, t1, t2);
        _mm512_mask_storeu_pd(dst.add(2 * i), x_mask, res);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,f16c")]
unsafe fn rope_interleaved_row_f16_avx512(
    src: *const half::f16,
    cos: *const half::f16,
    sin: *const half::f16,
    dst: *mut half::f16,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let odd_mask: __mmask16 = 0xAAAA;
    let dup_idx = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
        _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
    );
    let mut i = 0usize;
    while i + 8 <= half_d {
        let c = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_cvtph_ps(_mm256_loadu_si256(cos.add(i) as *const __m256i)),
        );
        let s = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_cvtph_ps(_mm256_loadu_si256(sin.add(i) as *const __m256i)),
        );
        let x = _mm512_cvtph_ps(_mm256_loadu_si256(src.add(2 * i) as *const __m256i));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm256_storeu_si256(
            dst.add(2 * i) as *mut __m256i,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(res),
        );
        i += 8;
    }
    let rem = half_d - i;
    if rem > 0 {
        let c_mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let x_mask: __mmask16 = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let c = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(c_mask, cos.add(i) as *const i16)),
        );
        let s = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(c_mask, sin.add(i) as *const i16)),
        );
        let x = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(
            x_mask,
            src.add(2 * i) as *const i16,
        ));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm256_mask_storeu_epi16(
            dst.add(2 * i) as *mut i16,
            x_mask,
            _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(res),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn rope_interleaved_row_f16_avx2(
    src: *const half::f16,
    cos: *const half::f16,
    sin: *const half::f16,
    dst: *mut half::f16,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 4 <= half_d {
        let c_lo =
            _mm_permute_ps::<0x50>(_mm_cvtph_ps(_mm_loadl_epi64(cos.add(i) as *const __m128i)));
        let c_hi = _mm_permute_ps::<0x50>(_mm_cvtph_ps(_mm_loadl_epi64(
            cos.add(i + 2) as *const __m128i
        )));
        let c = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c_lo), c_hi);
        let s_lo =
            _mm_permute_ps::<0x50>(_mm_cvtph_ps(_mm_loadl_epi64(sin.add(i) as *const __m128i)));
        let s_hi = _mm_permute_ps::<0x50>(_mm_cvtph_ps(_mm_loadl_epi64(
            sin.add(i + 2) as *const __m128i
        )));
        let s = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(s_lo), s_hi);
        let x = _mm256_cvtph_ps(_mm_loadu_si128(src.add(2 * i) as *const __m128i));
        let x_swap = _mm256_permute_ps::<0xB1>(x);
        let t1 = _mm256_mul_ps(x, c);
        let t2 = _mm256_mul_ps(x_swap, s);
        let res = _mm256_blend_ps::<0xAA>(_mm256_sub_ps(t1, t2), _mm256_add_ps(t1, t2));
        _mm_storeu_si128(
            dst.add(2 * i) as *mut __m128i,
            _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(res),
        );
        i += 4;
    }
    while i < half_d {
        let x0 = (*src.add(2 * i)).to_f32();
        let x1 = (*src.add(2 * i + 1)).to_f32();
        let c = (*cos.add(i)).to_f32();
        let s = (*sin.add(i)).to_f32();
        *dst.add(2 * i) = half::f16::from_f32(x0 * c - x1 * s);
        *dst.add(2 * i + 1) = half::f16::from_f32(x0 * s + x1 * c);
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn rope_interleaved_row_bf16_avx512(
    src: *const half::bf16,
    cos: *const half::bf16,
    sin: *const half::bf16,
    dst: *mut half::bf16,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn load_bf16x16(ptr: *const half::bf16) -> __m512 {
        let raw = _mm256_loadu_si256(ptr as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(raw)))
    }

    let odd_mask: __mmask16 = 0xAAAA;
    let dup_idx = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)),
        _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
    );
    let mut i = 0usize;
    while i + 8 <= half_d {
        let c = _mm512_permutexvar_ps(dup_idx, load_bf16x16(cos.add(i)));
        let s = _mm512_permutexvar_ps(dup_idx, load_bf16x16(sin.add(i)));
        let x = load_bf16x16(src.add(2 * i));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm256_storeu_si256(
            dst.add(2 * i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_rne(res),
        );
        i += 8;
    }
    let rem = half_d - i;
    if rem > 0 {
        let c_mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        let x_mask: __mmask16 = ((1u32 << (2 * rem)) - 1) as __mmask16;
        let c = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_maskz_loadu_epi16(c_mask, cos.add(i) as *const i16),
            ))),
        );
        let s = _mm512_permutexvar_ps(
            dup_idx,
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm256_maskz_loadu_epi16(c_mask, sin.add(i) as *const i16),
            ))),
        );
        let x = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_maskz_loadu_epi16(x_mask, src.add(2 * i) as *const i16),
        )));
        let x_swap = _mm512_permute_ps::<0xB1>(x);
        let t1 = _mm512_mul_ps(x, c);
        let t2 = _mm512_mul_ps(x_swap, s);
        let diff = _mm512_sub_ps(t1, t2);
        let res = _mm512_mask_add_ps(diff, odd_mask, t1, t2);
        _mm256_mask_storeu_epi16(
            dst.add(2 * i) as *mut i16,
            x_mask,
            cvt_f32x16_to_bf16x16_rne(res),
        );
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rope_interleaved_row_bf16_avx2(
    src: *const half::bf16,
    cos: *const half::bf16,
    sin: *const half::bf16,
    dst: *mut half::bf16,
    half_d: usize,
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn load_bf16x8(ptr: *const half::bf16) -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(ptr as *const __m128i),
        )))
    }
    #[inline(always)]
    unsafe fn load_bf16x4_dup(ptr: *const half::bf16) -> __m128 {
        let v = _mm_castsi128_ps(_mm_slli_epi32::<16>(_mm_cvtepu16_epi32(_mm_loadl_epi64(
            ptr as *const __m128i,
        ))));
        _mm_permute_ps::<0x50>(v)
    }

    let mut i = 0usize;
    while i + 8 <= half_d {
        let c0 = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(load_bf16x4_dup(cos.add(i))),
            load_bf16x4_dup(cos.add(i + 2)),
        );
        let s0 = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(load_bf16x4_dup(sin.add(i))),
            load_bf16x4_dup(sin.add(i + 2)),
        );
        let x0 = load_bf16x8(src.add(2 * i));
        let x0_swap = _mm256_permute_ps::<0xB1>(x0);
        let t10 = _mm256_mul_ps(x0, c0);
        let t20 = _mm256_mul_ps(x0_swap, s0);
        let r0 = _mm256_blend_ps::<0xAA>(_mm256_sub_ps(t10, t20), _mm256_add_ps(t10, t20));

        let c1 = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(load_bf16x4_dup(cos.add(i + 4))),
            load_bf16x4_dup(cos.add(i + 6)),
        );
        let s1 = _mm256_insertf128_ps::<1>(
            _mm256_castps128_ps256(load_bf16x4_dup(sin.add(i + 4))),
            load_bf16x4_dup(sin.add(i + 6)),
        );
        let x1 = load_bf16x8(src.add(2 * (i + 4)));
        let x1_swap = _mm256_permute_ps::<0xB1>(x1);
        let t11 = _mm256_mul_ps(x1, c1);
        let t21 = _mm256_mul_ps(x1_swap, s1);
        let r1 = _mm256_blend_ps::<0xAA>(_mm256_sub_ps(t11, t21), _mm256_add_ps(t11, t21));

        _mm256_storeu_si256(
            dst.add(2 * i) as *mut __m256i,
            cvt_f32x16_to_bf16x16_avx2_rne(r0, r1),
        );
        i += 8;
    }
    while i < half_d {
        let x0 = (*src.add(2 * i)).to_f32();
        let x1 = (*src.add(2 * i + 1)).to_f32();
        let c = (*cos.add(i)).to_f32();
        let s = (*sin.add(i)).to_f32();
        *dst.add(2 * i) = half::bf16::from_f32(x0 * c - x1 * s);
        *dst.add(2 * i + 1) = half::bf16::from_f32(x0 * s + x1 * c);
        i += 1;
    }
}

trait RopeElem: candle::WithDType + num_traits::Float {
    unsafe fn apply_split_row(
        x1: *const Self,
        x2: *const Self,
        cos: *const Self,
        sin: *const Self,
        y1: *mut Self,
        y2: *mut Self,
        n: usize,
    );

    unsafe fn apply_interleaved_row(
        src: *const Self,
        cos: *const Self,
        sin: *const Self,
        dst: *mut Self,
        half_d: usize,
    );
}

impl RopeElem for f32 {
    #[inline(always)]
    unsafe fn apply_split_row(
        x1: *const Self,
        x2: *const Self,
        cos: *const Self,
        sin: *const Self,
        y1: *mut Self,
        y2: *mut Self,
        n: usize,
    ) {
        rope_split_row_f32(x1, x2, cos, sin, y1, y2, n);
    }

    #[inline(always)]
    unsafe fn apply_interleaved_row(
        src: *const Self,
        cos: *const Self,
        sin: *const Self,
        dst: *mut Self,
        half_d: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let f = x86_rope_features();
            if f.avx512f && f.avx512vl {
                rope_interleaved_row_f32_avx512(src, cos, sin, dst, half_d);
                return;
            }
            if f.avx2 {
                rope_interleaved_row_f32_avx2(src, cos, sin, dst, half_d);
                return;
            }
        }
        for i in 0..half_d {
            let x0 = *src.add(2 * i);
            let x1 = *src.add(2 * i + 1);
            let c = *cos.add(i);
            let s = *sin.add(i);
            *dst.add(2 * i) = x0 * c - x1 * s;
            *dst.add(2 * i + 1) = x0 * s + x1 * c;
        }
    }
}

impl RopeElem for f64 {
    #[inline(always)]
    unsafe fn apply_split_row(
        x1: *const Self,
        x2: *const Self,
        cos: *const Self,
        sin: *const Self,
        y1: *mut Self,
        y2: *mut Self,
        n: usize,
    ) {
        rope_split_row_f64(x1, x2, cos, sin, y1, y2, n);
    }

    #[inline(always)]
    unsafe fn apply_interleaved_row(
        src: *const Self,
        cos: *const Self,
        sin: *const Self,
        dst: *mut Self,
        half_d: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let f = x86_rope_features();
            if f.avx512f && f.avx512vl {
                rope_interleaved_row_f64_avx512(src, cos, sin, dst, half_d);
                return;
            }
        }
        for i in 0..half_d {
            let x0 = *src.add(2 * i);
            let x1 = *src.add(2 * i + 1);
            let c = *cos.add(i);
            let s = *sin.add(i);
            *dst.add(2 * i) = x0 * c - x1 * s;
            *dst.add(2 * i + 1) = x0 * s + x1 * c;
        }
    }
}

impl RopeElem for half::f16 {
    #[inline(always)]
    unsafe fn apply_split_row(
        x1: *const Self,
        x2: *const Self,
        cos: *const Self,
        sin: *const Self,
        y1: *mut Self,
        y2: *mut Self,
        n: usize,
    ) {
        rope_split_row_f16(x1, x2, cos, sin, y1, y2, n);
    }

    #[inline(always)]
    unsafe fn apply_interleaved_row(
        src: *const Self,
        cos: *const Self,
        sin: *const Self,
        dst: *mut Self,
        half_d: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let f = x86_rope_features();
            if f.avx512f && f.avx512bw && f.avx512vl && f.f16c {
                rope_interleaved_row_f16_avx512(src, cos, sin, dst, half_d);
                return;
            }
            if f.avx2 && f.f16c {
                rope_interleaved_row_f16_avx2(src, cos, sin, dst, half_d);
                return;
            }
        }
        for i in 0..half_d {
            let x0 = (*src.add(2 * i)).to_f32();
            let x1 = (*src.add(2 * i + 1)).to_f32();
            let c = (*cos.add(i)).to_f32();
            let s = (*sin.add(i)).to_f32();
            *dst.add(2 * i) = half::f16::from_f32(x0 * c - x1 * s);
            *dst.add(2 * i + 1) = half::f16::from_f32(x0 * s + x1 * c);
        }
    }
}

impl RopeElem for half::bf16 {
    #[inline(always)]
    unsafe fn apply_split_row(
        x1: *const Self,
        x2: *const Self,
        cos: *const Self,
        sin: *const Self,
        y1: *mut Self,
        y2: *mut Self,
        n: usize,
    ) {
        rope_split_row_bf16(x1, x2, cos, sin, y1, y2, n);
    }

    #[inline(always)]
    unsafe fn apply_interleaved_row(
        src: *const Self,
        cos: *const Self,
        sin: *const Self,
        dst: *mut Self,
        half_d: usize,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let f = x86_rope_features();
            if f.avx512f && f.avx512bw && f.avx512vl {
                rope_interleaved_row_bf16_avx512(src, cos, sin, dst, half_d);
                return;
            }
            if f.avx2 {
                rope_interleaved_row_bf16_avx2(src, cos, sin, dst, half_d);
                return;
            }
        }
        for i in 0..half_d {
            let x0 = (*src.add(2 * i)).to_f32();
            let x1 = (*src.add(2 * i + 1)).to_f32();
            let c = (*cos.add(i)).to_f32();
            let s = (*sin.add(i)).to_f32();
            *dst.add(2 * i) = half::bf16::from_f32(x0 * c - x1 * s);
            *dst.add(2 * i + 1) = half::bf16::from_f32(x0 * s + x1 * c);
        }
    }
}

fn par_split_rows_mut<T: Send>(
    slice: &mut [T],
    row_elems: usize,
    min_chunk_bytes: usize,
    f: impl Fn(usize, usize, &mut [T]) + Send + Sync,
) {
    let min_chunk_elems =
        (min_chunk_bytes / (row_elems * std::mem::size_of::<T>())).max(1) * row_elems;
    fn recurse<T: Send>(
        slice: &mut [T],
        elem_offset: usize,
        row_elems: usize,
        min_chunk_elems: usize,
        f: &(impl Fn(usize, usize, &mut [T]) + Send + Sync),
    ) {
        let rows = slice.len() / row_elems;
        let min_rows = (min_chunk_elems / row_elems).max(1);
        if rows <= min_rows * 2 {
            f(
                elem_offset / row_elems,
                elem_offset / row_elems + rows,
                slice,
            );
            return;
        }
        let mid_rows = rows / 2;
        let mid = mid_rows * row_elems;
        let (left, right) = slice.split_at_mut(mid);
        rayon::join(
            || recurse(left, elem_offset, row_elems, min_chunk_elems, f),
            || recurse(right, elem_offset + mid, row_elems, min_chunk_elems, f),
        );
    }
    recurse(slice, 0, row_elems, min_chunk_elems, &f);
}

fn alloc_uninit_vec<T: Copy>(len: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(len);
    // SAFETY: Callers unconditionally initialize all `len` elements before reading or returning `v`.
    #[allow(clippy::uninit_vec)]
    unsafe {
        v.set_len(len);
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn rope_cpu_forward<T: RopeElem>(
    order: RopeOrder,
    interleaved: bool,
    src: &[T],
    l_src: &Layout,
    cos: &[T],
    l_cos: &Layout,
    sin: &[T],
    l_sin: &Layout,
) -> Result<(CpuStorage, Shape)> {
    let dims = l_src.shape().dims();
    if dims.len() != 4 {
        candle::bail!("expected 4D input for rope, got {:?}", dims);
    }
    let (d0, d1, d2, d) = (dims[0], dims[1], dims[2], dims[3]);
    if !d.is_multiple_of(2) {
        candle::bail!("head_dim must be even in rope, got {d}");
    }
    let src_strides = l_src.stride();
    if d > 1 && src_strides[3] != 1 {
        candle::bail!("input src last dimension must be contiguous for rope");
    }
    let cos = match l_cos.contiguous_offsets() {
        None => candle::bail!("input cos has to be contiguous"),
        Some((o1, o2)) => &cos[o1..o2],
    };
    let sin = match l_sin.contiguous_offsets() {
        None => candle::bail!("input sin has to be contiguous"),
        Some((o1, o2)) => &sin[o1..o2],
    };
    let unbatched_rope = l_cos.dims().len() == 3 && l_sin.dims().len() == 3;
    let half_d = d / 2;
    let el_count = d0 * d1 * d2 * d;
    if el_count == 0 {
        return Ok((T::to_cpu_storage_owned(Vec::new()), Shape::from_dims(dims)));
    }

    let src = &src[l_src.start_offset()..];
    let mut dst: Vec<T> = alloc_uninit_vec(el_count);

    let (s0, s1, s2) = (src_strides[0], src_strides[1], src_strides[2]);

    // Multi-core binary splitting (rayon::join) avoids 96-core pool stampedes on medium working sets
    // while saturating L3/DRAM bandwidth once output exceeds L2 capacity (>=2 MiB, >=512 KiB/leaf).
    const PAR_MIN_BYTES: usize = 2 * 1024 * 1024;
    const MIN_CHUNK_BYTES: usize = 512 * 1024;
    let total_bytes = el_count * std::mem::size_of::<T>();
    let use_par = total_bytes >= PAR_MIN_BYTES;

    // Hoist AVX-512 f32 whole-chunk dispatch check once per op (eliminates per-row OnceLock & vzeroupper).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let is_f32 = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>();
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let is_f32 = false;

    match order {
        RopeOrder::Bhtd => {
            let (b, h, t) = (d0, d1, d2);
            let bh = b * h;
            let cs_batch_stride = if unbatched_rope { t * half_d } else { 0 };

            // Special fast path: contiguous decode (t == 1) with 2D cos/sin reuses one cos/sin vector across all heads.
            if t == 1 && !unbatched_rope && l_src.is_contiguous() {
                let n_rows = bh;
                let run_range = |row_start: usize, row_end: usize, dst_base: *mut T| unsafe {
                    let src_p = src.as_ptr();
                    let c_p = cos.as_ptr();
                    let s_p = sin.as_ptr();
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_f32 && x86_rope_features().avx512f && x86_rope_features().avx512vl {
                        let count = row_end - row_start;
                        let s_f32 = src_p.add(row_start * d) as *const f32;
                        let d_f32 = dst_base as *mut f32;
                        if interleaved {
                            rope_interleaved_heads_same_cs_f32_avx512(
                                s_f32,
                                d,
                                d_f32,
                                d,
                                c_p as *const f32,
                                s_p as *const f32,
                                count,
                                half_d,
                            );
                        } else {
                            rope_split_heads_same_cs_f32_avx512(
                                s_f32,
                                d,
                                d_f32,
                                d,
                                c_p as *const f32,
                                s_p as *const f32,
                                count,
                                half_d,
                            );
                        }
                        return;
                    }
                    for row in row_start..row_end {
                        let s_row = src_p.add(row * d);
                        let d_row = dst_base.add(row * d);
                        if interleaved {
                            T::apply_interleaved_row(s_row, c_p, s_p, d_row, half_d);
                        } else {
                            T::apply_split_row(
                                s_row,
                                s_row.add(half_d),
                                c_p,
                                s_p,
                                d_row,
                                d_row.add(half_d),
                                half_d,
                            );
                        }
                    }
                };
                if use_par && n_rows >= 2 {
                    par_split_rows_mut(&mut dst, d, MIN_CHUNK_BYTES, |start, end, chunk| {
                        run_range(start, end, chunk.as_mut_ptr());
                    });
                } else {
                    run_range(0, n_rows, dst.as_mut_ptr());
                }
            } else if t == 1 {
                // Contiguous or strided decode (t == 1), possibly 3D batched cos/sin.
                let run_bh = |bh_start: usize, bh_end: usize, dst_base: *mut T| unsafe {
                    let src_p = src.as_ptr();
                    let cos_p = cos.as_ptr();
                    let sin_p = sin.as_ptr();
                    for bh_i in bh_start..bh_end {
                        let b_i = bh_i / h;
                        let h_i = bh_i % h;
                        let s_row = src_p.add(b_i * s0 + h_i * s1);
                        let c_row = cos_p.add(b_i * cs_batch_stride);
                        let s_row_sin = sin_p.add(b_i * cs_batch_stride);
                        let d_row = dst_base.add((bh_i - bh_start) * d);
                        if interleaved {
                            T::apply_interleaved_row(s_row, c_row, s_row_sin, d_row, half_d);
                        } else {
                            T::apply_split_row(
                                s_row,
                                s_row.add(half_d),
                                c_row,
                                s_row_sin,
                                d_row,
                                d_row.add(half_d),
                                half_d,
                            );
                        }
                    }
                };
                if use_par && bh >= 2 {
                    par_split_rows_mut(&mut dst, d, MIN_CHUNK_BYTES, |start, end, chunk| {
                        run_bh(start, end, chunk.as_mut_ptr());
                    });
                } else {
                    run_bh(0, bh, dst.as_mut_ptr());
                }
            } else if l_src.is_contiguous() {
                // Contiguous prefill (B, H, T, D): parallelize across (bh, t) blocks to keep both src and dst sequential.
                let total_rows = bh * t;
                let run_rows = |row_start: usize, row_end: usize, dst_base: *mut T| unsafe {
                    let src_p = src.as_ptr();
                    let cos_p = cos.as_ptr();
                    let sin_p = sin.as_ptr();
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    if is_f32 && x86_rope_features().avx512f && x86_rope_features().avx512vl {
                        rope_bhtd_chunk_f32_avx512(
                            interleaved,
                            src_p as *const f32,
                            cos_p as *const f32,
                            sin_p as *const f32,
                            dst_base as *mut f32,
                            row_start,
                            row_end,
                            t,
                            h,
                            d,
                            cs_batch_stride,
                        );
                        return;
                    }
                    let mut row = row_start;
                    while row < row_end {
                        let bh_i = row / t;
                        let t_start = row % t;
                        let t_end = (row_end - bh_i * t).min(t);
                        let b_i = bh_i / h;
                        let src_base = src_p.add(bh_i * t * d);
                        let cos_base = cos_p.add(b_i * cs_batch_stride);
                        let sin_base = sin_p.add(b_i * cs_batch_stride);
                        for ti in t_start..t_end {
                            let s_row = src_base.add(ti * d);
                            let d_row = dst_base.add((row - row_start + (ti - t_start)) * d);
                            let c_row = cos_base.add(ti * half_d);
                            let s_row_sin = sin_base.add(ti * half_d);
                            if interleaved {
                                T::apply_interleaved_row(s_row, c_row, s_row_sin, d_row, half_d);
                            } else {
                                T::apply_split_row(
                                    s_row,
                                    s_row.add(half_d),
                                    c_row,
                                    s_row_sin,
                                    d_row,
                                    d_row.add(half_d),
                                    half_d,
                                );
                            }
                        }
                        row = bh_i * t + t_end;
                    }
                };
                if use_par && total_rows >= 2 {
                    par_split_rows_mut(&mut dst, d, MIN_CHUNK_BYTES, |start, end, chunk| {
                        run_rows(start, end, chunk.as_mut_ptr());
                    });
                } else {
                    run_rows(0, total_rows, dst.as_mut_ptr());
                }
            } else {
                // Strided (B, H, T, D) such as transposed (B, T, H, D).transpose(1, 2):
                // Output is contiguous (B, H, T, D), so partition across (bh, t) rows.
                let total_rows = bh * t;
                let run_rows = |row_start: usize, row_end: usize, dst_base: *mut T| unsafe {
                    let src_p = src.as_ptr();
                    let cos_p = cos.as_ptr();
                    let sin_p = sin.as_ptr();
                    let mut row = row_start;
                    while row < row_end {
                        let bh_i = row / t;
                        let t_start = row % t;
                        let t_end = (row_end - bh_i * t).min(t);
                        let b_i = bh_i / h;
                        let h_i = bh_i % h;
                        let src_bh = src_p.add(b_i * s0 + h_i * s1);
                        let cos_base = cos_p.add(b_i * cs_batch_stride);
                        let sin_base = sin_p.add(b_i * cs_batch_stride);
                        for (dst_off, ti) in (row - row_start..).zip(t_start..t_end) {
                            let s_row = src_bh.add(ti * s2);
                            let d_row = dst_base.add(dst_off * d);
                            let c_row = cos_base.add(ti * half_d);
                            let s_row_sin = sin_base.add(ti * half_d);
                            if interleaved {
                                T::apply_interleaved_row(s_row, c_row, s_row_sin, d_row, half_d);
                            } else {
                                T::apply_split_row(
                                    s_row,
                                    s_row.add(half_d),
                                    c_row,
                                    s_row_sin,
                                    d_row,
                                    d_row.add(half_d),
                                    half_d,
                                );
                            }
                        }
                        row = bh_i * t + t_end;
                    }
                };
                if use_par && total_rows >= 2 {
                    par_split_rows_mut(&mut dst, d, MIN_CHUNK_BYTES, |start, end, chunk| {
                        run_rows(start, end, chunk.as_mut_ptr());
                    });
                } else {
                    run_rows(0, total_rows, dst.as_mut_ptr());
                }
            }
        }
        RopeOrder::Bthd => {
            // (B, T, H, D): parallelize over (b, t) even when B == 1, iterating heads inner so
            // cos/sin are loaded into L1/ZMM once per token and both src and dst stream sequentially.
            let (b, t, h) = (d0, d1, d2);
            let bt = b * t;
            let cs_batch_stride = if unbatched_rope { t * half_d } else { 0 };
            let run_bt = |bt_start: usize, bt_end: usize, dst_base: *mut T| unsafe {
                let src_p = src.as_ptr();
                let cos_p = cos.as_ptr();
                let sin_p = sin.as_ptr();
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if is_f32 && x86_rope_features().avx512f && x86_rope_features().avx512vl {
                    for bt_i in bt_start..bt_end {
                        let b_i = bt_i / t;
                        let ti = bt_i % t;
                        let src_bt = src_p.add(b_i * s0 + ti * s1) as *const f32;
                        let c_row = cos_p.add(b_i * cs_batch_stride + ti * half_d) as *const f32;
                        let s_row_sin =
                            sin_p.add(b_i * cs_batch_stride + ti * half_d) as *const f32;
                        let d_bt = dst_base.add((bt_i - bt_start) * h * d) as *mut f32;
                        rope_split_heads_same_cs_f32_avx512(
                            src_bt, s2, d_bt, d, c_row, s_row_sin, h, half_d,
                        );
                    }
                    return;
                }
                for bt_i in bt_start..bt_end {
                    let b_i = bt_i / t;
                    let ti = bt_i % t;
                    let src_bt = src_p.add(b_i * s0 + ti * s1);
                    let c_row = cos_p.add(b_i * cs_batch_stride + ti * half_d);
                    let s_row_sin = sin_p.add(b_i * cs_batch_stride + ti * half_d);
                    let d_bt = dst_base.add((bt_i - bt_start) * h * d);
                    for hi in 0..h {
                        let s_row = src_bt.add(hi * s2);
                        let d_row = d_bt.add(hi * d);
                        if interleaved {
                            T::apply_interleaved_row(s_row, c_row, s_row_sin, d_row, half_d);
                        } else {
                            T::apply_split_row(
                                s_row,
                                s_row.add(half_d),
                                c_row,
                                s_row_sin,
                                d_row,
                                d_row.add(half_d),
                                half_d,
                            );
                        }
                    }
                }
            };
            if use_par && bt >= 2 {
                par_split_rows_mut(&mut dst, h * d, MIN_CHUNK_BYTES, |start, end, chunk| {
                    run_bt(start, end, chunk.as_mut_ptr());
                });
            } else {
                run_bt(0, bt, dst.as_mut_ptr());
            }
        }
    }

    Ok((T::to_cpu_storage_owned(dst), Shape::from_dims(dims)))
}

fn check_rope_input_contiguity(
    xs: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    n_embd: usize,
) -> Result<()> {
    if !xs.device().is_cpu() && !xs.is_contiguous() {
        candle::bail!("xs has to be contiguous in rope")
    }
    if xs.device().is_cpu() && n_embd > 1 && xs.stride()[3] != 1 {
        candle::bail!("xs last dimension has to be contiguous in rope")
    }
    if !cos.is_contiguous() {
        candle::bail!("cos has to be contiguous in rope")
    }
    if !sin.is_contiguous() {
        candle::bail!("sin has to be contiguous in rope")
    }
    Ok(())
}

fn can_use_fused_rope_slow(x: &Tensor, cos: &Tensor, sin: &Tensor) -> bool {
    if !matches!(
        x.dtype(),
        DType::F32 | DType::F64 | DType::F16 | DType::BF16
    ) {
        return false;
    }
    if cos.dtype() != x.dtype() || sin.dtype() != x.dtype() {
        return false;
    }
    let Ok((b_sz, _n_head, seq_len, n_embd)) = x.dims4() else {
        return false;
    };
    if n_embd > 1 && x.stride()[3] != 1 {
        return false;
    }
    let Ok((cos_seq_len, cos_n_embd)) = rope_check_cs(cos, b_sz) else {
        return false;
    };
    let Ok((sin_seq_len, sin_n_embd)) = rope_check_cs(sin, b_sz) else {
        return false;
    };
    cos_n_embd * 2 == n_embd
        && sin_n_embd * 2 == n_embd
        && seq_len <= cos_seq_len
        && seq_len <= sin_seq_len
        && x.device().same_device(cos.device())
        && x.device().same_device(sin.device())
}

fn ensure_contiguous_cs<'a>(t: &'a Tensor) -> Result<Cow<'a, Tensor>> {
    if t.is_contiguous() {
        Ok(Cow::Borrowed(t))
    } else {
        Ok(Cow::Owned(t.contiguous()?))
    }
}

/// Interleaved variant of rotary embeddings.
/// The x0 and x1 value are interleaved on the n_embd (= head_dim) dimension.
/// The resulting y0 and y1 are also interleaved with:
///   y0 = x0*cos - x1*sin
///   y1 = x0*sin + x1*cos
#[derive(Debug, Clone)]
struct RotaryEmbI;

impl candle::CustomOp3 for RotaryEmbI {
    fn name(&self) -> &'static str {
        "rotary-emb-int"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, true, s1, l1, s2, l2, s3, l3)
            }
            (F16(s1), F16(s2), F16(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, true, s1, l1, s2, l2, s3, l3)
            }
            (F32(s1), F32(s2), F32(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, true, s1, l1, s2, l2, s3, l3)
            }
            (F64(s1), F64(s2), F64(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, true, s1, l1, s2, l2, s3, l3)
            }
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, WrapErr};
        use candle::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => candle::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => candle::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => candle::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope_i"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            candle::builder_arg!(builder, (b * h) as u32, (t * d) as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use candle::backend::BackendStorage;
        use candle::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &candle::MetalStorage,
        l_src: &Layout,
        cos: &candle::MetalStorage,
        l_cos: &Layout,
        sin: &candle::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope_i");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            candle::bail!(
                "dtype mismatch in rope-i {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            candle::DType::F32 => "rope_i_f32",
            candle::DType::F16 => "rope_i_f16",
            candle::DType::BF16 => "rope_i_bf16",
            dtype => candle::bail!("rope-i is not implemented for {dtype:?}"),
        };
        let (b, h, t, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope_i")
            .build()?;
        candle_metal_kernels::call_rope_i(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b * h,
            t * d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let out = candle::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
    }
}

fn rope_check_cs(cs: &Tensor, b_sz: usize) -> Result<(usize, usize)> {
    match *cs.dims() {
        [t, d] => Ok((t, d)),
        [b, t, d] => {
            if b != b_sz {
                candle::bail!("inconsistent batch size in rope {b_sz} {cs:?}",)
            }
            Ok((t, d))
        }
        _ => candle::bail!("cos/sin has to be 2D or 3D in rope {b_sz} {cs:?}"),
    }
}

pub fn rope_i(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, _n_head, seq_len, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        candle::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    check_rope_input_contiguity(xs, cos, sin, n_embd)?;
    xs.apply_op3_no_bwd(cos, sin, &RotaryEmbI)
}

pub fn rope_i_slow(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    if can_use_fused_rope_slow(x, cos, sin) {
        let cos = ensure_contiguous_cs(cos)?;
        let sin = ensure_contiguous_cs(sin)?;
        return x.apply_op3_no_bwd(cos.as_ref(), sin.as_ref(), &RotaryEmbI);
    }
    let (b_sz, n_head, seq_len, n_embd) = x.dims4()?;
    let cos = cos
        .narrow(0, 0, seq_len)?
        .reshape((seq_len, n_embd / 2, 1))?;
    let sin = sin
        .narrow(0, 0, seq_len)?
        .reshape((seq_len, n_embd / 2, 1))?;
    let cos = cos.broadcast_as((b_sz, 1, seq_len, n_embd / 2, 1))?;
    let sin = sin.broadcast_as((b_sz, 1, seq_len, n_embd / 2, 1))?;
    let x = x.reshape((b_sz, n_head, seq_len, n_embd / 2, 2))?;
    let x0 = x.narrow(D::Minus1, 0, 1)?;
    let x1 = x.narrow(D::Minus1, 1, 1)?;
    let y0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    let y1 = (x0.broadcast_mul(&sin)? + x1.broadcast_mul(&cos)?)?;
    let rope = Tensor::cat(&[y0, y1], D::Minus1)?;
    let rope = rope.flatten_from(D::Minus2)?;
    Ok(rope)
}

/// Contiguous variant of rope embeddings.
#[derive(Debug, Clone)]
struct RotaryEmb;

impl candle::CustomOp3 for RotaryEmb {
    fn name(&self) -> &'static str {
        "rotary-emb"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, false, s1, l1, s2, l2, s3, l3)
            }
            (F16(s1), F16(s2), F16(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, false, s1, l1, s2, l2, s3, l3)
            }
            (F32(s1), F32(s2), F32(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, false, s1, l1, s2, l2, s3, l3)
            }
            (F64(s1), F64(s2), F64(s3)) => {
                rope_cpu_forward(RopeOrder::Bhtd, false, s1, l1, s2, l2, s3, l3)
            }
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, WrapErr};
        use candle::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => candle::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => candle::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => candle::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, h, t, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            candle::builder_arg!(builder, (b * h) as u32, (t * d) as u32, d as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use candle::backend::BackendStorage;
        use candle::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &candle::MetalStorage,
        l_src: &Layout,
        cos: &candle::MetalStorage,
        l_cos: &Layout,
        sin: &candle::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            candle::bail!(
                "dtype mismatch in rope {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            candle::DType::F32 => "rope_f32",
            candle::DType::F16 => "rope_f16",
            candle::DType::BF16 => "rope_bf16",
            dtype => candle::bail!("rope is not implemented for {dtype:?}"),
        };
        let (b, h, t, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope")
            .build()?;
        candle_metal_kernels::call_rope(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b * h,
            t * d,
            d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let out = candle::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
    }
}

pub fn rope(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, _n_head, seq_len, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        candle::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    check_rope_input_contiguity(xs, cos, sin, n_embd)?;
    xs.apply_op3_no_bwd(cos, sin, &RotaryEmb)
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let xs1 = xs.narrow(D::Minus1, 0, last_dim / 2)?;
    let xs2 = xs.narrow(D::Minus1, last_dim / 2, last_dim - last_dim / 2)?;
    Tensor::cat(&[&xs2.neg()?, &xs1], D::Minus1)
}

pub fn rope_slow(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    if can_use_fused_rope_slow(x, cos, sin) {
        let cos = ensure_contiguous_cs(cos)?;
        let sin = ensure_contiguous_cs(sin)?;
        return x.apply_op3_no_bwd(cos.as_ref(), sin.as_ref(), &RotaryEmb);
    }
    let (_b_sz, _h, seq_len, _n_embd) = x.dims4()?;
    let cos = Tensor::cat(&[cos, cos], D::Minus1)?;
    let sin = Tensor::cat(&[sin, sin], D::Minus1)?;
    let cos = cos.narrow(0, 0, seq_len)?;
    let sin = sin.narrow(0, 0, seq_len)?;
    let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
    let sin = sin.unsqueeze(0)?.unsqueeze(0)?;
    x.broadcast_mul(&cos)? + rotate_half(x)?.broadcast_mul(&sin)?
}

/// T (seqlen)/H (num-heads)/D (head-dim) contiguous variant of rope embeddings.
#[derive(Debug, Clone)]
struct RotaryEmbThd;

impl candle::CustomOp3 for RotaryEmbThd {
    fn name(&self) -> &'static str {
        "rotary-emb"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle::backend::BackendStorage;
        use CpuStorage::{BF16, F16, F32, F64};
        match (s1, s2, s3) {
            (BF16(s1), BF16(s2), BF16(s3)) => {
                rope_cpu_forward(RopeOrder::Bthd, false, s1, l1, s2, l2, s3, l3)
            }
            (F16(s1), F16(s2), F16(s3)) => {
                rope_cpu_forward(RopeOrder::Bthd, false, s1, l1, s2, l2, s3, l3)
            }
            (F32(s1), F32(s2), F32(s3)) => {
                rope_cpu_forward(RopeOrder::Bthd, false, s1, l1, s2, l2, s3, l3)
            }
            (F64(s1), F64(s2), F64(s3)) => {
                rope_cpu_forward(RopeOrder::Bthd, false, s1, l1, s2, l2, s3, l3)
            }
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle::CudaStorage,
        l1: &Layout,
        s2: &candle::CudaStorage,
        l2: &Layout,
        s3: &candle::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle::CudaStorage, Shape)> {
        use candle::cuda_backend::cudarc::driver::{
            CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg,
        };
        use candle::cuda_backend::{kernel_name, kernels, WrapErr};
        use candle::{CudaDevice, WithDType};

        fn inner<T: DeviceRepr + WithDType>(
            src: &CudaSlice<T>,
            l_src: &Layout,
            cos: &CudaSlice<T>,
            l_cos: &Layout,
            sin: &CudaSlice<T>,
            l_sin: &Layout,
            dev: &CudaDevice,
        ) -> Result<CudaSlice<T>> {
            let src = match l_src.contiguous_offsets() {
                None => candle::bail!("src input has to be contiguous"),
                Some((o1, o2)) => src.slice(o1..o2),
            };
            let cos = match l_cos.contiguous_offsets() {
                None => candle::bail!("cos input has to be contiguous"),
                Some((o1, o2)) => cos.slice(o1..o2),
            };
            let sin = match l_sin.contiguous_offsets() {
                None => candle::bail!("sin input has to be contiguous"),
                Some((o1, o2)) => sin.slice(o1..o2),
            };
            let (b, t, h, d) = l_src.shape().dims4()?;
            let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
                (h * t * d) as u32
            } else {
                0u32
            };
            let el = b * h * t * d;
            let cfg = LaunchConfig::for_num_elems((el / 2) as u32);
            let func = dev.get_or_load_func(&kernel_name::<T>("rope_thd"), &kernels::REDUCE)?;
            // SAFETY: Set later by running the kernel.
            let dst = unsafe { dev.alloc::<T>(el)? };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&cos);
            builder.arg(&sin);
            builder.arg(&dst);
            candle::builder_arg!(builder, b as u32, t as u32, h as u32, d as u32, stride_b);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            Ok(dst)
        }

        use candle::backend::BackendStorage;
        use candle::cuda_backend::CudaStorageSlice::{BF16, F16, F32, F64};
        let dev = s1.device();
        let slice = match (&s1.slice, &s2.slice, &s3.slice) {
            (BF16(s1), BF16(s2), BF16(s3)) => BF16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F16(s1), F16(s2), F16(s3)) => F16(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F32(s1), F32(s2), F32(s3)) => F32(inner(s1, l1, s2, l2, s3, l3, dev)?),
            (F64(s1), F64(s2), F64(s3)) => F64(inner(s1, l1, s2, l2, s3, l3, dev)?),
            _ => candle::bail!(
                "unsupported dtype for rope {:?} {:?} {:?}",
                s1.dtype(),
                s2.dtype(),
                s3.dtype()
            ),
        };
        let dst = candle::cuda_backend::CudaStorage {
            slice,
            device: dev.clone(),
        };
        Ok((dst, l1.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        src: &candle::MetalStorage,
        l_src: &Layout,
        cos: &candle::MetalStorage,
        l_cos: &Layout,
        sin: &candle::MetalStorage,
        l_sin: &Layout,
    ) -> Result<(candle::MetalStorage, Shape)> {
        use candle::backend::BackendStorage;
        let device = src.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("rope_thd");
        let kernels = device.kernels();
        if cos.dtype() != src.dtype() || sin.dtype() != src.dtype() {
            candle::bail!(
                "dtype mismatch in rope {:?} {:?} {:?}",
                src.dtype(),
                cos.dtype(),
                sin.dtype()
            )
        }
        let name = match src.dtype() {
            candle::DType::F32 => "rope_thd_f32",
            candle::DType::F16 => "rope_thd_f16",
            candle::DType::BF16 => "rope_thd_bf16",
            dtype => candle::bail!("rope_thd is not implemented for {dtype:?}"),
        };
        let (b, t, h, d) = l_src.shape().dims4()?;
        let stride_b = if l_cos.dims().len() == 3 && l_sin.dims().len() == 3 {
            h * t * d
        } else {
            0usize
        };
        let el = b * h * t * d;
        let output = device
            .new_buffer_builder()
            .with_size_for(el, src.dtype())
            .with_label("rope_thd")
            .build()?;
        candle_metal_kernels::call_rope_thd(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            b,
            t,
            h,
            d,
            stride_b,
            src.buffer(),
            l_src.start_offset() * src.dtype().size_in_bytes(),
            cos.buffer(),
            l_cos.start_offset() * cos.dtype().size_in_bytes(),
            sin.buffer(),
            l_sin.start_offset() * sin.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle::Error::wrap)?;
        let out = candle::MetalStorage::new(output, device.clone(), el, src.dtype());
        Ok((out, l_src.shape().clone()))
    }
}

pub fn rope_thd(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b_sz, seq_len, _n_head, n_embd) = xs.dims4()?;
    let (cos_seq_len, cos_n_embd) = rope_check_cs(cos, b_sz)?;
    let (sin_seq_len, sin_n_embd) = rope_check_cs(sin, b_sz)?;
    if cos_n_embd * 2 != n_embd
        || sin_n_embd * 2 != n_embd
        || seq_len > cos_seq_len
        || seq_len > sin_seq_len
    {
        candle::bail!(
            "inconsistent last dim size in rope {:?} {:?} {:?}",
            xs.shape(),
            cos.shape(),
            sin.shape()
        )
    }
    check_rope_input_contiguity(xs, cos, sin, n_embd)?;
    xs.apply_op3_no_bwd(cos, sin, &RotaryEmbThd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    #[allow(clippy::too_many_arguments)]
    fn ref_rope_i_f64(
        x: &[f64],
        cos: &[f64],
        sin: &[f64],
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        batched_cs: bool,
    ) -> Vec<f64> {
        let mut dst = vec![0.0f64; b * h * t * d];
        let half = d / 2;
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let base = ((bi * h + hi) * t + ti) * d;
                    let cs_base = if batched_cs {
                        (bi * t + ti) * half
                    } else {
                        ti * half
                    };
                    for k in 0..half {
                        let x0 = x[base + 2 * k];
                        let x1 = x[base + 2 * k + 1];
                        let c = cos[cs_base + k];
                        let s = sin[cs_base + k];
                        dst[base + 2 * k] = x0 * c - x1 * s;
                        dst[base + 2 * k + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
        dst
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_rope_split_f64(
        x: &[f64],
        cos: &[f64],
        sin: &[f64],
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        thd: bool,
        batched_cs: bool,
    ) -> Vec<f64> {
        let mut dst = vec![0.0f64; b * h * t * d];
        let half = d / 2;
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let in_base = ((bi * h + hi) * t + ti) * d;
                    let out_base = if thd {
                        ((bi * t + ti) * h + hi) * d
                    } else {
                        in_base
                    };
                    let cs_base = if batched_cs {
                        (bi * t + ti) * half
                    } else {
                        ti * half
                    };
                    for k in 0..half {
                        let x1 = x[in_base + k];
                        let x2 = x[in_base + k + half];
                        let c = cos[cs_base + k];
                        let s = sin[cs_base + k];
                        dst[out_base + k] = x1 * c - x2 * s;
                        dst[out_base + k + half] = x1 * s + x2 * c;
                    }
                }
            }
        }
        dst
    }

    #[test]
    fn test_rope_all_variants_and_head_dims_f32() -> Result<()> {
        let dev = Device::Cpu;
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_f32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        // Cover non-SIMD tails, exact 8/16/32 boundaries, and large parallel paths.
        let shapes = [
            (1, 1, 1, 2),
            (2, 3, 5, 6),
            (2, 4, 7, 16),
            (2, 3, 9, 30),
            (1, 32, 1, 128),
            (1, 8, 33, 62),
            (1, 16, 128, 96),
            (2, 8, 64, 128),
        ];

        for &(b, h, t, d) in &shapes {
            for batched_cs in [false, true] {
                let x_vec: Vec<f32> = (0..b * h * t * d).map(|_| next_f32()).collect();
                let cos_vec: Vec<f32> = (0..if batched_cs {
                    b * t * (d / 2)
                } else {
                    t * (d / 2)
                })
                    .map(|_| next_f32())
                    .collect();
                let sin_vec: Vec<f32> = (0..cos_vec.len()).map(|_| next_f32()).collect();

                let x = Tensor::from_vec(x_vec.clone(), (b, h, t, d), &dev)?;
                let cos = if batched_cs {
                    Tensor::from_vec(cos_vec.clone(), (b, t, d / 2), &dev)?
                } else {
                    Tensor::from_vec(cos_vec.clone(), (t, d / 2), &dev)?
                };
                let sin = if batched_cs {
                    Tensor::from_vec(sin_vec.clone(), (b, t, d / 2), &dev)?
                } else {
                    Tensor::from_vec(sin_vec.clone(), (t, d / 2), &dev)?
                };

                // Bit-exact f32 check across rope_i, rope_i_slow, rope, rope_slow, rope_thd.
                let mut ref_i = vec![0.0f32; b * h * t * d];
                let half = d / 2;
                for bi in 0..b {
                    for hi in 0..h {
                        for ti in 0..t {
                            let base = ((bi * h + hi) * t + ti) * d;
                            let cs_base = if batched_cs {
                                (bi * t + ti) * half
                            } else {
                                ti * half
                            };
                            for k in 0..half {
                                let x0 = x_vec[base + 2 * k];
                                let x1 = x_vec[base + 2 * k + 1];
                                let c = cos_vec[cs_base + k];
                                let s = sin_vec[cs_base + k];
                                ref_i[base + 2 * k] = x0 * c - x1 * s;
                                ref_i[base + 2 * k + 1] = x0 * s + x1 * c;
                            }
                        }
                    }
                }
                let ri = rope_i(&x, &cos, &sin)?.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(
                    ri, ref_i,
                    "rope_i mismatch shape=({b},{h},{t},{d}) batched={batched_cs}"
                );
                let ris = rope_i_slow(&x, &cos, &sin)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(ri, ris);

                let r = rope(&x, &cos, &sin)?.flatten_all()?.to_vec1::<f32>()?;
                let rs = rope_slow(&x, &cos, &sin)?.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(r, rs);

                let x_thd = x.transpose(1, 2)?.contiguous()?;
                let r_thd = rope_thd(&x_thd, &cos, &sin)?
                    .transpose(1, 2)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(r, r_thd);

                // Zero-copy transposed Q/K input check.
                let x_tr = x_thd.transpose(1, 2)?;
                if h > 1 && t > 1 {
                    assert!(!x_tr.is_contiguous());
                }
                let r_tr_t = rope(&x_tr, &cos, &sin)?;
                assert!(r_tr_t.is_contiguous());
                let r_tr = r_tr_t.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(r, r_tr);

                let ri_tr = rope_i(&x_tr, &cos, &sin)?.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(
                    ri, ri_tr,
                    "ri_tr mismatch shape=({b},{h},{t},{d}) batched={batched_cs}"
                );

                let ris_tr = rope_i_slow(&x_tr, &cos, &sin)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(ri, ris_tr);

                let rs_tr = rope_slow(&x_tr, &cos, &sin)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(r, rs_tr);
            }
        }
        Ok(())
    }

    #[test]
    fn test_rope_dtypes_f64_f16_bf16() -> Result<()> {
        let dev = Device::Cpu;
        let mut state: u64 = 0xdead_beef_cafe_babe;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f64 / (1u32 << 24) as f64) * 2.0 - 1.0
        };

        for &(b, h, t, d) in &[(2, 4, 5, 18), (1, 8, 33, 62), (1, 8, 17, 128)] {
            for batched_cs in [false, true] {
                let x_f64: Vec<f64> = (0..b * h * t * d).map(|_| next_f64()).collect();
                let cs_len = if batched_cs {
                    b * t * (d / 2)
                } else {
                    t * (d / 2)
                };
                let cos_f64: Vec<f64> = (0..cs_len).map(|_| next_f64()).collect();
                let sin_f64: Vec<f64> = (0..cs_len).map(|_| next_f64()).collect();

                // F64 bit-exact check
                let x64 = Tensor::from_vec(x_f64.clone(), (b, h, t, d), &dev)?;
                let c64 = if batched_cs {
                    Tensor::from_vec(cos_f64.clone(), (b, t, d / 2), &dev)?
                } else {
                    Tensor::from_vec(cos_f64.clone(), (t, d / 2), &dev)?
                };
                let s64 = if batched_cs {
                    Tensor::from_vec(sin_f64.clone(), (b, t, d / 2), &dev)?
                } else {
                    Tensor::from_vec(sin_f64.clone(), (t, d / 2), &dev)?
                };
                let exp_i = ref_rope_i_f64(&x_f64, &cos_f64, &sin_f64, b, h, t, d, batched_cs);
                let got_i: Vec<f64> = rope_i(&x64, &c64, &s64)?.flatten_all()?.to_vec1()?;
                assert_eq!(got_i, exp_i);

                let exp_s =
                    ref_rope_split_f64(&x_f64, &cos_f64, &sin_f64, b, h, t, d, false, batched_cs);
                let got_s: Vec<f64> = rope(&x64, &c64, &s64)?.flatten_all()?.to_vec1()?;
                assert_eq!(got_s, exp_s);

                let exp_thd =
                    ref_rope_split_f64(&x_f64, &cos_f64, &sin_f64, b, h, t, d, true, batched_cs);
                let x64_thd = x64.transpose(1, 2)?.contiguous()?;
                let got_thd: Vec<f64> = rope_thd(&x64_thd, &c64, &s64)?.flatten_all()?.to_vec1()?;
                assert_eq!(got_thd, exp_thd);

                // F16 & BF16 check against f32 reference
                for dt in [DType::F16, DType::BF16] {
                    let x = x64.to_dtype(dt)?;
                    let c = c64.to_dtype(dt)?;
                    let s = s64.to_dtype(dt)?;
                    let ref_i: Vec<f32> = rope_i(&x64, &c64, &s64)?
                        .to_dtype(dt)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?;
                    let got_i: Vec<f32> = rope_i(&x, &c, &s)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?;
                    for (a, b) in got_i.iter().zip(ref_i.iter()) {
                        assert!(
                            (a - b).abs() <= 1e-2,
                            "dtype={dt:?} rope_i mismatch {a} vs {b}"
                        );
                    }

                    let ref_s: Vec<f32> = rope(&x64, &c64, &s64)?
                        .to_dtype(dt)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?;
                    let got_s: Vec<f32> = rope(&x, &c, &s)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?;
                    for (a, b) in got_s.iter().zip(ref_s.iter()) {
                        assert!(
                            (a - b).abs() <= 1e-2,
                            "dtype={dt:?} rope mismatch {a} vs {b}"
                        );
                    }

                    let x_thd = x.transpose(1, 2)?.contiguous()?;
                    let ref_thd: Vec<f32> =
                        rope_thd(&x64.transpose(1, 2)?.contiguous()?, &c64, &s64)?
                            .to_dtype(dt)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1()?;
                    let got_thd: Vec<f32> = rope_thd(&x_thd, &c, &s)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()?;
                    for (a, b) in got_thd.iter().zip(ref_thd.iter()) {
                        assert!(
                            (a - b).abs() <= 1e-2,
                            "dtype={dt:?} rope_thd mismatch {a} vs {b}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_rope_empty_and_non_unit_last_stride_fallback() -> Result<()> {
        let dev = Device::Cpu;
        // Empty tensor check
        let empty = Tensor::zeros((0, 4, 2, 8), DType::F32, &dev)?;
        let c = Tensor::ones((4, 4), DType::F32, &dev)?;
        let s = Tensor::zeros((4, 4), DType::F32, &dev)?;
        assert_eq!(rope_i(&empty, &c, &s)?.dims(), &[0, 4, 2, 8]);
        assert_eq!(rope(&empty, &c, &s)?.dims(), &[0, 4, 2, 8]);
        assert_eq!(rope_thd(&empty, &c, &s)?.dims(), &[0, 4, 2, 8]);

        // Non-unit last stride is rejected by fused ops and falls back cleanly in rope_slow / rope_i_slow.
        let x_nonunit = Tensor::arange(0f32, 32.0, &dev)?
            .reshape((1, 1, 2, 16))?
            .transpose(2, 3)?;
        let c = Tensor::ones((16, 8), DType::F32, &dev)?;
        let s = Tensor::zeros((16, 8), DType::F32, &dev)?;
        assert!(rope(&x_nonunit, &c, &s).is_err());
        assert!(rope_i(&x_nonunit, &c, &s).is_err());
        assert!(rope_thd(&x_nonunit, &c, &s).is_err());
        assert!(rope_slow(&x_nonunit, &c, &s).is_err());
        assert!(rope_i_slow(&x_nonunit, &c, &s).is_err());
        Ok(())
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn test_rope_all_isa_paths_equivalent() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        for half_d in [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64] {
            let x: Vec<f32> = (0..2 * half_d).map(|_| next_f32()).collect();
            let c: Vec<f32> = (0..half_d).map(|_| next_f32()).collect();
            let s: Vec<f32> = (0..half_d).map(|_| next_f32()).collect();
            let mut exp_s = vec![0.0f32; 2 * half_d];
            let (exp_s1, exp_s2) = exp_s.split_at_mut(half_d);
            rope_split_row_scalar(&x[..half_d], &x[half_d..], &c, &s, exp_s1, exp_s2);
            let mut exp_i = vec![0.0f32; 2 * half_d];
            for k in 0..half_d {
                exp_i[2 * k] = x[2 * k] * c[k] - x[2 * k + 1] * s[k];
                exp_i[2 * k + 1] = x[2 * k] * s[k] + x[2 * k + 1] * c[k];
            }

            let f = x86_rope_features();
            if f.avx512f && f.avx512vl {
                let mut out_s = vec![0.0f32; 2 * half_d];
                let mut out_i = vec![0.0f32; 2 * half_d];
                let (o1, o2) = out_s.split_at_mut(half_d);
                unsafe {
                    rope_split_row_f32_avx512(
                        x.as_ptr(),
                        x.as_ptr().add(half_d),
                        c.as_ptr(),
                        s.as_ptr(),
                        o1.as_mut_ptr(),
                        o2.as_mut_ptr(),
                        half_d,
                    );
                    rope_interleaved_row_f32_avx512(
                        x.as_ptr(),
                        c.as_ptr(),
                        s.as_ptr(),
                        out_i.as_mut_ptr(),
                        half_d,
                    );
                }
                assert_eq!(out_s, exp_s, "avx512 split mismatch half_d={half_d}");
                assert_eq!(out_i, exp_i, "avx512 interleaved mismatch half_d={half_d}");
            }
            if f.avx2 {
                let mut out_s = vec![0.0f32; 2 * half_d];
                let mut out_i = vec![0.0f32; 2 * half_d];
                let (o1, o2) = out_s.split_at_mut(half_d);
                unsafe {
                    rope_split_row_f32_avx2(
                        x.as_ptr(),
                        x.as_ptr().add(half_d),
                        c.as_ptr(),
                        s.as_ptr(),
                        o1.as_mut_ptr(),
                        o2.as_mut_ptr(),
                        half_d,
                    );
                    rope_interleaved_row_f32_avx2(
                        x.as_ptr(),
                        c.as_ptr(),
                        s.as_ptr(),
                        out_i.as_mut_ptr(),
                        half_d,
                    );
                }
                assert_eq!(out_s, exp_s, "avx2 split mismatch half_d={half_d}");
                assert_eq!(out_i, exp_i, "avx2 interleaved mismatch half_d={half_d}");
            }
        }

        // Verify register-pinned multi-head AVX-512 paths (half_d = 32, 64, and general 48/17).
        let f = x86_rope_features();
        if f.avx512f && f.avx512vl {
            for half_d in [17usize, 32, 48, 64] {
                let n_heads = 5usize;
                let d = half_d * 2;
                let x: Vec<f32> = (0..n_heads * d).map(|_| next_f32()).collect();
                let c: Vec<f32> = (0..half_d).map(|_| next_f32()).collect();
                let s: Vec<f32> = (0..half_d).map(|_| next_f32()).collect();
                let mut exp_s = vec![0.0f32; n_heads * d];
                let mut exp_i = vec![0.0f32; n_heads * d];
                for hi in 0..n_heads {
                    let off = hi * d;
                    let (o1, o2) = exp_s[off..off + d].split_at_mut(half_d);
                    rope_split_row_scalar(
                        &x[off..off + half_d],
                        &x[off + half_d..off + d],
                        &c,
                        &s,
                        o1,
                        o2,
                    );
                    for k in 0..half_d {
                        exp_i[off + 2 * k] = x[off + 2 * k] * c[k] - x[off + 2 * k + 1] * s[k];
                        exp_i[off + 2 * k + 1] = x[off + 2 * k] * s[k] + x[off + 2 * k + 1] * c[k];
                    }
                }
                let mut out_s = vec![0.0f32; n_heads * d];
                let mut out_i = vec![0.0f32; n_heads * d];
                unsafe {
                    rope_split_heads_same_cs_f32_avx512(
                        x.as_ptr(),
                        d,
                        out_s.as_mut_ptr(),
                        d,
                        c.as_ptr(),
                        s.as_ptr(),
                        n_heads,
                        half_d,
                    );
                    rope_interleaved_heads_same_cs_f32_avx512(
                        x.as_ptr(),
                        d,
                        out_i.as_mut_ptr(),
                        d,
                        c.as_ptr(),
                        s.as_ptr(),
                        n_heads,
                        half_d,
                    );
                }
                assert_eq!(out_s, exp_s, "avx512 pinned split mismatch half_d={half_d}");
                assert_eq!(
                    out_i, exp_i,
                    "avx512 pinned interleaved mismatch half_d={half_d}"
                );
            }
        }
    }
}
