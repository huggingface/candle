use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0, QK8_0, QK_K,
};
use byteorder::{ByteOrder, LittleEndian};
use half::f16;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub(crate) fn sum_i16_pairs_float(x: __m256i) -> __m256 {
    let ones = _mm256_set1_epi16(1);
    let summed_pairs = _mm256_madd_epi16(ones, x);
    _mm256_cvtepi32_ps(summed_pairs)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn mul_sum_us8_pairs_float(ax: __m256i, sy: __m256i) -> __m256 {
    let dot = _mm256_maddubs_epi16(ax, sy);
    sum_i16_pairs_float(dot)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn hsum_float_8(x: __m256) -> f32 {
    let res = _mm256_extractf128_ps(x, 1);
    let res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    let res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    let res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

/// # Safety
/// `rsi` must point to at least 16 readable bytes.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn bytes_from_nibbles_32(rsi: *const u8) -> __m256i {
    let tmp = unsafe { _mm_loadu_si128(rsi as *const __m128i) };
    let bytes = _mm256_insertf128_si256::<1>(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4));
    let low_mask = _mm256_set1_epi8(0xF);
    _mm256_and_si256(low_mask, bytes)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn mul_sum_i8_pairs_float(x: __m256i, y: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    mul_sum_us8_pairs_float(ax, sy)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q4_0_q8_0(n: usize, xs: &[BlockQ4_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_q4_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = _mm256_set1_ps(f16::to_f32(x.d) * f16::to_f32(y.d));
            let bx = bytes_from_nibbles_32(x.qs.as_ptr());
            let off = _mm256_set1_epi8(8);
            let bx = _mm256_sub_epi8(bx, off);
            let by = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
            let q = mul_sum_i8_pairs_float(bx, by);
            acc = _mm256_fmadd_ps(d, q, acc);
        }
        hsum_float_8(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q8_0_q8_0(n: usize, xs: &[BlockQ8_0], ys: &[BlockQ8_0]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = _mm256_set1_ps(f16::to_f32(x.d) * f16::to_f32(y.d));
            let bx = _mm256_loadu_si256(x.qs.as_ptr() as *const __m256i);
            let by = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);
            let q = mul_sum_i8_pairs_float(bx, by);
            acc = _mm256_fmadd_ps(d, q, acc);
        }
        hsum_float_8(acc)
    }
}

/// # Safety
/// `i` must be less than 8.
#[target_feature(enable = "avx2,fma")]
unsafe fn get_scale_shuffle(i: usize) -> __m128i {
    const K_SHUFFLE: [u8; 128] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7,
        7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10,
        11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13,
        13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
    ];
    unsafe { _mm_loadu_si128((K_SHUFFLE.as_ptr() as *const __m128i).add(i)) }
}

/// # Safety
/// `i` must be less than 8.
#[target_feature(enable = "avx2,fma")]
unsafe fn get_scale_shuffle_k4(i: usize) -> __m256i {
    const K_SHUFFLE: [u8; 256] = [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
        4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7, 6, 7, 6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
        11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13,
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12,
        13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
        14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    ];
    unsafe { _mm256_loadu_si256((K_SHUFFLE.as_ptr() as *const __m256i).add(i)) }
}

/// # Safety
/// `i` must be less than 4.
#[target_feature(enable = "avx2,fma")]
unsafe fn get_scale_shuffle_q3k(i: usize) -> __m256i {
    const K_SHUFFLE: [u8; 128] = [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7, 6, 7, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11,
        10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12,
        13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
    ];
    unsafe { _mm256_loadu_si256((K_SHUFFLE.as_ptr() as *const __m256i).add(i)) }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q6k_q8k(n: usize, xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q6k_8k: {n} is not divisible by {QK_K}"
    );

    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let m2 = _mm256_set1_epi8(3);
        let m32s = _mm256_set1_epi8(32);
        let mut acc = _mm256_setzero_ps();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let mut q4 = x.ql.as_ptr();
            let mut qh = x.qh.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let scales = _mm_loadu_si128(x.scales.as_ptr() as *const __m128i);
            let mut sumi = _mm256_setzero_si256();

            for j in 0..QK_K / 128 {
                let is = j * 4;
                let scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is));
                let scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
                let scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
                let scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));

                let q4bits1 = _mm256_loadu_si256(q4 as *const __m256i);
                q4 = q4.add(32);
                let q4bits2 = _mm256_loadu_si256(q4 as *const __m256i);
                q4 = q4.add(32);
                let q4bits_h = _mm256_loadu_si256(qh as *const __m256i);
                qh = qh.add(32);

                let q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bits_h, m2), 4);
                let q4h_1 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 2), m2), 4);
                let q4h_2 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 4), m2), 4);
                let q4h_3 =
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 6), m2), 4);

                let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m4), q4h_0);
                let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m4), q4h_1);
                let q4_2 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m4), q4h_2);
                let q4_3 =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m4), q4h_3);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);

                let q8s_0 = _mm256_maddubs_epi16(m32s, q8_0);
                let q8s_1 = _mm256_maddubs_epi16(m32s, q8_1);
                let q8s_2 = _mm256_maddubs_epi16(m32s, q8_2);
                let q8s_3 = _mm256_maddubs_epi16(m32s, q8_3);

                let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
                let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
                let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
                let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

                let p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
                let p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
                let p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
                let p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

                let p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
                let p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
                let p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
                let p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
            }
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum_float_8(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
fn mm256_set_m128i(a: __m128i, b: __m128i) -> __m256i {
    _mm256_insertf128_si256(_mm256_castsi128_si256(b), a, 1)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q2k_q8k(n: usize, xs: &[BlockQ2K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q2k_q8k: {n} is not divisible by {QK_K}"
    );

    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let m4 = _mm_set1_epi8(0xF);

        let mut acc = _mm256_setzero_ps();

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = -y.d * x.dmin.to_f32();

            let mut q2 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mins_and_scales = _mm_loadu_si128(x.scales.as_ptr() as *const __m128i);
            let scales8 = _mm_and_si128(mins_and_scales, m4);
            let mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
            let mins = _mm256_cvtepi8_epi16(mins8);
            let prod =
                _mm256_madd_epi16(mins, _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i));

            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);

            let all_scales = _mm256_cvtepi8_epi16(scales8);
            let l_scales = _mm256_extracti128_si256(all_scales, 0);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [
                mm256_set_m128i(l_scales, l_scales),
                mm256_set_m128i(h_scales, h_scales),
            ];

            let mut sumi = _mm256_setzero_si256();

            for scale in scales {
                let q2bits = _mm256_loadu_si256(q2 as *const __m256i);
                q2 = q2.add(32);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);

                let q2_0 = _mm256_and_si256(q2bits, m3);
                let q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
                let q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
                let q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

                let p0 = _mm256_maddubs_epi16(q2_0, q8_0);
                let p1 = _mm256_maddubs_epi16(q2_1, q8_1);
                let p2 = _mm256_maddubs_epi16(q2_2, q8_2);
                let p3 = _mm256_maddubs_epi16(q2_3, q8_3);

                let p0 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(scale, get_scale_shuffle_q3k(0)), p0);
                let p1 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(scale, get_scale_shuffle_q3k(1)), p1);
                let p2 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(scale, get_scale_shuffle_q3k(2)), p2);
                let p3 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(scale, get_scale_shuffle_q3k(3)), p3);

                let p0 = _mm256_add_epi32(p0, p1);
                let p2 = _mm256_add_epi32(p2, p3);

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
            }
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
        }

        hsum_float_8(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q3k_q8k(n: usize, xs: &[BlockQ3K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q3k_q8k: {n} is not divisible by {QK_K}"
    );

    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;

    let mut aux = [0u32; 3];

    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let mone = _mm256_set1_epi8(1);
        let m32 = _mm_set1_epi8(32);

        let mut acc = _mm256_setzero_ps();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();

            let mut q3 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            LittleEndian::read_u32_into(&x.scales, &mut aux);
            let scales128 = _mm_set_epi32(
                (((aux[1] >> 4) & KMASK2) | (((aux[2] >> 6) & KMASK1) << 4)) as i32,
                (((aux[0] >> 4) & KMASK2) | (((aux[2] >> 4) & KMASK1) << 4)) as i32,
                ((aux[1] & KMASK2) | (((aux[2] >> 2) & KMASK1) << 4)) as i32,
                ((aux[0] & KMASK2) | (((aux[2]) & KMASK1) << 4)) as i32,
            );
            let scales128 = _mm_sub_epi8(scales128, m32);
            let all_scales = _mm256_cvtepi8_epi16(scales128);
            let l_scales = _mm256_extracti128_si256(all_scales, 0);
            let h_scales = _mm256_extracti128_si256(all_scales, 1);
            let scales = [
                mm256_set_m128i(l_scales, l_scales),
                mm256_set_m128i(h_scales, h_scales),
            ];

            // high bit
            let hbits = _mm256_loadu_si256(x.hmask.as_ptr() as *const __m256i);

            let mut sumi = _mm256_setzero_si256();

            for (j, scale) in scales.iter().enumerate() {
                // load low 2 bits
                let q3bits = _mm256_loadu_si256(q3 as *const __m256i);
                q3 = q3.add(32);

                // Prepare low and high bits
                // We hardcode the shifts here to avoid loading them into a separate register
                let q3l_0 = _mm256_and_si256(q3bits, m3);
                let q3h_0 = if j == 0 {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 0)), 0)
                } else {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 4)), 4)
                };
                let q3h_0 = _mm256_slli_epi16(q3h_0, 2);

                let q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
                let q3h_1 = if j == 0 {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 1)), 1)
                } else {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 5)), 5)
                };
                let q3h_1 = _mm256_slli_epi16(q3h_1, 2);

                let q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
                let q3h_2 = if j == 0 {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 2)), 2)
                } else {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 6)), 6)
                };
                let q3h_2 = _mm256_slli_epi16(q3h_2, 2);

                let q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
                let q3h_3 = if j == 0 {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 3)), 3)
                } else {
                    _mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, 7)), 7)
                };
                let q3h_3 = _mm256_slli_epi16(q3h_3, 2);

                // load Q8 quants
                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);

                // Dot product: we multiply the 2 low bits and 1 high bit part separately, so we
                // can use _mm256_maddubs_epi16, and then subtract. The high bit part has the 2
                // already subtracted (and so, it is zero if the high bit was not set, and 2 if the
                // high bit was set)
                let q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
                let q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
                let q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
                let q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);

                let p16_0 = _mm256_maddubs_epi16(q3l_0, q8_0);
                let p16_1 = _mm256_maddubs_epi16(q3l_1, q8_1);
                let p16_2 = _mm256_maddubs_epi16(q3l_2, q8_2);
                let p16_3 = _mm256_maddubs_epi16(q3l_3, q8_3);

                let p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
                let p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
                let p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
                let p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

                // multiply with scales
                let p16_0 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(*scale, get_scale_shuffle_q3k(0)), p16_0);
                let p16_1 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(*scale, get_scale_shuffle_q3k(1)), p16_1);
                let p16_2 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(*scale, get_scale_shuffle_q3k(2)), p16_2);
                let p16_3 =
                    _mm256_madd_epi16(_mm256_shuffle_epi8(*scale, get_scale_shuffle_q3k(3)), p16_3);

                // accumulate
                let p16_0 = _mm256_add_epi32(p16_0, p16_1);
                let p16_2 = _mm256_add_epi32(p16_2, p16_3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));
            }

            // multiply with block scale and accumulate
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum_float_8(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q4k_q8k(n: usize, xs: &[BlockQ4K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q4k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4 = _mm256_set1_epi8(0xF);

        let mut acc = _mm256_setzero_ps();
        let mut acc_m = _mm_setzero_ps();

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = -y.d * x.dmin.to_f32();

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mut q4 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                utmp[3] as i32,
                utmp[2] as i32,
                utmp[1] as i32,
                utmp[0] as i32,
            ));

            let q8sums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256(q8sums, 0),
                _mm256_extracti128_si256(q8sums, 1),
            );
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

            let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
            let scales = mm256_set_m128i(sc128, sc128);

            let mut sumi = _mm256_setzero_si256();

            for j in 0..QK_K / 64 {
                let scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j));
                let scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

                let q4bits = _mm256_loadu_si256(q4 as *const __m256i);
                q4 = q4.add(32);
                let q4l = _mm256_and_si256(q4bits, m4);
                let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

                let q8l = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let p16l = _mm256_maddubs_epi16(q4l, q8l);
                let p16l = _mm256_madd_epi16(scale_l, p16l);
                sumi = _mm256_add_epi32(sumi, p16l);

                let q8h = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let p16h = _mm256_maddubs_epi16(q4h, q8h);
                let p16h = _mm256_madd_epi16(scale_h, p16h);
                sumi = _mm256_add_epi32(sumi, p16h);
            }

            let vd = _mm256_set1_ps(d);
            acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
        }

        let acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
        let acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

        hsum_float_8(acc) + _mm_cvtss_f32(acc_m)
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q5k_q8k(n: usize, xs: &[BlockQ5K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q5k_q8k: {n} is not divisible by {QK_K}"
    );
    let mut utmp = [0u32; 4];
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;

    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let mzero = _mm_setzero_si128();
        let mone = _mm256_set1_epi8(1);

        let mut acc = _mm256_setzero_ps();
        let mut summs = 0.0;

        for (x, y) in xs.iter().zip(ys.iter()) {
            let d = y.d * x.d.to_f32();
            let dmin = -y.d * x.dmin.to_f32();

            LittleEndian::read_u32_into(&x.scales, &mut utmp[0..3]);

            utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
            let uaux = utmp[1] & KMASK1;
            utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
            utmp[2] = uaux;
            utmp[0] &= KMASK1;

            let mut q5 = x.qs.as_ptr();
            let mut q8 = y.qs.as_ptr();

            let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
                utmp[3] as i32,
                utmp[2] as i32,
                utmp[1] as i32,
                utmp[0] as i32,
            ));

            let q8sums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256(q8sums, 0),
                _mm256_extracti128_si256(q8sums, 1),
            );
            let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
            let hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs += dmin * _mm_extract_epi32(hsum, 0) as f32;

            let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
            let scales = mm256_set_m128i(sc128, sc128);

            let hbits = _mm256_loadu_si256(x.qh.as_ptr() as *const __m256i);
            let mut hmask = mone;

            let mut sumi = _mm256_setzero_si256();

            for j in 0..QK_K / 64 {
                let scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j));
                let scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));

                let q5bits = _mm256_loadu_si256(q5 as *const __m256i);
                q5 = q5.add(32);

                //Similar to q3k we hardcode the shifts here to avoid loading them into a separate register
                let q5l_0 = _mm256_and_si256(q5bits, m4);
                let q5l_0_shift_input = _mm256_and_si256(hbits, hmask);
                let q5l_0_right_shift = match j {
                    0 => _mm256_srli_epi16(q5l_0_shift_input, 0),
                    1 => _mm256_srli_epi16(q5l_0_shift_input, 2),
                    2 => _mm256_srli_epi16(q5l_0_shift_input, 4),
                    3 => _mm256_srli_epi16(q5l_0_shift_input, 6),
                    _ => unreachable!(),
                };
                let q5h_0 = _mm256_slli_epi16(q5l_0_right_shift, 4);
                let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
                hmask = _mm256_slli_epi16(hmask, 1);

                let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                let q5l_1_shift_input = _mm256_and_si256(hbits, hmask);
                let q5l_1_right_shift = match j {
                    0 => _mm256_srli_epi16(q5l_1_shift_input, 1),
                    1 => _mm256_srli_epi16(q5l_1_shift_input, 3),
                    2 => _mm256_srli_epi16(q5l_1_shift_input, 5),
                    3 => _mm256_srli_epi16(q5l_1_shift_input, 7),
                    _ => unreachable!(),
                };

                let q5h_1 = _mm256_slli_epi16(q5l_1_right_shift, 4);
                let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
                hmask = _mm256_slli_epi16(hmask, 1);

                let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);
                let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
                q8 = q8.add(32);

                let p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                let p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);

                let p16_0 = _mm256_madd_epi16(scale_0, p16_0);
                let p16_1 = _mm256_madd_epi16(scale_1, p16_1);

                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            }
            let vd = _mm256_set1_ps(d);
            acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum_float_8(acc) + summs
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q8k_q8k(n: usize, xs: &[BlockQ8K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q8k_8k: {n} is not divisible by {QK_K}"
    );
    unsafe {
        let mut acc = _mm256_setzero_ps();
        for (xs, ys) in xs.iter().zip(ys.iter()) {
            let mut sumi = _mm256_setzero_si256();
            let x_qs = xs.qs.as_ptr();
            let y_qs = ys.qs.as_ptr();
            for j in (0..QK_K).step_by(32) {
                let xs = _mm256_loadu_si256(x_qs.add(j) as *const __m256i);
                let ys = _mm256_loadu_si256(y_qs.add(j) as *const __m256i);

                let xs0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xs, 0));
                let ys0 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(ys, 0));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(xs0, ys0));

                let xs1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xs, 1));
                let ys1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(ys, 1));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(xs1, ys1));
            }
            let d = _mm256_set1_ps(xs.d * ys.d);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi), acc);
        }
        hsum_float_8(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn hmax_float_8(x: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(x, 1);
    let m = _mm_max_ps(hi, _mm256_castps256_ps128(x));
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_movehdup_ps(m));
    _mm_cvtss_f32(m)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
fn hmin_float_8(x: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(x, 1);
    let m = _mm_min_ps(hi, _mm256_castps256_ps128(x));
    let m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_min_ss(m, _mm_movehdup_ps(m));
    _mm_cvtss_f32(m)
}

/// Round each `f32` lane with ties away from zero (`f32::round`) and saturate to `[-128, 127]`
/// (with `NaN -> 0`), matching `v.round().clamp(-128.0, 127.0) as i8 as i32`.
///
/// Derivation of `HALF_MINUS_ULP = 0.5 - 2^-25` (`0x3effffff`):
/// - For `|v| = 0.5 - 2^-25`, `|v| + (0.5 - 2^-25) = 1.0 - 2^-24 < 1.0` (truncates to `0`).
/// - For `|v| = 0.5`, `0.5 + (0.5 - 2^-25) = 1.0 - 2^-25`, which sits halfway between
///   `1.0 - 2^-24` (odd mantissa) and `1.0` (even mantissa) and rounds to `1.0` under IEEE-754
///   round-to-nearest-even (truncates to `1`).
/// - For every half-integer `k + 0.5` with `1 <= k <= 127`, `2^-25 < 0.5 ULP` at `k + 1`, so
///   `(k + 0.5) + (0.5 - 2^-25)` rounds to `k + 1`, while `(k + 0.5 - 1 ULP) + (0.5 - 2^-25)`
///   stays strictly below `k + 1` (truncates to `k`).
/// - Masking `NaN` via `_CMP_EQ_OQ` maps `NaN -> +0.0 -> 0` before clamping to `[-128.0, 127.0]`,
///   preventing `vcvttps2dq` from producing `INT32_MIN` (`-128` after pack).
#[target_feature(enable = "avx2,fma")]
#[inline]
fn round_ties_away_clamped_i32(
    v: __m256,
    sign_mask: __m256,
    half_minus_ulp: __m256,
    neg_128: __m256,
    pos_127: __m256,
) -> __m256i {
    let ord = _mm256_cmp_ps(v, v, _CMP_EQ_OQ);
    let v = _mm256_and_ps(ord, v);
    let v = _mm256_min_ps(_mm256_max_ps(v, neg_128), pos_127);
    let signed_half = _mm256_or_ps(_mm256_and_ps(v, sign_mask), half_minus_ulp);
    _mm256_cvttps_epi32(_mm256_add_ps(v, signed_half))
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn quantize_row_q8_0(xs: &[f32], ys: &mut [BlockQ8_0]) {
    let k = xs.len();
    debug_assert!(k.is_multiple_of(QK8_0), "{k} is not divisible by {QK8_0}");
    debug_assert_eq!(
        ys.len(),
        k / QK8_0,
        "size mismatch {} {} {QK8_0}",
        xs.len(),
        ys.len(),
    );
    assert!(
        ys.len()
            .checked_mul(QK8_0)
            .is_some_and(|needed| xs.len() >= needed),
        "size mismatch {} {} {QK8_0}",
        xs.len(),
        ys.len(),
    );

    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let half_minus_ulp = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let neg_128 = _mm256_set1_ps(-128.0f32);
        let pos_127 = _mm256_set1_ps(127.0f32);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let vzero = _mm256_setzero_ps();

        let (x_chunks, _) = xs.as_chunks::<QK8_0>();
        for (blk, y) in x_chunks.iter().zip(ys.iter_mut()) {
            let xp = blk.as_ptr();
            let x0 = _mm256_loadu_ps(xp);
            let x1 = _mm256_loadu_ps(xp.add(8));
            let x2 = _mm256_loadu_ps(xp.add(16));
            let x3 = _mm256_loadu_ps(xp.add(24));

            // Keep accumulator (initially +0.0) as the second operand of vmaxps so NaNs are ignored.
            let m0 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), vzero);
            let m1 = _mm256_max_ps(_mm256_and_ps(x1, abs_mask), m0);
            let m2 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), vzero);
            let m3 = _mm256_max_ps(_mm256_and_ps(x3, abs_mask), m2);
            let amax = hmax_float_8(_mm256_max_ps(m1, m3));

            let d = amax / 127.0f32;
            let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            y.d = f16::from_f32(d);

            let vid = _mm256_set1_ps(id);
            let q0 = round_ties_away_clamped_i32(
                _mm256_mul_ps(x0, vid),
                sign_mask,
                half_minus_ulp,
                neg_128,
                pos_127,
            );
            let q1 = round_ties_away_clamped_i32(
                _mm256_mul_ps(x1, vid),
                sign_mask,
                half_minus_ulp,
                neg_128,
                pos_127,
            );
            let q2 = round_ties_away_clamped_i32(
                _mm256_mul_ps(x2, vid),
                sign_mask,
                half_minus_ulp,
                neg_128,
                pos_127,
            );
            let q3 = round_ties_away_clamped_i32(
                _mm256_mul_ps(x3, vid),
                sign_mask,
                half_minus_ulp,
                neg_128,
                pos_127,
            );

            let p01 = _mm256_packs_epi32(q0, q1);
            let p23 = _mm256_packs_epi32(q2, q3);
            let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
            _mm256_storeu_si256(y.qs.as_mut_ptr() as *mut __m256i, packed);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn quantize_row_q8k(xs: &[f32], ys: &mut [BlockQ8K]) {
    let k = xs.len();
    debug_assert!(
        k.is_multiple_of(QK_K),
        "quantize_row_q8k: {k} is not divisible by {QK_K}"
    );
    debug_assert_eq!(ys.len(), k / QK_K);
    assert!(
        ys.len()
            .checked_mul(QK_K)
            .is_some_and(|needed| xs.len() >= needed),
        "quantize_row_q8k: size mismatch {} {} {QK_K}",
        xs.len(),
        ys.len(),
    );

    unsafe {
        let sign_mask = _mm256_set1_ps(-0.0f32);
        let half_minus_ulp = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
        let neg_128 = _mm256_set1_ps(-128.0f32);
        let pos_127 = _mm256_set1_ps(127.0f32);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

        let (x_chunks, _) = xs.as_chunks::<QK_K>();
        for (blk, y) in x_chunks.iter().zip(ys.iter_mut()) {
            let xp = blk.as_ptr();

            // Track positive and negative extrema separately with accumulator as the 2nd operand
            // of vmaxps/vminps so NaNs never overwrite the running extrema.
            let mut vmax0 = _mm256_setzero_ps();
            let mut vmax1 = _mm256_setzero_ps();
            let mut vmin0 = _mm256_setzero_ps();
            let mut vmin1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j < QK_K {
                let v0 = _mm256_loadu_ps(xp.add(j));
                let v1 = _mm256_loadu_ps(xp.add(j + 8));
                let v2 = _mm256_loadu_ps(xp.add(j + 16));
                let v3 = _mm256_loadu_ps(xp.add(j + 24));
                vmax0 = _mm256_max_ps(v0, vmax0);
                vmin0 = _mm256_min_ps(v0, vmin0);
                vmax1 = _mm256_max_ps(v1, vmax1);
                vmin1 = _mm256_min_ps(v1, vmin1);
                vmax0 = _mm256_max_ps(v2, vmax0);
                vmin0 = _mm256_min_ps(v2, vmin0);
                vmax1 = _mm256_max_ps(v3, vmax1);
                vmin1 = _mm256_min_ps(v3, vmin1);
                j += 32;
            }
            let pos_max = hmax_float_8(_mm256_max_ps(vmax0, vmax1));
            let neg_max = -hmin_float_8(_mm256_min_ps(vmin0, vmin1));

            if pos_max == 0.0f32 && neg_max == 0.0f32 {
                y.d = 0.0f32;
                y.qs.fill(0);
                y.bsums.fill(0);
                continue;
            }

            let max = if pos_max > neg_max {
                pos_max
            } else if neg_max > pos_max {
                -neg_max
            } else {
                // Exact tie (+M and -M both present): preserve first-occurrence sign.
                let mut amax = 0.0f32;
                let mut m = 0.0f32;
                for &x in blk {
                    let ax = x.abs();
                    if amax < ax {
                        amax = ax;
                        m = x;
                    }
                }
                m
            };

            let iscale = -127.0f32 / max;
            let viscale = _mm256_set1_ps(iscale);
            let qsp = y.qs.as_mut_ptr();

            for g in 0..QK_K / 32 {
                let off = g * 32;
                let x0 = _mm256_loadu_ps(xp.add(off));
                let x1 = _mm256_loadu_ps(xp.add(off + 8));
                let x2 = _mm256_loadu_ps(xp.add(off + 16));
                let x3 = _mm256_loadu_ps(xp.add(off + 24));

                let q0 = round_ties_away_clamped_i32(
                    _mm256_mul_ps(viscale, x0),
                    sign_mask,
                    half_minus_ulp,
                    neg_128,
                    pos_127,
                );
                let q1 = round_ties_away_clamped_i32(
                    _mm256_mul_ps(viscale, x1),
                    sign_mask,
                    half_minus_ulp,
                    neg_128,
                    pos_127,
                );
                let q2 = round_ties_away_clamped_i32(
                    _mm256_mul_ps(viscale, x2),
                    sign_mask,
                    half_minus_ulp,
                    neg_128,
                    pos_127,
                );
                let q3 = round_ties_away_clamped_i32(
                    _mm256_mul_ps(viscale, x3),
                    sign_mask,
                    half_minus_ulp,
                    neg_128,
                    pos_127,
                );

                let p01 = _mm256_packs_epi32(q0, q1);
                let p23 = _mm256_packs_epi32(q2, q3);
                let packed = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm);
                _mm256_storeu_si256(qsp.add(off) as *mut __m256i, packed);

                // p01 holds all 16 quantized values of subblock 2*g as i16 (8 in lo128, 8 in hi128);
                // p23 holds all 16 values of subblock 2*g + 1. Max |sum| = 16 * 128 = 2048 << 32767.
                let s01 = _mm_add_epi16(
                    _mm256_castsi256_si128(p01),
                    _mm256_extracti128_si256(p01, 1),
                );
                let s23 = _mm_add_epi16(
                    _mm256_castsi256_si128(p23),
                    _mm256_extracti128_si256(p23, 1),
                );
                let h = _mm_hadd_epi16(s01, s23);
                let h = _mm_hadd_epi16(h, h);
                let h = _mm_hadd_epi16(h, h);
                let pair = _mm_cvtsi128_si32(h);
                y.bsums[2 * g] = pair as i16;
                y.bsums[2 * g + 1] = (pair >> 16) as i16;
            }
            y.d = 1.0f32 / iscale;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_4_q8_0_q8_0(
    n: usize,
    xs0: &[BlockQ8_0],
    xs1: &[BlockQ8_0],
    xs2: &[BlockQ8_0],
    xs3: &[BlockQ8_0],
    ys: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    debug_assert!(
        n.is_multiple_of(QK8_0),
        "vec_dot_4_q8_0_q8_0: {n} is not divisible by {QK8_0}"
    );
    let nb = ys
        .len()
        .min(xs0.len())
        .min(xs1.len())
        .min(xs2.len())
        .min(xs3.len());
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        for b in 0..nb {
            let y = ys.get_unchecked(b);
            let yd = f16::to_f32(y.d);
            let by = _mm256_loadu_si256(y.qs.as_ptr() as *const __m256i);

            let x0 = xs0.get_unchecked(b);
            let x1 = xs1.get_unchecked(b);
            let x2 = xs2.get_unchecked(b);
            let x3 = xs3.get_unchecked(b);

            let d0 = _mm256_set1_ps(f16::to_f32(x0.d) * yd);
            let d1 = _mm256_set1_ps(f16::to_f32(x1.d) * yd);
            let d2 = _mm256_set1_ps(f16::to_f32(x2.d) * yd);
            let d3 = _mm256_set1_ps(f16::to_f32(x3.d) * yd);

            // Preserve (bx_r, by) operand order to match vec_dot_q8_0_q8_0 on -128 weights.
            let q0 =
                mul_sum_i8_pairs_float(_mm256_loadu_si256(x0.qs.as_ptr() as *const __m256i), by);
            let q1 =
                mul_sum_i8_pairs_float(_mm256_loadu_si256(x1.qs.as_ptr() as *const __m256i), by);
            let q2 =
                mul_sum_i8_pairs_float(_mm256_loadu_si256(x2.qs.as_ptr() as *const __m256i), by);
            let q3 =
                mul_sum_i8_pairs_float(_mm256_loadu_si256(x3.qs.as_ptr() as *const __m256i), by);

            acc0 = _mm256_fmadd_ps(d0, q0, acc0);
            acc1 = _mm256_fmadd_ps(d1, q1, acc1);
            acc2 = _mm256_fmadd_ps(d2, q2, acc2);
            acc3 = _mm256_fmadd_ps(d3, q3, acc3);
        }

        (
            hsum_float_8(acc0),
            hsum_float_8(acc1),
            hsum_float_8(acc2),
            hsum_float_8(acc3),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::GgmlType;

    fn has_avx2_fma() -> bool {
        let features = crate::cpu::features::get();
        features.avx2 && features.fma
    }

    fn scalar_quantize_row_q8_0(xs: &[f32], ys: &mut [BlockQ8_0]) {
        let (x_chunks, _) = xs.as_chunks::<QK8_0>();
        for (blk, y) in x_chunks.iter().zip(ys.iter_mut()) {
            let mut amax = 0f32;
            for &x in blk {
                amax = amax.max(x.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            y.d = f16::from_f32(d);
            for (q, &x) in y.qs.iter_mut().zip(blk.iter()) {
                *q = (x * id).round() as i8;
            }
        }
    }

    fn scalar_quantize_row_q8k(xs: &[f32], ys: &mut [BlockQ8K]) {
        let (x_chunks, _) = xs.as_chunks::<QK_K>();
        for (blk, y) in x_chunks.iter().zip(ys.iter_mut()) {
            let mut max = 0f32;
            let mut amax = 0f32;
            for &x in blk {
                if amax < x.abs() {
                    amax = x.abs();
                    max = x;
                }
            }
            if amax == 0f32 {
                y.d = 0f32;
                y.qs.fill(0);
                y.bsums.fill(0);
            } else {
                let iscale = -127f32 / max;
                for (q, &x) in y.qs.iter_mut().zip(blk.iter()) {
                    *q = (iscale * x).round().clamp(-128.0, 127.0) as i8;
                }
                for j in 0..QK_K / 16 {
                    let mut sum = 0i32;
                    for ii in 0..16 {
                        sum += y.qs[j * 16 + ii] as i32;
                    }
                    y.bsums[j] = sum as i16;
                }
                y.d = 1.0 / iscale;
            }
        }
    }

    fn assert_q8_0_exact(xs: &[f32], label: &str) {
        let nb = xs.len() / QK8_0;
        let mut got = vec![
            BlockQ8_0 {
                d: f16::from_f32(99.0),
                qs: [77; QK8_0],
            };
            nb
        ];
        let mut exp = got.clone();
        unsafe { quantize_row_q8_0(xs, &mut got) };
        scalar_quantize_row_q8_0(xs, &mut exp);
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(
                g.d.to_bits(),
                e.d.to_bits(),
                "{label}: block {i} d mismatch ({:?} vs {:?})",
                g.d,
                e.d
            );
            assert_eq!(g.qs, e.qs, "{label}: block {i} qs mismatch");
        }
    }

    fn assert_q8k_exact(xs: &[f32], label: &str) {
        let nb = xs.len() / QK_K;
        let mut got = vec![
            BlockQ8K {
                d: 99.0,
                qs: [77; QK_K],
                bsums: [55; QK_K / 16],
            };
            nb
        ];
        let mut exp = got.clone();
        unsafe { quantize_row_q8k(xs, &mut got) };
        scalar_quantize_row_q8k(xs, &mut exp);
        for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(
                g.d.to_bits(),
                e.d.to_bits(),
                "{label}: block {i} d mismatch ({} vs {})",
                g.d,
                e.d
            );
            assert_eq!(g.qs, e.qs, "{label}: block {i} qs mismatch");
            assert_eq!(g.bsums, e.bsums, "{label}: block {i} bsums mismatch");
        }
    }

    fn next_lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as i32) - (1 << 23);
        (bits as f32) / ((1 << 23) as f32)
    }

    #[test]
    fn quantize_row_q8k_matches_scalar_edge_cases() {
        if !has_avx2_fma() {
            return;
        }

        // All +0.0 and all -0.0 (verifies zero fast-path overwrites pre-filled dst).
        assert_q8k_exact(&[0.0f32; QK_K], "all_pos_zero");
        assert_q8k_exact(&[-0.0f32; QK_K], "all_neg_zero");

        // Single non-zero extremum across lanes and unrolled vectors.
        for &lane in &[0usize, 1, 7, 8, 15, 16, 24, 31, 127, 255] {
            let mut pos = [0.0f32; QK_K];
            pos[lane] = 3.25;
            assert_q8k_exact(&pos, &format!("single_pos_lane_{lane}"));

            let mut neg = [0.0f32; QK_K];
            neg[lane] = -3.25;
            assert_q8k_exact(&neg, &format!("single_neg_lane_{lane}"));
        }

        // Exact +/-M tie in both orders across lanes.
        for &(a, b) in &[(0usize, 255usize), (17, 133), (254, 255)] {
            let mut pos_first = [0.0f32; QK_K];
            pos_first[a] = 5.0;
            pos_first[b] = -5.0;
            assert_q8k_exact(&pos_first, &format!("tie_pos_first_{a}_{b}"));

            let mut neg_first = [0.0f32; QK_K];
            neg_first[a] = -5.0;
            neg_first[b] = 5.0;
            assert_q8k_exact(&neg_first, &format!("tie_neg_first_{a}_{b}"));
        }

        // Half-integer rounding and exact ULP neighbors with iscale = +1.0 and -1.0.
        let half_edges: [f32; 22] = [
            0.0,
            -0.0,
            f32::from_bits(0x3eff_ffff),  // 0.5 - 2^-25 -> 0
            -f32::from_bits(0x3eff_ffff), // -(0.5 - 2^-25) -> 0
            0.5,
            -0.5,
            f32::from_bits(0x3f00_0001), // 0.5 + 2^-24 -> 1
            -f32::from_bits(0x3f00_0001),
            f32::from_bits(1.5f32.to_bits() - 1),
            1.5,
            f32::from_bits(1.5f32.to_bits() + 1),
            -f32::from_bits(1.5f32.to_bits() - 1),
            -1.5,
            -f32::from_bits(1.5f32.to_bits() + 1),
            f32::from_bits(126.5f32.to_bits() - 1),
            126.5,
            f32::from_bits(126.5f32.to_bits() + 1),
            -f32::from_bits(126.5f32.to_bits() - 1),
            -126.5,
            -f32::from_bits(126.5f32.to_bits() + 1),
            127.0,
            -127.0,
        ];
        for &anchor in &[-127.0f32, 127.0f32] {
            let mut blk = [0.0f32; QK_K];
            blk[0] = anchor;
            for (idx, &v) in half_edges.iter().enumerate() {
                blk[idx + 1] = v;
            }
            assert_q8k_exact(&blk, &format!("half_int_anchor_{anchor}"));
        }

        // Distinct ramp verifying vpermd lane order and all 16 bsums entries.
        let ramp: Vec<f32> = (0..QK_K).map(|i| (i as f32 - 120.0) * 0.75).collect();
        assert_q8k_exact(&ramp, "monotonic_ramp");

        // NaN mixed at various lanes and all-NaN block.
        assert_q8k_exact(&[f32::NAN; QK_K], "all_nan");
        let mut mixed_nan = ramp.clone();
        for &lane in &[0usize, 7, 8, 16, 31, 128, 255] {
            mixed_nan[lane] = f32::NAN;
        }
        assert_q8k_exact(&mixed_nan, "mixed_nan");

        // True extremum in lane 0 followed by NaN in the last v0 vector (lane 224).
        let mut nan_after_pos_max = [1.0f32; QK_K];
        nan_after_pos_max[0] = 100.0;
        nan_after_pos_max[224] = f32::NAN;
        assert_q8k_exact(&nan_after_pos_max, "nan_after_pos_max");

        let mut nan_after_neg_max = [-1.0f32; QK_K];
        nan_after_neg_max[0] = -100.0;
        nan_after_neg_max[224] = f32::NAN;
        assert_q8k_exact(&nan_after_neg_max, "nan_after_neg_max");

        // Infinities and subnormal overflow (iscale = +/-inf).
        let mut pos_inf = [1.0f32; QK_K];
        pos_inf[9] = f32::INFINITY;
        assert_q8k_exact(&pos_inf, "pos_inf");

        let mut neg_inf = [1.0f32; QK_K];
        neg_inf[9] = f32::NEG_INFINITY;
        assert_q8k_exact(&neg_inf, "neg_inf");

        let mut both_inf = [0.0f32; QK_K];
        both_inf[5] = f32::NEG_INFINITY;
        both_inf[200] = f32::INFINITY;
        assert_q8k_exact(&both_inf, "both_inf_neg_first");

        let mut subnormal = [0.0f32; QK_K];
        subnormal[0] = 1e-40;
        subnormal[1] = -1e-41;
        subnormal[2] = 0.0;
        assert_q8k_exact(&subnormal, "subnormal_overflow");

        // Multi-block deterministic pseudo-random batch across scales.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut batch = Vec::with_capacity(16 * QK_K);
        for b in 0..16 {
            let scale = match b % 3 {
                0 => 1e-4,
                1 => 1.0,
                _ => 1e4,
            };
            for _ in 0..QK_K {
                batch.push(next_lcg(&mut seed) * scale);
            }
        }
        assert_q8k_exact(&batch, "random_16_blocks");
    }

    #[test]
    fn quantize_row_q8_0_matches_scalar_edge_cases() {
        if !has_avx2_fma() {
            return;
        }

        assert_q8_0_exact(&[0.0f32; QK8_0], "all_pos_zero");
        assert_q8_0_exact(&[-0.0f32; QK8_0], "all_neg_zero");

        for lane in 0..QK8_0 {
            let mut blk = [0.0f32; QK8_0];
            blk[lane] = if lane % 2 == 0 { 4.5 } else { -4.5 };
            assert_q8_0_exact(&blk, &format!("single_lane_{lane}"));
        }

        // Half-integer rounding and ULP neighbors with d = 1.0 (amax = 127.0, id = 1.0).
        let mut half_blk = [0.0f32; QK8_0];
        let vals = [
            127.0,
            -127.0,
            f32::from_bits(0x3eff_ffff),
            -f32::from_bits(0x3eff_ffff),
            0.5,
            -0.5,
            f32::from_bits(0x3f00_0001),
            -f32::from_bits(0x3f00_0001),
            f32::from_bits(1.5f32.to_bits() - 1),
            1.5,
            f32::from_bits(1.5f32.to_bits() + 1),
            -f32::from_bits(1.5f32.to_bits() - 1),
            -1.5,
            -f32::from_bits(1.5f32.to_bits() + 1),
            f32::from_bits(126.5f32.to_bits() - 1),
            126.5,
            -f32::from_bits(126.5f32.to_bits() - 1),
            -126.5,
        ];
        half_blk[..vals.len()].copy_from_slice(&vals);
        assert_q8_0_exact(&half_blk, "half_int_d_1");

        // Distinct ramp verifying vpermd lane order across all 32 lanes.
        let ramp: Vec<f32> = (0..QK8_0).map(|i| (i as f32 - 15.0) * 3.25).collect();
        assert_q8_0_exact(&ramp, "monotonic_ramp");

        // NaN mixed across all 4 8-lane vectors and all-NaN block.
        assert_q8_0_exact(&[f32::NAN; QK8_0], "all_nan");
        let mut mixed_nan = ramp.clone();
        for &lane in &[0usize, 8, 16, 24, 31] {
            mixed_nan[lane] = f32::NAN;
        }
        assert_q8_0_exact(&mixed_nan, "mixed_nan");

        // NaN in x0 lane 0 followed by true max in x1 lane 0 (lane 8).
        let mut nan_before_max = [1.0f32; QK8_0];
        nan_before_max[0] = f32::NAN;
        nan_before_max[8] = 100.0;
        assert_q8_0_exact(&nan_before_max, "nan_before_max");

        // Infinities and subnormal overflow (id = +inf).
        let mut inf_blk = [1.0f32; QK8_0];
        inf_blk[3] = f32::INFINITY;
        inf_blk[19] = f32::NEG_INFINITY;
        assert_q8_0_exact(&inf_blk, "inf_blk");

        let mut subnormal = [0.0f32; QK8_0];
        subnormal[0] = 1e-40;
        subnormal[1] = -1e-41;
        subnormal[2] = 0.0;
        assert_q8_0_exact(&subnormal, "subnormal_overflow");

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut batch = Vec::with_capacity(64 * QK8_0);
        for b in 0..64 {
            let scale = match b % 3 {
                0 => 1e-4,
                1 => 1.0,
                _ => 1e4,
            };
            for _ in 0..QK8_0 {
                batch.push(next_lcg(&mut seed) * scale);
            }
        }
        assert_q8_0_exact(&batch, "random_64_blocks");
    }

    #[test]
    fn vec_dot_4_q8_0_matches_single_row_exact() {
        if !has_avx2_fma() {
            return;
        }

        let mut seed = 0x243f_6a88_85a3_08d3u64;
        for &nb in &[0usize, 1, 8, 128] {
            let n = nb * QK8_0;
            let make_blocks = |s: &mut u64| -> Vec<BlockQ8_0> {
                (0..nb)
                    .map(|_| {
                        let d = f16::from_f32(next_lcg(s) * 0.5);
                        let mut qs = [0i8; QK8_0];
                        for q in &mut qs {
                            *q = (next_lcg(s) * 127.0) as i8;
                        }
                        BlockQ8_0 { d, qs }
                    })
                    .collect()
            };
            let xs0 = make_blocks(&mut seed);
            let xs1 = make_blocks(&mut seed);
            let xs2 = make_blocks(&mut seed);
            let xs3 = make_blocks(&mut seed);
            let ys = make_blocks(&mut seed);

            let (d0, d1, d2, d3) = unsafe { vec_dot_4_q8_0_q8_0(n, &xs0, &xs1, &xs2, &xs3, &ys) };
            let e0 = unsafe { vec_dot_q8_0_q8_0(n, &xs0, &ys) };
            let e1 = unsafe { vec_dot_q8_0_q8_0(n, &xs1, &ys) };
            let e2 = unsafe { vec_dot_q8_0_q8_0(n, &xs2, &ys) };
            let e3 = unsafe { vec_dot_q8_0_q8_0(n, &xs3, &ys) };

            assert_eq!(d0.to_bits(), e0.to_bits(), "nb={nb} row 0 mismatch");
            assert_eq!(d1.to_bits(), e1.to_bits(), "nb={nb} row 1 mismatch");
            assert_eq!(d2.to_bits(), e2.to_bits(), "nb={nb} row 2 mismatch");
            assert_eq!(d3.to_bits(), e3.to_bits(), "nb={nb} row 3 mismatch");
        }

        // Explicit -128 weight test catching (bx, by) operand swap in mul_sum_i8_pairs_float.
        let mut x0 = BlockQ8_0 {
            d: f16::from_f32(1.0),
            qs: [1; QK8_0],
        };
        x0.qs[0] = -128;
        x0.qs[1] = -128;
        x0.qs[17] = -128;
        let x1 = BlockQ8_0 {
            d: f16::from_f32(0.5),
            qs: [-128; QK8_0],
        };
        let x2 = BlockQ8_0 {
            d: f16::from_f32(-0.75),
            qs: [127; QK8_0],
        };
        let x3 = BlockQ8_0 {
            d: f16::from_f32(0.25),
            qs: [-64; QK8_0],
        };
        let mut y = BlockQ8_0 {
            d: f16::from_f32(1.0),
            qs: [0; QK8_0],
        };
        for (i, q) in y.qs.iter_mut().enumerate() {
            *q = ((i as i32 * 19 - 100) % 127) as i8;
        }
        y.qs[0] = 17;
        y.qs[1] = -23;
        y.qs[17] = 127;

        let s0 = std::slice::from_ref(&x0);
        let s1 = std::slice::from_ref(&x1);
        let s2 = std::slice::from_ref(&x2);
        let s3 = std::slice::from_ref(&x3);
        let sy = std::slice::from_ref(&y);

        let (d0, d1, d2, d3) = unsafe { vec_dot_4_q8_0_q8_0(QK8_0, s0, s1, s2, s3, sy) };
        assert_eq!(
            d0.to_bits(),
            unsafe { vec_dot_q8_0_q8_0(QK8_0, s0, sy) }.to_bits()
        );
        assert_eq!(
            d1.to_bits(),
            unsafe { vec_dot_q8_0_q8_0(QK8_0, s1, sy) }.to_bits()
        );
        assert_eq!(
            d2.to_bits(),
            unsafe { vec_dot_q8_0_q8_0(QK8_0, s2, sy) }.to_bits()
        );
        assert_eq!(
            d3.to_bits(),
            unsafe { vec_dot_q8_0_q8_0(QK8_0, s3, sy) }.to_bits()
        );
    }

    #[test]
    #[should_panic]
    fn quantize_row_q8_0_rejects_short_input() {
        let mut ys = vec![BlockQ8_0::zeros(); 1];
        BlockQ8_0::from_float(&[0.0f32; QK8_0 / 2], &mut ys);
    }

    #[test]
    #[should_panic]
    fn quantize_row_q8k_rejects_short_input() {
        let mut ys = vec![BlockQ8K::zeros(); 1];
        BlockQ8K::from_float(&[0.0f32; QK_K / 2], &mut ys);
    }
}
