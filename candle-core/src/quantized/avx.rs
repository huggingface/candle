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

#[inline]
fn has_avx512_vnni() -> bool {
    let f = crate::cpu::features::get();
    f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni && f.f16c
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn expand_scales4_0123(p0123: __m512i, s4: __m128i) -> __m512i {
    _mm512_permutexvar_epi32(p0123, _mm512_castsi128_si512(s4))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
#[inline]
unsafe fn expand_scales16_lane(p0123: __m512i, s16: __m128i, lane: i32) -> __m512i {
    let w = match lane {
        0 => _mm_cvtsi128_si32(s16),
        1 => _mm_extract_epi32::<1>(s16),
        2 => _mm_extract_epi32::<2>(s16),
        _ => _mm_extract_epi32::<3>(s16),
    };
    expand_scales4_0123(p0123, _mm_cvtepi8_epi32(_mm_cvtsi32_si128(w)))
}

#[cfg(test)]
mod k_quant_vnni_tests {
    use super::*;
    use crate::quantized::k_quants::GgmlType;

    fn make_q8k_from_floats(vals: &[f32]) -> Vec<BlockQ8K> {
        let mut ys = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            vals.len() / QK_K
        ];
        BlockQ8K::from_float(vals, &mut ys);
        ys
    }

    fn assert_rel_close(got: f32, expected: f32, ctx: &str) {
        let diff = (got - expected).abs();
        let tol = 1e-4 * expected.abs().max(1.0);
        assert!(
            diff <= tol,
            "{ctx}: got {got}, expected {expected}, diff={diff}, tol={tol}"
        );
    }

    #[test]
    fn test_k_quant_avx512_vnni_and_avx2_exactness() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let n = QK_K * 5;
        // Deterministic pseudo-random + extreme values (+/- large scale)
        let xs_f: Vec<f32> = (0..n)
            .map(|i| {
                let s = ((i * 73 + 19) % 251) as f32 - 125.0;
                s * 0.03125
            })
            .collect();
        let ys_f: Vec<f32> = (0..n)
            .map(|i| {
                let s = ((i * 37 + 11) % 241) as f32 - 120.0;
                s * 0.02734375
            })
            .collect();
        let ys = make_q8k_from_floats(&ys_f);

        // Q2K
        let mut x2 = vec![
            BlockQ2K {
                scales: [0; QK_K / 16],
                qs: [0; QK_K / 4],
                d: f16::ZERO,
                dmin: f16::ZERO,
            };
            n / QK_K
        ];
        BlockQ2K::from_float(&xs_f, &mut x2);

        // Q3K
        let mut x3 = vec![
            BlockQ3K {
                hmask: [0; QK_K / 8],
                qs: [0; QK_K / 4],
                scales: [0; 12],
                d: f16::ZERO,
            };
            n / QK_K
        ];
        BlockQ3K::from_float(&xs_f, &mut x3);

        // Q4K
        let mut x4 = vec![
            BlockQ4K {
                d: f16::ZERO,
                dmin: f16::ZERO,
                scales: [0; crate::quantized::k_quants::K_SCALE_SIZE],
                qs: [0; QK_K / 2],
            };
            n / QK_K
        ];
        BlockQ4K::from_float(&xs_f, &mut x4);

        // Q5K
        let mut x5 = vec![
            BlockQ5K {
                d: f16::ZERO,
                dmin: f16::ZERO,
                scales: [0; crate::quantized::k_quants::K_SCALE_SIZE],
                qh: [0; QK_K / 8],
                qs: [0; QK_K / 2],
            };
            n / QK_K
        ];
        BlockQ5K::from_float(&xs_f, &mut x5);

        // Q6K
        let mut x6 = vec![
            BlockQ6K {
                ql: [0; QK_K / 2],
                qh: [0; QK_K / 4],
                scales: [0; QK_K / 16],
                d: f16::ZERO,
            };
            n / QK_K
        ];
        BlockQ6K::from_float(&xs_f, &mut x6);

        // Q8K
        let x8 = make_q8k_from_floats(&xs_f);

        unsafe {
            assert_rel_close(
                vec_dot_q2k_q8k(n, &x2, &ys),
                BlockQ2K::vec_dot_unopt(n, &x2, &ys),
                "Q2K",
            );
            assert_rel_close(
                vec_dot_q3k_q8k(n, &x3, &ys),
                BlockQ3K::vec_dot_unopt(n, &x3, &ys),
                "Q3K",
            );
            assert_rel_close(
                vec_dot_q4k_q8k(n, &x4, &ys),
                BlockQ4K::vec_dot_unopt(n, &x4, &ys),
                "Q4K",
            );
            assert_rel_close(
                vec_dot_q5k_q8k(n, &x5, &ys),
                BlockQ5K::vec_dot_unopt(n, &x5, &ys),
                "Q5K",
            );
            assert_rel_close(
                vec_dot_q6k_q8k(n, &x6, &ys),
                BlockQ6K::vec_dot_unopt(n, &x6, &ys),
                "Q6K",
            );
            assert_rel_close(
                vec_dot_q8k_q8k(n, &x8, &ys),
                BlockQ8K::vec_dot_unopt(n, &x8, &ys),
                "Q8K",
            );
        }

        // Extreme -128 * -128 saturation / overflow / sign check
        let extreme_y = BlockQ8K {
            d: 0.25,
            qs: [-128i8; QK_K],
            bsums: [-2048i16; QK_K / 16],
        };
        let extreme_x8 = BlockQ8K {
            d: 0.5,
            qs: [-128i8; QK_K],
            bsums: [-2048i16; QK_K / 16],
        };
        let mut extreme_x6 = BlockQ6K {
            ql: [0xFF; QK_K / 2],
            qh: [0xFF; QK_K / 4],
            scales: [-128i8; QK_K / 16],
            d: f16::from_f32(0.5),
        };
        unsafe {
            let expected_8 = BlockQ8K::vec_dot_unopt(
                QK_K,
                std::slice::from_ref(&extreme_x8),
                std::slice::from_ref(&extreme_y),
            );
            let got_8 = vec_dot_q8k_q8k(
                QK_K,
                std::slice::from_ref(&extreme_x8),
                std::slice::from_ref(&extreme_y),
            );
            assert_eq!(got_8, expected_8, "Q8K -128*-128 must be exact");

            let expected_6 = BlockQ6K::vec_dot_unopt(
                QK_K,
                std::slice::from_ref(&extreme_x6),
                std::slice::from_ref(&extreme_y),
            );
            let got_6 = vec_dot_q6k_q8k(
                QK_K,
                std::slice::from_ref(&extreme_x6),
                std::slice::from_ref(&extreme_y),
            );
            assert_eq!(got_6, expected_6, "Q6K extreme -128 must be exact");
            extreme_x6.scales[0] = 127;
            assert_eq!(
                vec_dot_q6k_q8k(
                    QK_K,
                    std::slice::from_ref(&extreme_x6),
                    std::slice::from_ref(&extreme_y),
                ),
                BlockQ6K::vec_dot_unopt(
                    QK_K,
                    std::slice::from_ref(&extreme_x6),
                    std::slice::from_ref(&extreme_y),
                ),
                "Q6K mixed scales must be exact"
            );
        }

        // Cross-check AVX-512VNNI and AVX2 Q6K paths directly
        if has_avx512_vnni() {
            unsafe {
                assert_rel_close(
                    vec_dot_q2k_q8k_avx512vnni(&x2, &ys),
                    BlockQ2K::vec_dot_unopt(n, &x2, &ys),
                    "Q2K avx512vnni",
                );
                assert_rel_close(
                    vec_dot_q3k_q8k_avx512vnni(&x3, &ys),
                    BlockQ3K::vec_dot_unopt(n, &x3, &ys),
                    "Q3K avx512vnni",
                );
                assert_rel_close(
                    vec_dot_q4k_q8k_avx512vnni(&x4, &ys),
                    BlockQ4K::vec_dot_unopt(n, &x4, &ys),
                    "Q4K avx512vnni",
                );
                assert_rel_close(
                    vec_dot_q5k_q8k_avx512vnni(&x5, &ys),
                    BlockQ5K::vec_dot_unopt(n, &x5, &ys),
                    "Q5K avx512vnni",
                );
                assert_rel_close(
                    vec_dot_q6k_q8k_avx512vnni(&x6, &ys),
                    BlockQ6K::vec_dot_unopt(n, &x6, &ys),
                    "Q6K avx512vnni",
                );
                assert_rel_close(
                    vec_dot_q6k_q8k_avx2(&x6, &ys),
                    BlockQ6K::vec_dot_unopt(n, &x6, &ys),
                    "Q6K avx2",
                );
                assert_eq!(
                    vec_dot_q6k_q8k_avx2(
                        std::slice::from_ref(&extreme_x6),
                        std::slice::from_ref(&extreme_y),
                    ),
                    BlockQ6K::vec_dot_unopt(
                        QK_K,
                        std::slice::from_ref(&extreme_x6),
                        std::slice::from_ref(&extreme_y),
                    ),
                    "Q6K avx2 extreme -128 must be exact"
                );
                assert_rel_close(
                    vec_dot_q8k_q8k_avx512vnni(&x8, &ys),
                    BlockQ8K::vec_dot_unopt(n, &x8, &ys),
                    "Q8K avx512vnni",
                );

                // Extreme -128 Q8K quants across Q2K, Q3K, Q4K, Q5K
                let ex_y = std::slice::from_ref(&extreme_y);
                let ex_x2 = BlockQ2K {
                    scales: [0xFF; QK_K / 16],
                    qs: [0xFF; QK_K / 4],
                    d: f16::from_f32(0.5),
                    dmin: f16::from_f32(0.25),
                };
                assert_rel_close(
                    vec_dot_q2k_q8k_avx512vnni(std::slice::from_ref(&ex_x2), ex_y),
                    BlockQ2K::vec_dot_unopt(QK_K, std::slice::from_ref(&ex_x2), ex_y),
                    "Q2K extreme -128",
                );
                let ex_x3 = BlockQ3K {
                    hmask: [0xAA; QK_K / 8],
                    qs: [0xFF; QK_K / 4],
                    scales: [0xFF; 12],
                    d: f16::from_f32(0.5),
                };
                assert_rel_close(
                    vec_dot_q3k_q8k_avx512vnni(std::slice::from_ref(&ex_x3), ex_y),
                    BlockQ3K::vec_dot_unopt(QK_K, std::slice::from_ref(&ex_x3), ex_y),
                    "Q3K extreme -128",
                );
                let ex_x4 = BlockQ4K {
                    d: f16::from_f32(0.5),
                    dmin: f16::from_f32(0.25),
                    scales: [0xFF; crate::quantized::k_quants::K_SCALE_SIZE],
                    qs: [0xFF; QK_K / 2],
                };
                assert_rel_close(
                    vec_dot_q4k_q8k_avx512vnni(std::slice::from_ref(&ex_x4), ex_y),
                    BlockQ4K::vec_dot_unopt(QK_K, std::slice::from_ref(&ex_x4), ex_y),
                    "Q4K extreme -128",
                );
                let ex_x5 = BlockQ5K {
                    d: f16::from_f32(0.5),
                    dmin: f16::from_f32(0.25),
                    scales: [0xFF; crate::quantized::k_quants::K_SCALE_SIZE],
                    qh: [0xAA; QK_K / 8],
                    qs: [0xFF; QK_K / 2],
                };
                assert_rel_close(
                    vec_dot_q5k_q8k_avx512vnni(std::slice::from_ref(&ex_x5), ex_y),
                    BlockQ5K::vec_dot_unopt(QK_K, std::slice::from_ref(&ex_x5), ex_y),
                    "Q5K extreme -128",
                );
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q6k_q8k_avx512vnni(xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    let m4 = _mm512_set1_epi8(0xF);
    let m2 = _mm512_set1_epi8(3);
    const SH02: [u32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2];
    const SH46: [u32; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6];
    const P0123: [i32; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    let sh02 = _mm512_loadu_si512(SH02.as_ptr() as *const __m512i);
    let sh46 = _mm512_loadu_si512(SH46.as_ptr() as *const __m512i);
    let p0123 = _mm512_loadu_si512(P0123.as_ptr() as *const __m512i);

    let mut acc_d = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let d = y.d * x.d.to_f32();
        let scales128 = _mm_loadu_si128(x.scales.as_ptr() as *const __m128i);

        let q4 = x.ql.as_ptr();
        let qh = x.qh.as_ptr();
        let q8 = y.qs.as_ptr();

        // First 128 elements (sub-blocks 0..8)
        let ql0 = _mm512_loadu_si512(q4 as *const __m512i);
        let qh0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qh as *const __m256i));
        let q6_01 = _mm512_or_si512(
            _mm512_and_si512(ql0, m4),
            _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi32(qh0, sh02), m2), 4),
        );
        let acc0 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q6_01,
            _mm512_loadu_si512(q8 as *const __m512i),
        );
        let sum0 = _mm512_mullo_epi32(acc0, expand_scales16_lane(p0123, scales128, 0));

        let q6_23 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql0, 4), m4),
            _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi32(qh0, sh46), m2), 4),
        );
        let acc1 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q6_23,
            _mm512_loadu_si512(q8.add(64) as *const __m512i),
        );
        let sum0 = _mm512_add_epi32(
            sum0,
            _mm512_mullo_epi32(acc1, expand_scales16_lane(p0123, scales128, 1)),
        );

        // Second 128 elements (sub-blocks 8..16)
        let ql1 = _mm512_loadu_si512(q4.add(64) as *const __m512i);
        let qh1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qh.add(32) as *const __m256i));
        let q6_45 = _mm512_or_si512(
            _mm512_and_si512(ql1, m4),
            _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi32(qh1, sh02), m2), 4),
        );
        let acc2 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q6_45,
            _mm512_loadu_si512(q8.add(128) as *const __m512i),
        );
        let sum1 = _mm512_mullo_epi32(acc2, expand_scales16_lane(p0123, scales128, 2));

        let q6_67 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(ql1, 4), m4),
            _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi32(qh1, sh46), m2), 4),
        );
        let acc3 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q6_67,
            _mm512_loadu_si512(q8.add(192) as *const __m512i),
        );
        let sum1 = _mm512_add_epi32(
            sum1,
            _mm512_mullo_epi32(acc3, expand_scales16_lane(p0123, scales128, 3)),
        );

        let sumi_vec = _mm512_add_epi32(sum0, sum1);
        // Exact -32 * sum_s(scale_s * bsums_s) fused lane-wise before a single FMA
        let bsums = _mm512_zextsi256_si512(_mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i));
        let scales16 = _mm512_cvtepi8_epi16(_mm256_castsi128_si256(scales128));
        let off_vec = _mm512_slli_epi32::<5>(_mm512_madd_epi16(scales16, bsums));
        let net_vec = _mm512_sub_epi32(sumi_vec, off_vec);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(net_vec), acc_d);
    }
    _mm512_reduce_add_ps(acc_d)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6k_q8k_avx2(xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    let m4 = _mm256_set1_epi8(0xF);
    let m2 = _mm256_set1_epi8(3);
    let mut acc = _mm_setzero_ps();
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
            let q4h_1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 2), m2), 4);
            let q4h_2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 4), m2), 4);
            let q4h_3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bits_h, 6), m2), 4);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m4), q4h_0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m4), q4h_1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m4), q4h_2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m4), q4h_3);

            let q8_0 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_1 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_2 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);
            let q8_3 = _mm256_loadu_si256(q8 as *const __m256i);
            q8 = q8.add(32);

            let p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            let p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            let p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            let p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }
        let scales16 = _mm256_cvtepi8_epi16(scales);
        let bsums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
        let prod_off = _mm256_madd_epi16(scales16, bsums);
        let off4 = _mm_add_epi32(
            _mm256_castsi256_si128(prod_off),
            _mm256_extracti128_si256::<1>(prod_off),
        );
        let sum4 = _mm_add_epi32(
            _mm256_castsi256_si128(sumi),
            _mm256_extracti128_si256::<1>(sumi),
        );
        let net4 = _mm_sub_epi32(sum4, _mm_slli_epi32::<5>(off4));
        acc = _mm_fmadd_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(net4), acc);
    }
    let s2 = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q6k_q8k(n: usize, xs: &[BlockQ6K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q6k_8k: {n} is not divisible by {QK_K}"
    );

    if has_avx512_vnni() {
        return unsafe { vec_dot_q6k_q8k_avx512vnni(xs, ys) };
    }

    unsafe { vec_dot_q6k_q8k_avx2(xs, ys) }
}

#[target_feature(enable = "avx2,fma")]
fn mm256_set_m128i(a: __m128i, b: __m128i) -> __m256i {
    _mm256_insertf128_si256(_mm256_castsi128_si256(b), a, 1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q2k_q8k_avx512vnni(xs: &[BlockQ2K], ys: &[BlockQ8K]) -> f32 {
    let m3 = _mm512_set1_epi8(3);
    let m4_128 = _mm_set1_epi8(0xF);
    const SH02: [u32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2];
    const SH46: [u32; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6];
    const P0123: [i32; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    let sh02 = _mm512_loadu_si512(SH02.as_ptr() as *const __m512i);
    let sh46 = _mm512_loadu_si512(SH46.as_ptr() as *const __m512i);
    let p0123 = _mm512_loadu_si512(P0123.as_ptr() as *const __m512i);

    let mut acc_d = _mm512_setzero_ps();
    let mut acc_m = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let d = y.d * x.d.to_f32();
        let dmin = -y.d * x.dmin.to_f32();

        let mins_and_scales = _mm_loadu_si128(x.scales.as_ptr() as *const __m128i);
        let scales8 = _mm_and_si128(mins_and_scales, m4_128);
        let mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4_128);
        let mins16 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(mins8));
        let bsums = _mm512_zextsi256_si512(_mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i));
        let summs_vec = _mm512_madd_epi16(mins16, bsums);
        acc_m = _mm512_fmadd_ps(_mm512_set1_ps(dmin), _mm512_cvtepi32_ps(summs_vec), acc_m);

        let q2 = x.qs.as_ptr();
        let q8 = y.qs.as_ptr();

        let q2_0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(q2 as *const __m256i));
        let q2_01 = _mm512_and_si512(_mm512_srlv_epi32(q2_0, sh02), m3);
        let acc0 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q2_01,
            _mm512_loadu_si512(q8 as *const __m512i),
        );
        let sum0 = _mm512_mullo_epi32(acc0, expand_scales16_lane(p0123, scales8, 0));

        let q2_23 = _mm512_and_si512(_mm512_srlv_epi32(q2_0, sh46), m3);
        let acc1 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q2_23,
            _mm512_loadu_si512(q8.add(64) as *const __m512i),
        );
        let sum0 = _mm512_add_epi32(
            sum0,
            _mm512_mullo_epi32(acc1, expand_scales16_lane(p0123, scales8, 1)),
        );

        let q2_1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(q2.add(32) as *const __m256i));
        let q2_45 = _mm512_and_si512(_mm512_srlv_epi32(q2_1, sh02), m3);
        let acc2 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q2_45,
            _mm512_loadu_si512(q8.add(128) as *const __m512i),
        );
        let sum1 = _mm512_mullo_epi32(acc2, expand_scales16_lane(p0123, scales8, 2));

        let q2_67 = _mm512_and_si512(_mm512_srlv_epi32(q2_1, sh46), m3);
        let acc3 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            q2_67,
            _mm512_loadu_si512(q8.add(192) as *const __m512i),
        );
        let sum1 = _mm512_add_epi32(
            sum1,
            _mm512_mullo_epi32(acc3, expand_scales16_lane(p0123, scales8, 3)),
        );

        let sumi_vec = _mm512_add_epi32(sum0, sum1);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi_vec), acc_d);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc_d, acc_m))
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q2k_q8k(n: usize, xs: &[BlockQ2K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q2k_q8k: {n} is not divisible by {QK_K}"
    );

    if has_avx512_vnni() {
        return unsafe { vec_dot_q2k_q8k_avx512vnni(xs, ys) };
    }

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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q3k_q8k_avx512vnni(xs: &[BlockQ3K], ys: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    const SH02: [u32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2];
    const SH46: [u32; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6];
    const P0123: [i32; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    const HM01: [u8; 64] = {
        let mut a = [1u8 << 0; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 1;
            i += 1;
        }
        a
    };
    const HM23: [u8; 64] = {
        let mut a = [1u8 << 2; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 3;
            i += 1;
        }
        a
    };
    const HM45: [u8; 64] = {
        let mut a = [1u8 << 4; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 5;
            i += 1;
        }
        a
    };
    const HM67: [u8; 64] = {
        let mut a = [1u8 << 6; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 7;
            i += 1;
        }
        a
    };

    let m3 = _mm512_set1_epi8(3);
    let c4 = _mm512_set1_epi8(4);
    let m32 = _mm_set1_epi8(32);
    let sh02 = _mm512_loadu_si512(SH02.as_ptr() as *const __m512i);
    let sh46 = _mm512_loadu_si512(SH46.as_ptr() as *const __m512i);
    let p0123 = _mm512_loadu_si512(P0123.as_ptr() as *const __m512i);
    let hm01 = _mm512_loadu_si512(HM01.as_ptr() as *const __m512i);
    let hm23 = _mm512_loadu_si512(HM23.as_ptr() as *const __m512i);
    let hm45 = _mm512_loadu_si512(HM45.as_ptr() as *const __m512i);
    let hm67 = _mm512_loadu_si512(HM67.as_ptr() as *const __m512i);

    let mut acc_d = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let d = y.d * x.d.to_f32();

        let a0 = LittleEndian::read_u32(&x.scales[0..4]);
        let a1 = LittleEndian::read_u32(&x.scales[4..8]);
        let a2 = LittleEndian::read_u32(&x.scales[8..12]);
        let scales128 = _mm_sub_epi8(
            _mm_set_epi32(
                (((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4)) as i32,
                (((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4)) as i32,
                ((a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4)) as i32,
                ((a0 & KMASK2) | (((a2) & KMASK1) << 4)) as i32,
            ),
            m32,
        );

        let q3 = x.qs.as_ptr();
        let q8 = y.qs.as_ptr();
        let hmask = _mm512_broadcast_i64x4(_mm256_loadu_si256(x.hmask.as_ptr() as *const __m256i));

        // First 128 elements (hmask bit == 1 => q3 = q3l => u3 = q3 + 4 = q3l + 4;
        // hmask bit == 0 => q3 = q3l - 4 => u3 = q3 + 4 = q3l)
        let q3_0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(q3 as *const __m256i));
        let q3l_01 = _mm512_and_si512(_mm512_srlv_epi32(q3_0, sh02), m3);
        let m0 = _mm512_test_epi8_mask(hmask, hm01);
        let u3_01 = _mm512_mask_add_epi8(q3l_01, m0, q3l_01, c4);
        let acc0 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            u3_01,
            _mm512_loadu_si512(q8 as *const __m512i),
        );
        let sum0 = _mm512_mullo_epi32(acc0, expand_scales16_lane(p0123, scales128, 0));

        let q3l_23 = _mm512_and_si512(_mm512_srlv_epi32(q3_0, sh46), m3);
        let m1 = _mm512_test_epi8_mask(hmask, hm23);
        let u3_23 = _mm512_mask_add_epi8(q3l_23, m1, q3l_23, c4);
        let acc1 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            u3_23,
            _mm512_loadu_si512(q8.add(64) as *const __m512i),
        );
        let sum0 = _mm512_add_epi32(
            sum0,
            _mm512_mullo_epi32(acc1, expand_scales16_lane(p0123, scales128, 1)),
        );

        // Second 128 elements (hmask bits 4..8)
        let q3_1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(q3.add(32) as *const __m256i));
        let q3l_45 = _mm512_and_si512(_mm512_srlv_epi32(q3_1, sh02), m3);
        let m2 = _mm512_test_epi8_mask(hmask, hm45);
        let u3_45 = _mm512_mask_add_epi8(q3l_45, m2, q3l_45, c4);
        let acc2 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            u3_45,
            _mm512_loadu_si512(q8.add(128) as *const __m512i),
        );
        let sum1 = _mm512_mullo_epi32(acc2, expand_scales16_lane(p0123, scales128, 2));

        let q3l_67 = _mm512_and_si512(_mm512_srlv_epi32(q3_1, sh46), m3);
        let m3_mask = _mm512_test_epi8_mask(hmask, hm67);
        let u3_67 = _mm512_mask_add_epi8(q3l_67, m3_mask, q3l_67, c4);
        let acc3 = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            u3_67,
            _mm512_loadu_si512(q8.add(192) as *const __m512i),
        );
        let sum1 = _mm512_add_epi32(
            sum1,
            _mm512_mullo_epi32(acc3, expand_scales16_lane(p0123, scales128, 3)),
        );

        // u3 = q3 + 4 => sum(q3 * q8 * scale) = sum(u3 * q8 * scale) - 4 * sum(scale * bsums)
        let sumi_vec = _mm512_add_epi32(sum0, sum1);
        let bsums = _mm512_zextsi256_si512(_mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i));
        let scales16 = _mm512_cvtepi8_epi16(_mm256_castsi128_si256(scales128));
        let off_vec = _mm512_slli_epi32::<2>(_mm512_madd_epi16(scales16, bsums));
        let net_vec = _mm512_sub_epi32(sumi_vec, off_vec);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(net_vec), acc_d);
    }
    _mm512_reduce_add_ps(acc_d)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q3k_q8k(n: usize, xs: &[BlockQ3K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q3k_q8k: {n} is not divisible by {QK_K}"
    );

    if has_avx512_vnni() {
        return unsafe { vec_dot_q3k_q8k_avx512vnni(xs, ys) };
    }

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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q4k_q8k_avx512vnni(xs: &[BlockQ4K], ys: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    const P02: [i32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2];

    let m4 = _mm512_set1_epi8(0xF);
    let zero = _mm512_setzero_si512();
    let p02 = _mm512_loadu_si512(P02.as_ptr() as *const __m512i);

    let mut acc_d = _mm512_setzero_ps();
    let mut acc_m = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let d = y.d * x.d.to_f32();
        let dmin = -y.d * x.dmin.to_f32();

        let u0_raw = LittleEndian::read_u32(&x.scales[0..4]);
        let u1_raw = LittleEndian::read_u32(&x.scales[4..8]);
        let u2_raw = LittleEndian::read_u32(&x.scales[8..12]);
        let u3 = ((u2_raw >> 4) & KMASK2) | (((u1_raw >> 6) & KMASK3) << 4);
        let u2 = u1_raw & KMASK1;
        let u1 = (u2_raw & KMASK2) | (((u0_raw >> 6) & KMASK3) << 4);
        let u0 = u0_raw & KMASK1;

        // Mins dot product with adjacent pairs of y.bsums (8 sub-blocks of 32)
        let mins8 = _mm_set_epi32(0, 0, u3 as i32, u2 as i32);
        let mins16 = _mm_cvtepu8_epi16(mins8);
        let q8sums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod_z = _mm512_zextsi128_si512(_mm_madd_epi16(mins16, q8s));
        acc_m = _mm512_fmadd_ps(_mm512_set1_ps(dmin), _mm512_cvtepi32_ps(prod_z), acc_m);

        let q4 = x.qs.as_ptr();
        let q8 = y.qs.as_ptr();

        // First 128 elements: q4_0 low 32B holds (sb0, sb1), high 32B holds (sb2, sb3)
        let q4_0 = _mm512_loadu_si512(q4 as *const __m512i);
        let q4l_0 = _mm512_and_si512(q4_0, m4);
        let q8_0 = _mm512_loadu_si512(q8 as *const __m512i);
        let q8_1 = _mm512_loadu_si512(q8.add(64) as *const __m512i);
        let q8_02 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_castsi512_si256(q8_0)),
            _mm512_castsi512_si256(q8_1),
        );
        let p_lo0 = _mm512_dpbusd_epi32(zero, q4l_0, q8_02);
        let sc02 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u0 as i32))),
        );
        let sum0 = _mm512_mullo_epi32(p_lo0, sc02);

        let q4h_0 = _mm512_and_si512(_mm512_srli_epi16(q4_0, 4), m4);
        let q8_13 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_extracti64x4_epi64::<1>(q8_0)),
            _mm512_extracti64x4_epi64::<1>(q8_1),
        );
        let p_hi0 = _mm512_dpbusd_epi32(zero, q4h_0, q8_13);
        let sc13 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((u0 >> 8) as i32))),
        );
        let sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(p_hi0, sc13));

        // Second 128 elements: q4_1 low 32B holds (sb4, sb5), high 32B holds (sb6, sb7)
        let q4_1 = _mm512_loadu_si512(q4.add(64) as *const __m512i);
        let q4l_1 = _mm512_and_si512(q4_1, m4);
        let q8_2 = _mm512_loadu_si512(q8.add(128) as *const __m512i);
        let q8_3 = _mm512_loadu_si512(q8.add(192) as *const __m512i);
        let q8_46 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_castsi512_si256(q8_2)),
            _mm512_castsi512_si256(q8_3),
        );
        let p_lo1 = _mm512_dpbusd_epi32(zero, q4l_1, q8_46);
        let sc46 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u1 as i32))),
        );
        let sum1 = _mm512_mullo_epi32(p_lo1, sc46);

        let q4h_1 = _mm512_and_si512(_mm512_srli_epi16(q4_1, 4), m4);
        let q8_57 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_extracti64x4_epi64::<1>(q8_2)),
            _mm512_extracti64x4_epi64::<1>(q8_3),
        );
        let p_hi1 = _mm512_dpbusd_epi32(zero, q4h_1, q8_57);
        let sc57 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((u1 >> 8) as i32))),
        );
        let sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(p_hi1, sc57));

        let sumi_vec = _mm512_add_epi32(sum0, sum1);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi_vec), acc_d);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc_d, acc_m))
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q4k_q8k(n: usize, xs: &[BlockQ4K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q4k_q8k: {n} is not divisible by {QK_K}"
    );

    if has_avx512_vnni() {
        return unsafe { vec_dot_q4k_q8k_avx512vnni(xs, ys) };
    }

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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q5k_q8k_avx512vnni(xs: &[BlockQ5K], ys: &[BlockQ8K]) -> f32 {
    const KMASK1: u32 = 0x3f3f3f3f;
    const KMASK2: u32 = 0x0f0f0f0f;
    const KMASK3: u32 = 0x03030303;
    const P02: [i32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2];
    const QH02: [u8; 64] = {
        let mut a = [1u8 << 0; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 2;
            i += 1;
        }
        a
    };
    const QH13: [u8; 64] = {
        let mut a = [1u8 << 1; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 3;
            i += 1;
        }
        a
    };
    const QH46: [u8; 64] = {
        let mut a = [1u8 << 4; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 6;
            i += 1;
        }
        a
    };
    const QH57: [u8; 64] = {
        let mut a = [1u8 << 5; 64];
        let mut i = 32;
        while i < 64 {
            a[i] = 1u8 << 7;
            i += 1;
        }
        a
    };

    let m4 = _mm512_set1_epi8(0xF);
    let c16 = _mm512_set1_epi8(16);
    let zero = _mm512_setzero_si512();
    let p02 = _mm512_loadu_si512(P02.as_ptr() as *const __m512i);
    let qh02 = _mm512_loadu_si512(QH02.as_ptr() as *const __m512i);
    let qh13 = _mm512_loadu_si512(QH13.as_ptr() as *const __m512i);
    let qh46 = _mm512_loadu_si512(QH46.as_ptr() as *const __m512i);
    let qh57 = _mm512_loadu_si512(QH57.as_ptr() as *const __m512i);

    let mut acc_d = _mm512_setzero_ps();
    let mut acc_m = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let d = y.d * x.d.to_f32();
        let dmin = -y.d * x.dmin.to_f32();

        let u0_raw = LittleEndian::read_u32(&x.scales[0..4]);
        let u1_raw = LittleEndian::read_u32(&x.scales[4..8]);
        let u2_raw = LittleEndian::read_u32(&x.scales[8..12]);
        let u3 = ((u2_raw >> 4) & KMASK2) | (((u1_raw >> 6) & KMASK3) << 4);
        let u2 = u1_raw & KMASK1;
        let u1 = (u2_raw & KMASK2) | (((u0_raw >> 6) & KMASK3) << 4);
        let u0 = u0_raw & KMASK1;

        let mins8 = _mm_set_epi32(0, 0, u3 as i32, u2 as i32);
        let mins16 = _mm_cvtepu8_epi16(mins8);
        let q8sums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256::<0>(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod_z = _mm512_zextsi128_si512(_mm_madd_epi16(mins16, q8s));
        acc_m = _mm512_fmadd_ps(_mm512_set1_ps(dmin), _mm512_cvtepi32_ps(prod_z), acc_m);

        let q5 = x.qs.as_ptr();
        let q8 = y.qs.as_ptr();
        let hbits = _mm512_broadcast_i64x4(_mm256_loadu_si256(x.qh.as_ptr() as *const __m256i));

        // First 128 elements (qh bits 0,2 for low nibbles; bits 1,3 for high nibbles)
        let q5_0 = _mm512_loadu_si512(q5 as *const __m512i);
        let q5l_0 = _mm512_and_si512(q5_0, m4);
        let m_lo0 = _mm512_test_epi8_mask(hbits, qh02);
        let u5_lo0 = _mm512_mask_add_epi8(q5l_0, m_lo0, q5l_0, c16);
        let q8_0 = _mm512_loadu_si512(q8 as *const __m512i);
        let q8_1 = _mm512_loadu_si512(q8.add(64) as *const __m512i);
        let q8_02 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_castsi512_si256(q8_0)),
            _mm512_castsi512_si256(q8_1),
        );
        let p_lo0 = _mm512_dpbusd_epi32(zero, u5_lo0, q8_02);
        let sc02 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u0 as i32))),
        );
        let sum0 = _mm512_mullo_epi32(p_lo0, sc02);

        let q5l_0_hi = _mm512_and_si512(_mm512_srli_epi16(q5_0, 4), m4);
        let m_hi0 = _mm512_test_epi8_mask(hbits, qh13);
        let u5_hi0 = _mm512_mask_add_epi8(q5l_0_hi, m_hi0, q5l_0_hi, c16);
        let q8_13 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_extracti64x4_epi64::<1>(q8_0)),
            _mm512_extracti64x4_epi64::<1>(q8_1),
        );
        let p_hi0 = _mm512_dpbusd_epi32(zero, u5_hi0, q8_13);
        let sc13 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((u0 >> 8) as i32))),
        );
        let sum0 = _mm512_add_epi32(sum0, _mm512_mullo_epi32(p_hi0, sc13));

        // Second 128 elements (qh bits 4,6 for low nibbles; bits 5,7 for high nibbles)
        let q5_1 = _mm512_loadu_si512(q5.add(64) as *const __m512i);
        let q5l_1 = _mm512_and_si512(q5_1, m4);
        let m_lo1 = _mm512_test_epi8_mask(hbits, qh46);
        let u5_lo1 = _mm512_mask_add_epi8(q5l_1, m_lo1, q5l_1, c16);
        let q8_2 = _mm512_loadu_si512(q8.add(128) as *const __m512i);
        let q8_3 = _mm512_loadu_si512(q8.add(192) as *const __m512i);
        let q8_46 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_castsi512_si256(q8_2)),
            _mm512_castsi512_si256(q8_3),
        );
        let p_lo1 = _mm512_dpbusd_epi32(zero, u5_lo1, q8_46);
        let sc46 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(u1 as i32))),
        );
        let sum1 = _mm512_mullo_epi32(p_lo1, sc46);

        let q5l_1_hi = _mm512_and_si512(_mm512_srli_epi16(q5_1, 4), m4);
        let m_hi1 = _mm512_test_epi8_mask(hbits, qh57);
        let u5_hi1 = _mm512_mask_add_epi8(q5l_1_hi, m_hi1, q5l_1_hi, c16);
        let q8_57 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_extracti64x4_epi64::<1>(q8_2)),
            _mm512_extracti64x4_epi64::<1>(q8_3),
        );
        let p_hi1 = _mm512_dpbusd_epi32(zero, u5_hi1, q8_57);
        let sc57 = _mm512_permutexvar_epi32(
            p02,
            _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((u1 >> 8) as i32))),
        );
        let sum1 = _mm512_add_epi32(sum1, _mm512_mullo_epi32(p_hi1, sc57));

        let sumi_vec = _mm512_add_epi32(sum0, sum1);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(sumi_vec), acc_d);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc_d, acc_m))
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q5k_q8k(n: usize, xs: &[BlockQ5K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q5k_q8k: {n} is not divisible by {QK_K}"
    );

    if has_avx512_vnni() {
        return unsafe { vec_dot_q5k_q8k_avx512vnni(xs, ys) };
    }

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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn vec_dot_q8k_q8k_avx512vnni(xs: &[BlockQ8K], ys: &[BlockQ8K]) -> f32 {
    let flip = _mm512_set1_epi8(-128i8);
    let ones16 = _mm512_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let mut acc_d = _mm512_setzero_ps();
    for (x, y) in xs.iter().zip(ys.iter()) {
        let x_qs = x.qs.as_ptr();
        let y_qs = y.qs.as_ptr();
        let xv0 = _mm512_xor_si512(_mm512_loadu_si512(x_qs as *const __m512i), flip);
        let xv1 = _mm512_xor_si512(_mm512_loadu_si512(x_qs.add(64) as *const __m512i), flip);
        let xv2 = _mm512_xor_si512(_mm512_loadu_si512(x_qs.add(128) as *const __m512i), flip);
        let xv3 = _mm512_xor_si512(_mm512_loadu_si512(x_qs.add(192) as *const __m512i), flip);
        let sumi0 = _mm512_dpbusd_epi32(zero, xv0, _mm512_loadu_si512(y_qs as *const __m512i));
        let sumi1 = _mm512_dpbusd_epi32(
            zero,
            xv1,
            _mm512_loadu_si512(y_qs.add(64) as *const __m512i),
        );
        let sumi2 = _mm512_dpbusd_epi32(
            zero,
            xv2,
            _mm512_loadu_si512(y_qs.add(128) as *const __m512i),
        );
        let sumi3 = _mm512_dpbusd_epi32(
            zero,
            xv3,
            _mm512_loadu_si512(y_qs.add(192) as *const __m512i),
        );
        let sumi = _mm512_add_epi32(
            _mm512_add_epi32(sumi0, sumi1),
            _mm512_add_epi32(sumi2, sumi3),
        );
        let bsums = _mm512_zextsi256_si512(_mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i));
        let off_y = _mm512_slli_epi32::<7>(_mm512_madd_epi16(ones16, bsums));
        let net = _mm512_sub_epi32(sumi, off_y);
        acc_d = _mm512_fmadd_ps(_mm512_set1_ps(x.d * y.d), _mm512_cvtepi32_ps(net), acc_d);
    }
    _mm512_reduce_add_ps(acc_d)
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn vec_dot_q8k_q8k(n: usize, xs: &[BlockQ8K], ys: &[BlockQ8K]) -> f32 {
    debug_assert!(
        n.is_multiple_of(QK_K),
        "vec_dot_q8k_8k: {n} is not divisible by {QK_K}"
    );
    if has_avx512_vnni() {
        return unsafe { vec_dot_q8k_q8k_avx512vnni(xs, ys) };
    }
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
