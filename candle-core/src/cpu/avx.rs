use super::{Cpu, CpuBF16, CpuF16};
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use half::{bf16, f16};
use std::{is_x86_feature_detected, mem::transmute};

pub struct CurrentCpu {}

const STEP: usize = 32;
const EPR: usize = 8;
const ARR: usize = STEP / EPR;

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
        for i in 0..ARR / 2 {
            x[2 * i] = _mm256_add_ps(x[2 * i], x[2 * i + 1]);
        }
        for i in 0..ARR / 4 {
            x[4 * i] = _mm256_add_ps(x[4 * i], x[4 * i + 2]);
        }
        #[allow(clippy::reversed_empty_ranges)]
        for i in 0..ARR / 8 {
            x[8 * i] = _mm256_add_ps(x[8 * i], x[8 * i + 4]);
        }
        let t0 = _mm_add_ps(_mm256_castps256_ps128(x[0]), _mm256_extractf128_ps(x[0], 1));
        let t1 = _mm_hadd_ps(t0, t0);
        *y = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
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
        _mm_storeu_si128(mem_addr as *mut __m128i, _mm256_cvtps_ph(a, 0))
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
        let t0 = _mm_add_ps(_mm256_castps256_ps128(x[0]), _mm256_extractf128_ps(x[0], 1));
        let t1 = _mm_hadd_ps(t0, t0);
        *y = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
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
        if is_x86_feature_detected!("avx512bf16") && is_x86_feature_detected!("avx512vl") {
            _mm256_cvtpbh_ps(transmute::<__m128i, __m128bh>(_mm_loadu_si128(
                mem_addr as *const __m128i,
            )))
        } else {
            let mut tmp = [0.0f32; 8];
            for i in 0..8 {
                tmp[i] = (*mem_addr.add(i)).to_f32();
            }
            _mm256_loadu_ps(tmp.as_ptr())
        }
    }

    unsafe fn vec_add(a: Self::Unit, b: Self::Unit) -> Self::Unit {
        _mm256_add_ps(a, b)
    }

    unsafe fn vec_fma(a: Self::Unit, b: Self::Unit, c: Self::Unit) -> Self::Unit {
        _mm256_add_ps(_mm256_mul_ps(b, c), a)
    }

    unsafe fn vec_store(mem_addr: *mut bf16, a: Self::Unit) {
        if is_x86_feature_detected!("avx512bf16") && is_x86_feature_detected!("avx512vl") {
            _mm_storeu_si128(
                mem_addr as *mut __m128i,
                transmute::<__m128bh, __m128i>(_mm256_cvtneps_pbh(a)),
            )
        } else {
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), a);
            for i in 0..8 {
                *mem_addr.add(i) = bf16::from_f32(tmp[i]);
            }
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
        let t0 = _mm_add_ps(_mm256_castps256_ps128(x[0]), _mm256_extractf128_ps(x[0], 1));
        let t1 = _mm_hadd_ps(t0, t0);
        *y = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_dot_f32(a_row: *const f32, b_row: *const f32, c: *mut f32, k: usize) {
    let mut sum = CurrentCpu::zero_array();
    let mut i = 0;
    while i + CurrentCpu::STEP <= k {
        for j in 0..CurrentCpu::ARR {
            sum[j] = CurrentCpu::vec_fma(
                sum[j],
                CurrentCpu::load(a_row.add(i + j * CurrentCpu::EPR)),
                CurrentCpu::load(b_row.add(i + j * CurrentCpu::EPR)),
            );
        }
        i += CurrentCpu::STEP;
    }
    CurrentCpu::vec_reduce(sum, c);
    while i < k {
        *c += *a_row.add(i) * (*b_row.add(i));
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_sum(row: *const f32, b: *mut f32, k: usize) {
    let np = k & !(CurrentCpu::STEP - 1);
    let mut sum = CurrentCpu::zero_array();
    let mut x = CurrentCpu::zero_array();
    for i in (0..np).step_by(CurrentCpu::STEP) {
        for j in 0..CurrentCpu::ARR {
            x[j] = CurrentCpu::load(row.add(i + j * CurrentCpu::EPR));
            sum[j] = CurrentCpu::vec_add(sum[j], x[j]);
        }
    }
    CurrentCpu::vec_reduce(sum, b);
    for i in np..k {
        *b += *row.add(i)
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_dot_f16(a_row: *const f16, b_row: *const f16, c: *mut f32, k: usize) {
    let mut sumf = 0.0f32;
    let mut sum = CurrentCpuF16::zero_array();
    let mut steps_since_flush = 0usize;
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            sum[j] = CurrentCpuF16::vec_fma(
                sum[j],
                CurrentCpuF16::load(a_row.add(i + j * CurrentCpuF16::EPR)),
                CurrentCpuF16::load(b_row.add(i + j * CurrentCpuF16::EPR)),
            );
        }
        steps_since_flush += 1;
        if steps_since_flush == CurrentCpuF16::FLUSH_INTERVAL {
            let mut partial = 0.0f32;
            CurrentCpuF16::vec_reduce(sum, &mut partial);
            sumf += partial;
            sum = CurrentCpuF16::zero_array();
            steps_since_flush = 0;
        }
        i += CurrentCpuF16::STEP;
    }
    let mut partial = 0.0f32;
    CurrentCpuF16::vec_reduce(sum, &mut partial);
    sumf += partial;
    while i < k {
        sumf += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
    *c = sumf;
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_dot_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut f32, k: usize) {
    let mut sum = CurrentCpuBF16::zero_array();
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            sum[j] = CurrentCpuBF16::vec_fma(
                sum[j],
                CurrentCpuBF16::load(a_row.add(i + j * CurrentCpuBF16::EPR)),
                CurrentCpuBF16::load(b_row.add(i + j * CurrentCpuBF16::EPR)),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    CurrentCpuBF16::vec_reduce(sum, c);
    while i < k {
        *c += (*a_row.add(i)).to_f32() * (*b_row.add(i)).to_f32();
        i += 1;
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_add_f16(a_row: *const f16, b_row: *const f16, c: *mut f16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            CurrentCpuF16::vec_store(
                c.add(i + j * CurrentCpuF16::EPR),
                CurrentCpuF16::vec_add(
                    CurrentCpuF16::load(a_row.add(i + j * CurrentCpuF16::EPR)),
                    CurrentCpuF16::load(b_row.add(i + j * CurrentCpuF16::EPR)),
                ),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    for j in i..k {
        *c.add(j) = *a_row.add(j) + *b_row.add(j);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_add_bf16(a_row: *const bf16, b_row: *const bf16, c: *mut bf16, k: usize) {
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            CurrentCpuBF16::vec_store(
                c.add(i + j * CurrentCpuBF16::EPR),
                CurrentCpuBF16::vec_add(
                    CurrentCpuBF16::load(a_row.add(i + j * CurrentCpuBF16::EPR)),
                    CurrentCpuBF16::load(b_row.add(i + j * CurrentCpuBF16::EPR)),
                ),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    for j in i..k {
        *c.add(j) = *a_row.add(j) + *b_row.add(j);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_scalar_add_f16(scalar: f16, xs: *const f16, ys: *mut f16, k: usize) {
    let sv = CurrentCpuF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuF16::STEP <= k {
        for j in 0..CurrentCpuF16::ARR {
            CurrentCpuF16::vec_store(
                ys.add(i + j * CurrentCpuF16::EPR),
                CurrentCpuF16::vec_add(CurrentCpuF16::load(xs.add(i + j * CurrentCpuF16::EPR)), sv),
            );
        }
        i += CurrentCpuF16::STEP;
    }
    for j in i..k {
        *ys.add(j) = *xs.add(j) + scalar;
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn vec_scalar_add_bf16(scalar: bf16, xs: *const bf16, ys: *mut bf16, k: usize) {
    let sv = CurrentCpuBF16::from_f32(scalar.to_f32());
    let mut i = 0;
    while i + CurrentCpuBF16::STEP <= k {
        for j in 0..CurrentCpuBF16::ARR {
            CurrentCpuBF16::vec_store(
                ys.add(i + j * CurrentCpuBF16::EPR),
                CurrentCpuBF16::vec_add(
                    CurrentCpuBF16::load(xs.add(i + j * CurrentCpuBF16::EPR)),
                    sv,
                ),
            );
        }
        i += CurrentCpuBF16::STEP;
    }
    for j in i..k {
        *ys.add(j) = *xs.add(j) + scalar;
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_core_f64x4(x: __m256d) -> __m256d {
    let magic = _mm256_set1_pd(6755399441055744.0_f64); // 1.5 * 2^52
    let inv_ln2 = _mm256_set1_pd(f64::from_bits(0x3ff7_1547_652b_82fe));
    let neg_ln2_hi = _mm256_set1_pd(f64::from_bits(0xbfe6_2e42_fefa_0000));
    let neg_ln2_lo = _mm256_set1_pd(f64::from_bits(0xbd7c_f79a_bc9e_3b3a));

    let qm = _mm256_fmadd_pd(x, inv_ln2, magic);
    let qf = _mm256_sub_pd(qm, magic);
    let r = _mm256_fmadd_pd(qf, neg_ln2_hi, x);
    let r = _mm256_fmadd_pd(qf, neg_ln2_lo, r);

    // Degree-13 Estrin FMA polynomial for expm1(r) on |r| <= ln(2)/2.
    let r2 = _mm256_mul_pd(r, r);
    let r4 = _mm256_mul_pd(r2, r2);
    let r8 = _mm256_mul_pd(r4, r4);

    let p0 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3fc5_5555_5555_5555)),
        _mm256_set1_pd(f64::from_bits(0x3fe0_0000_0000_0000)),
    );
    let p1 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3f81_1111_1111_1111)),
        _mm256_set1_pd(f64::from_bits(0x3fa5_5555_5555_5555)),
    );
    let p2 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3f2a_01a0_1a01_a01a)),
        _mm256_set1_pd(f64::from_bits(0x3f56_c16c_16c1_6c17)),
    );
    let p3 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3ec7_1de3_a556_c734)),
        _mm256_set1_pd(f64::from_bits(0x3efa_01a0_1a01_a01a)),
    );
    let p4 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3e5a_e645_67f5_44e4)),
        _mm256_set1_pd(f64::from_bits(0x3e92_7e4f_b778_9f5c)),
    );
    let p5 = _mm256_fmadd_pd(
        r,
        _mm256_set1_pd(f64::from_bits(0x3de6_1246_13a8_6d09)),
        _mm256_set1_pd(f64::from_bits(0x3e21_eed8_eff8_d898)),
    );

    let q0 = _mm256_fmadd_pd(r2, p1, p0);
    let q1 = _mm256_fmadd_pd(r2, p3, p2);
    let q2 = _mm256_fmadd_pd(r2, p5, p4);
    let lo = _mm256_fmadd_pd(r4, q1, q0);
    let poly = _mm256_fmadd_pd(r8, q2, lo);
    let expm1_r = _mm256_fmadd_pd(r2, poly, r);
    let ep = _mm256_add_pd(_mm256_set1_pd(1.0_f64), expm1_r);

    let bias = _mm256_set1_epi64x(0x3ff0_0000_0000_0000_u64 as i64);
    let s_bits = _mm256_add_epi64(_mm256_slli_epi64(_mm256_castpd_si256(qm), 52), bias);
    _mm256_mul_pd(ep, _mm256_castsi256_pd(s_bits))
}

// Keep the same rounding for ordinary lanes even next to an outlier
// or at the end of the slice. Never range-reduce a non-finite input.
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_f64_partial(xs: &[f64], ys: &mut [f64]) {
    for (input, output) in xs.chunks(4).zip(ys.chunks_mut(4)) {
        if input.len() == 4 && output.len() == 4 {
            let x = _mm256_loadu_pd(input.as_ptr());
            let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
            let valid = _mm256_cmp_pd(abs, _mm256_set1_pd(700.0), _CMP_LE_OQ);
            let mask = _mm256_movemask_pd(valid);
            if mask != 0 {
                let values = exp_core_f64x4(_mm256_and_pd(valid, x));
                _mm256_storeu_pd(output.as_mut_ptr(), values);
            }
            if mask != 0b1111 {
                for i in 0..4 {
                    if mask & (1 << i) == 0 {
                        output[i] = input[i].exp();
                    }
                }
            }
            continue;
        }
        let mut lanes = [0.0; 4];
        for (slot, &x) in lanes.iter_mut().zip(input) {
            if x.abs() <= 700.0 {
                *slot = x;
            }
        }
        let values = exp_core_f64x4(_mm256_loadu_pd(lanes.as_ptr()));
        _mm256_storeu_pd(lanes.as_mut_ptr(), values);
        for ((y, &x), value) in output.iter_mut().zip(input).zip(lanes) {
            *y = if x.abs() <= 700.0 { value } else { x.exp() };
        }
    }
}

/// Requires AVX2 and FMA. The caller checks both features. Every full
/// block load and store stays within the shorter of the input and output.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn vec_exp_f64(xs: &[f64], ys: &mut [f64]) {
    let n = xs.len().min(ys.len());
    let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
    let lim = _mm256_set1_pd(700.0_f64);

    let src = xs.as_ptr();
    let dst = ys.as_mut_ptr();
    let mut i = 0usize;

    while n - i >= 16 {
        let x0 = _mm256_loadu_pd(src.add(i));
        let x1 = _mm256_loadu_pd(src.add(i + 4));
        let x2 = _mm256_loadu_pd(src.add(i + 8));
        let x3 = _mm256_loadu_pd(src.add(i + 12));

        let ok0 = _mm256_cmp_pd(_mm256_and_pd(x0, abs_mask), lim, _CMP_LE_OQ);
        let ok1 = _mm256_cmp_pd(_mm256_and_pd(x1, abs_mask), lim, _CMP_LE_OQ);
        let ok2 = _mm256_cmp_pd(_mm256_and_pd(x2, abs_mask), lim, _CMP_LE_OQ);
        let ok3 = _mm256_cmp_pd(_mm256_and_pd(x3, abs_mask), lim, _CMP_LE_OQ);
        let ok = _mm256_and_pd(_mm256_and_pd(ok0, ok1), _mm256_and_pd(ok2, ok3));

        if _mm256_movemask_pd(ok) == 0b1111 {
            _mm256_storeu_pd(dst.add(i), exp_core_f64x4(x0));
            _mm256_storeu_pd(dst.add(i + 4), exp_core_f64x4(x1));
            _mm256_storeu_pd(dst.add(i + 8), exp_core_f64x4(x2));
            _mm256_storeu_pd(dst.add(i + 12), exp_core_f64x4(x3));
        } else {
            exp_f64_partial(&xs[i..i + 16], &mut ys[i..i + 16]);
        }
        i += 16;
    }

    if n - i >= 8 {
        let x0 = _mm256_loadu_pd(src.add(i));
        let x1 = _mm256_loadu_pd(src.add(i + 4));
        let ok0 = _mm256_cmp_pd(_mm256_and_pd(x0, abs_mask), lim, _CMP_LE_OQ);
        let ok1 = _mm256_cmp_pd(_mm256_and_pd(x1, abs_mask), lim, _CMP_LE_OQ);
        if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0b1111 {
            _mm256_storeu_pd(dst.add(i), exp_core_f64x4(x0));
            _mm256_storeu_pd(dst.add(i + 4), exp_core_f64x4(x1));
        } else {
            exp_f64_partial(&xs[i..i + 8], &mut ys[i..i + 8]);
        }
        i += 8;
    }

    if i < n {
        exp_f64_partial(&xs[i..n], &mut ys[i..n]);
    }
}
