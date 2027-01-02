pub trait VecOps: num_traits::NumAssign + Copy {
    fn min(self, rhs: Self) -> Self;
    fn max(self, rhs: Self) -> Self;

    /// Element-wise addition of two slices into a third.
    #[inline(always)]
    fn vec_add(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        lhs.iter()
            .zip(rhs)
            .zip(res)
            .for_each(|((&a, &b), y)| *y = a + b)
    }

    fn vec_mul(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        lhs.iter()
            .zip(rhs)
            .zip(res)
            .for_each(|((&a, &b), y)| *y = a * b)
    }

    #[inline(always)]
    fn scalar_mul(scalar: Self, xs: &[Self], ys: &mut [Self]) {
        xs.iter().zip(ys).for_each(|(&x, y)| *y = x * scalar)
    }

    /// Add a broadcast scalar to every element of a slice: `ys[i] = xs[i] + scalar`.
    #[inline(always)]
    fn scalar_add(scalar: Self, xs: &[Self], ys: &mut [Self]) {
        xs.iter().zip(ys).for_each(|(&x, y)| *y = x + scalar)
    }

    /// Dot-product of two vectors.
    ///
    /// # Safety
    ///
    /// The length of `lhs` and `rhs` have to be at least `len`. `res` has to point to a valid
    /// element.
    #[inline(always)]
    unsafe fn vec_dot(lhs: *const Self, rhs: *const Self, res: *mut Self, len: usize) {
        *res = Self::zero();
        for i in 0..len {
            *res += *lhs.add(i) * *rhs.add(i)
        }
    }

    /// Sum of all elements in a vector.
    ///
    /// # Safety
    ///
    /// The length of `xs` must be at least `len`. `res` has to point to a valid
    /// element.
    #[inline(always)]
    unsafe fn vec_reduce_sum(xs: *const Self, res: *mut Self, len: usize) {
        *res = Self::zero();
        for i in 0..len {
            *res += *xs.add(i)
        }
    }

    /// Maximum element in a non-empty vector.
    ///
    /// # Safety
    ///
    /// The length of `xs` must be at least `len` and positive. `res` has to point to a valid
    /// element.
    #[inline(always)]
    unsafe fn vec_reduce_max(xs: *const Self, res: *mut Self, len: usize) {
        *res = *xs;
        for i in 1..len {
            *res = (*res).max(*xs.add(i))
        }
    }

    /// Minimum element in a non-empty vector.
    ///
    /// # Safety
    ///
    /// The length of `xs` must be at least `len` and positive. `res` has to point to a valid
    /// element.
    #[inline(always)]
    unsafe fn vec_reduce_min(xs: *const Self, res: *mut Self, len: usize) {
        *res = *xs;
        for i in 1..len {
            *res = (*res).min(*xs.add(i))
        }
    }
}

impl VecOps for f32 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }

    fn vec_add(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        #[cfg(feature = "mkl")]
        crate::mkl::vs_add(lhs, rhs, res);
        #[cfg(all(feature = "accelerate", not(feature = "mkl")))]
        crate::accelerate::vs_add(lhs, rhs, res);
        #[cfg(not(any(feature = "mkl", feature = "accelerate")))]
        lhs.iter()
            .zip(rhs)
            .zip(res)
            .for_each(|((&a, &b), y)| *y = a + b)
    }

    #[inline(always)]
    unsafe fn vec_dot(lhs: *const Self, rhs: *const Self, res: *mut Self, len: usize) {
        super::vec_dot_f32(lhs, rhs, res, len)
    }

    #[inline(always)]
    unsafe fn vec_reduce_sum(xs: *const Self, res: *mut Self, len: usize) {
        super::vec_sum(xs, res, len)
    }
}

impl VecOps for half::f16 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }

    fn vec_add(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        let len = lhs.len().min(rhs.len()).min(res.len());
        unsafe { super::vec_add_f16(lhs.as_ptr(), rhs.as_ptr(), res.as_mut_ptr(), len) }
    }

    #[inline(always)]
    fn scalar_add(scalar: Self, xs: &[Self], ys: &mut [Self]) {
        let len = xs.len().min(ys.len());
        unsafe { super::vec_scalar_add_f16(scalar, xs.as_ptr(), ys.as_mut_ptr(), len) }
    }

    #[inline(always)]
    unsafe fn vec_dot(lhs: *const Self, rhs: *const Self, res: *mut Self, len: usize) {
        let mut res_f32 = 0f32;
        super::vec_dot_f16(lhs, rhs, &mut res_f32, len);
        *res = half::f16::from_f32(res_f32);
    }
}

impl VecOps for f64 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }

    #[inline(always)]
    fn vec_add(lhs: &[f64], rhs: &[f64], res: &mut [f64]) {
        #[cfg(feature = "mkl")]
        crate::mkl::vd_add(lhs, rhs, res);
        #[cfg(all(feature = "accelerate", not(feature = "mkl")))]
        crate::accelerate::vd_add(lhs, rhs, res);
        #[cfg(not(any(feature = "mkl", feature = "accelerate")))]
        lhs.iter()
            .zip(rhs)
            .zip(res)
            .for_each(|((&a, &b), y)| *y = a + b)
    }
}
impl VecOps for half::bf16 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }

    #[inline(always)]
    fn vec_add(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        let len = lhs.len().min(rhs.len()).min(res.len());
        unsafe { super::vec_add_bf16(lhs.as_ptr(), rhs.as_ptr(), res.as_mut_ptr(), len) }
    }

    fn vec_mul(lhs: &[Self], rhs: &[Self], res: &mut [Self]) {
        let len = lhs.len().min(rhs.len()).min(res.len());
        unsafe { super::vec_mul_bf16(lhs.as_ptr(), rhs.as_ptr(), res.as_mut_ptr(), len) }
    }

    #[inline(always)]
    fn scalar_add(scalar: Self, xs: &[Self], ys: &mut [Self]) {
        let len = xs.len().min(ys.len());
        unsafe { super::vec_scalar_add_bf16(scalar, xs.as_ptr(), ys.as_mut_ptr(), len) }
    }

    #[inline(always)]
    unsafe fn vec_dot(lhs: *const Self, rhs: *const Self, res: *mut Self, len: usize) {
        let mut res_f32 = 0f32;
        super::vec_dot_bf16(lhs, rhs, &mut res_f32, len);
        *res = half::bf16::from_f32(res_f32);
    }
}
impl VecOps for u8 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        <Self as Ord>::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        <Self as Ord>::max(self, other)
    }
}
impl VecOps for u32 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        <Self as Ord>::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        <Self as Ord>::max(self, other)
    }
}
impl VecOps for i16 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        <Self as Ord>::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        <Self as Ord>::max(self, other)
    }
}
impl VecOps for i32 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        <Self as Ord>::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        <Self as Ord>::max(self, other)
    }
}
impl VecOps for i64 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        <Self as Ord>::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        <Self as Ord>::max(self, other)
    }
}

impl VecOps for float8::F8E4M3 {
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }
}

#[inline(always)]
pub fn par_for_each(n_threads: usize, func: impl Fn(usize) + Send + Sync) {
    if n_threads <= 1 {
        func(0)
    } else {
        rayon::scope(|s| {
            for thread_idx in 0..n_threads {
                let func = &func;
                s.spawn(move |_| func(thread_idx));
            }
        })
    }
}

#[inline(always)]
pub fn par_range(lo: usize, up: usize, n_threads: usize, func: impl Fn(usize) + Send + Sync) {
    if lo >= up {
        return;
    }
    let n_tasks = n_threads.min(up - lo);
    if n_tasks <= 1 {
        for i in lo..up {
            func(i)
        }
    } else {
        rayon::scope(|s| {
            for thread_idx in 0..n_tasks {
                let start = lo + thread_idx;
                let func = &func;
                s.spawn(move |_| {
                    for i in (start..up).step_by(n_tasks) {
                        func(i)
                    }
                });
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn test_par_range_nonzero_lo_and_edge_cases() {
        // Non-zero lo with multiple threads must visit exactly lo..up once each
        for &(lo, up, n_threads) in &[
            (5usize, 20usize, 4usize),
            (10, 15, 8),
            (100, 137, 16),
            (0, 10, 3),
            (7, 7, 4),
            (12, 5, 4),
            (0, 0, 4),
            (4, 6, 0),
            (4, 6, 1),
            (usize::MAX - 5, usize::MAX, 4),
            (usize::MAX - 3, usize::MAX, 8),
            (usize::MAX, usize::MAX, 4),
        ] {
            let visited = Mutex::new(Vec::new());
            par_range(lo, up, n_threads, |i| {
                visited.lock().unwrap().push(i);
            });
            let mut got = visited.into_inner().unwrap();
            got.sort_unstable();
            let expected: Vec<usize> = (lo..up).collect();
            assert_eq!(
                got, expected,
                "par_range({lo}, {up}, {n_threads}) visited mismatch"
            );
        }
    }

    #[test]
    fn test_par_for_each_zero_and_positive_threads() {
        for &n_threads in &[0usize, 1, 4] {
            let visited = Mutex::new(Vec::new());
            par_for_each(n_threads, |tid| {
                visited.lock().unwrap().push(tid);
            });
            let mut got = visited.into_inner().unwrap();
            got.sort_unstable();
            let expected: Vec<usize> = (0..n_threads.max(1)).collect();
            assert_eq!(got, expected, "par_for_each({n_threads}) mismatch");
        }
    }

    #[test]
    fn test_vec_ops_f16_bf16_mismatched_slice_lengths() {
        let a = [half::f16::from_f32(1.0); 8];
        let b = [half::f16::from_f32(2.0); 3];
        let mut out = [half::f16::from_f32(99.0); 5];
        half::f16::vec_add(&a, &b, &mut out);
        assert_eq!(&out[..3], &[half::f16::from_f32(3.0); 3]);
        assert_eq!(&out[3..], &[half::f16::from_f32(99.0); 2]);

        let a_bf = [half::bf16::from_f32(2.0); 8];
        let b_bf = [half::bf16::from_f32(3.0); 3];
        let mut out_bf = [half::bf16::from_f32(99.0); 5];
        half::bf16::vec_mul(&a_bf, &b_bf, &mut out_bf);
        assert_eq!(&out_bf[..3], &[half::bf16::from_f32(6.0); 3]);
        assert_eq!(&out_bf[3..], &[half::bf16::from_f32(99.0); 2]);

        let mut out_s = [half::bf16::from_f32(99.0); 5];
        half::bf16::scalar_add(half::bf16::from_f32(4.0), &b_bf, &mut out_s);
        assert_eq!(&out_s[..3], &[half::bf16::from_f32(7.0); 3]);
        assert_eq!(&out_s[3..], &[half::bf16::from_f32(99.0); 2]);

        let mut out_s16 = [half::f16::from_f32(99.0); 5];
        half::f16::scalar_add(half::f16::from_f32(4.0), &b, &mut out_s16);
        assert_eq!(&out_s16[..3], &[half::f16::from_f32(6.0); 3]);
        assert_eq!(&out_s16[3..], &[half::f16::from_f32(99.0); 2]);
    }
}
