use std::borrow::Cow;

use half::slice::HalfFloatSliceExt;
use half::vec::HalfFloatVecExt;
use rayon::prelude::*;

use crate::conv::{ParamsConvTranspose1D, ParamsConvTranspose2D};
use crate::cpu_backend::{copy_strided_src_, CpuStorage, Map2, MatMul};
use crate::{DType, Layout, Result, WithDType};

const PAR_COL2IM_MIN_ELEMS: usize = 4096;

#[inline]
pub(super) fn can_use_gemm_conv_transpose(dtype: DType) -> bool {
    match dtype {
        DType::F32 | DType::F64 | DType::BF16 => true,
        DType::F16 => !cfg!(feature = "accelerate"),
        _ => false,
    }
}

/// Exact valid input index range `[start, end)` for one col2im kernel tap.
///
/// For every `i < in_len`, `i * stride + k_pos >= padding` and
/// `i * stride + k_pos - padding < out_len` holds if and only if `start <= i < end`.
#[inline]
pub(super) fn col2im_valid_range(
    in_len: usize,
    out_len: usize,
    k_pos: usize,
    stride: usize,
    padding: usize,
) -> (usize, usize) {
    let start = padding.saturating_sub(k_pos).div_ceil(stride).min(in_len);
    let end = (out_len + padding)
        .saturating_sub(k_pos)
        .div_ceil(stride)
        .min(in_len);
    (start, end)
}

#[inline(always)]
fn col2im_1d_accumulate_range<T: WithDType>(
    dst_row: &mut [T],
    src_slice: &[T],
    out_x0: usize,
    stride: usize,
) {
    if stride == 1 {
        for (d, &s) in dst_row[out_x0..out_x0 + src_slice.len()]
            .iter_mut()
            .zip(src_slice)
        {
            *d += s;
        }
    } else {
        let mut out_x = out_x0;
        for &s in src_slice {
            dst_row[out_x] += s;
            out_x += stride;
        }
    }
}

#[inline]
fn col2im_1d_channel<T: WithDType>(
    dst_c: &mut [T],
    col_c: &[T],
    l_out: usize,
    p: &ParamsConvTranspose1D,
) {
    for k_i in 0..p.k_size {
        let k_pos = k_i * p.dilation;
        let (x_start, x_end) = col2im_valid_range(p.l_in, l_out, k_pos, p.stride, p.padding);
        if x_start >= x_end {
            continue;
        }
        let out_x0 = x_start * p.stride + k_pos - p.padding;
        let src_slice = &col_c[k_i * p.l_in + x_start..k_i * p.l_in + x_end];
        col2im_1d_accumulate_range(dst_c, src_slice, out_x0, p.stride);
    }
}

#[inline]
fn col2im_2d_channel<T: WithDType>(
    dst_c: &mut [T],
    col_c: &[T],
    out_h: usize,
    out_w: usize,
    p: &ParamsConvTranspose2D,
) {
    let in_plane = p.i_h * p.i_w;
    for ky in 0..p.k_h {
        let ky_pos = ky * p.dilation;
        let (y_start, y_end) = col2im_valid_range(p.i_h, out_h, ky_pos, p.stride, p.padding);
        if y_start >= y_end {
            continue;
        }
        for kx in 0..p.k_w {
            let kx_pos = kx * p.dilation;
            let (x_start, x_end) = col2im_valid_range(p.i_w, out_w, kx_pos, p.stride, p.padding);
            if x_start >= x_end {
                continue;
            }
            let col_plane = &col_c[(ky * p.k_w + kx) * in_plane..];
            let out_x0 = x_start * p.stride + kx_pos - p.padding;
            let mut out_y = y_start * p.stride + ky_pos - p.padding;
            for iy in y_start..y_end {
                let src_slice = &col_plane[iy * p.i_w + x_start..iy * p.i_w + x_end];
                let dst_row = &mut dst_c[out_y * out_w..];
                col2im_1d_accumulate_range(dst_row, src_slice, out_x0, p.stride);
                out_y += p.stride;
            }
        }
    }
}

fn materialize_contiguous<'a, T: WithDType>(src: &'a [T], layout: &Layout) -> Cow<'a, [T]> {
    if let Some((o1, o2)) = layout.contiguous_offsets() {
        Cow::Borrowed(&src[o1..o2])
    } else {
        let mut buf = vec![T::zero(); layout.shape().elem_count()];
        copy_strided_src_(src, &mut buf, 0, layout);
        Cow::Owned(buf)
    }
}

fn conv_transpose1d_gemm_typed<T: WithDType + num_traits::Num + Copy + 'static>(
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
    p: &ParamsConvTranspose1D,
) -> Result<Vec<T>> {
    let l_out = p.l_out();
    let dst_elems = p.b_size * p.c_out * l_out;
    let mut dst = vec![T::zero(); dst_elems];
    if dst_elems == 0 || p.c_in == 0 || p.k_size == 0 || p.l_in == 0 {
        return Ok(dst);
    }

    let inp_cont = materialize_contiguous(inp, inp_l);
    let k_cont = materialize_contiguous(k, k_l);

    let m = p.c_out * p.k_size;
    let n = p.l_in;
    let k_dim = p.c_in;
    let k_mat_l = Layout::new((m, k_dim).into(), vec![1, m], 0);
    let inp_mat_l = Layout::contiguous((k_dim, n));
    let matmul = MatMul((1, m, n, k_dim));

    let inp_batch_stride = p.c_in * p.l_in;
    let out_batch_stride = p.c_out * l_out;
    let col_ch_stride = p.k_size * p.l_in;
    let use_par = crate::utils::get_num_threads() > 1
        && p.c_out > 1
        && out_batch_stride >= PAR_COL2IM_MIN_ELEMS;

    for b_idx in 0..p.b_size {
        let inp_batch = &inp_cont[b_idx * inp_batch_stride..(b_idx + 1) * inp_batch_stride];
        let col = matmul.f(&k_cont, &k_mat_l, inp_batch, &inp_mat_l)?;
        let dst_batch = &mut dst[b_idx * out_batch_stride..(b_idx + 1) * out_batch_stride];
        if use_par {
            dst_batch
                .par_chunks_mut(l_out)
                .enumerate()
                .for_each(|(c_out_idx, dst_c)| {
                    let col_c = &col[c_out_idx * col_ch_stride..(c_out_idx + 1) * col_ch_stride];
                    col2im_1d_channel(dst_c, col_c, l_out, p);
                });
        } else {
            for (c_out_idx, dst_c) in dst_batch.chunks_exact_mut(l_out).enumerate() {
                let col_c = &col[c_out_idx * col_ch_stride..(c_out_idx + 1) * col_ch_stride];
                col2im_1d_channel(dst_c, col_c, l_out, p);
            }
        }
    }

    Ok(dst)
}

fn conv_transpose2d_gemm_typed<T: WithDType + num_traits::Num + Copy + 'static>(
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
    p: &ParamsConvTranspose2D,
) -> Result<Vec<T>> {
    let (out_h, out_w) = (p.out_h(), p.out_w());
    let out_plane = out_h * out_w;
    let dst_elems = p.b_size * p.c_out * out_plane;
    let mut dst = vec![T::zero(); dst_elems];
    if dst_elems == 0 || p.c_in == 0 || p.k_h == 0 || p.k_w == 0 || p.i_h == 0 || p.i_w == 0 {
        return Ok(dst);
    }

    let inp_cont = materialize_contiguous(inp, inp_l);
    let k_cont = materialize_contiguous(k, k_l);

    let k_elems = p.k_h * p.k_w;
    let in_plane = p.i_h * p.i_w;
    let m = p.c_out * k_elems;
    let n = in_plane;
    let k_dim = p.c_in;
    let k_mat_l = Layout::new((m, k_dim).into(), vec![1, m], 0);
    let inp_mat_l = Layout::contiguous((k_dim, n));
    let matmul = MatMul((1, m, n, k_dim));

    let inp_batch_stride = p.c_in * in_plane;
    let out_batch_stride = p.c_out * out_plane;
    let col_ch_stride = k_elems * in_plane;
    let use_par = crate::utils::get_num_threads() > 1
        && p.c_out > 1
        && out_batch_stride >= PAR_COL2IM_MIN_ELEMS;

    for b_idx in 0..p.b_size {
        let inp_batch = &inp_cont[b_idx * inp_batch_stride..(b_idx + 1) * inp_batch_stride];
        let col = matmul.f(&k_cont, &k_mat_l, inp_batch, &inp_mat_l)?;
        let dst_batch = &mut dst[b_idx * out_batch_stride..(b_idx + 1) * out_batch_stride];
        if use_par {
            dst_batch
                .par_chunks_mut(out_plane)
                .enumerate()
                .for_each(|(c_out_idx, dst_c)| {
                    let col_c = &col[c_out_idx * col_ch_stride..(c_out_idx + 1) * col_ch_stride];
                    col2im_2d_channel(dst_c, col_c, out_h, out_w, p);
                });
        } else {
            for (c_out_idx, dst_c) in dst_batch.chunks_exact_mut(out_plane).enumerate() {
                let col_c = &col[c_out_idx * col_ch_stride..(c_out_idx + 1) * col_ch_stride];
                col2im_2d_channel(dst_c, col_c, out_h, out_w, p);
            }
        }
    }

    Ok(dst)
}

pub(super) fn conv_transpose1d_gemm(
    inp: &CpuStorage,
    inp_l: &Layout,
    kernel: &CpuStorage,
    kernel_l: &Layout,
    p: &ParamsConvTranspose1D,
) -> Result<CpuStorage> {
    match (inp, kernel) {
        (CpuStorage::F32(inp), CpuStorage::F32(k)) => Ok(CpuStorage::F32(
            conv_transpose1d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        (CpuStorage::F64(inp), CpuStorage::F64(k)) => Ok(CpuStorage::F64(
            conv_transpose1d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        #[cfg(not(feature = "accelerate"))]
        (CpuStorage::F16(inp), CpuStorage::F16(k)) => Ok(CpuStorage::F16(
            conv_transpose1d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        (CpuStorage::BF16(inp), CpuStorage::BF16(k)) => {
            let inp_c = materialize_contiguous(inp, inp_l);
            let k_c = materialize_contiguous(k, kernel_l);
            let inp_f32 = inp_c.to_f32_vec();
            let k_f32 = k_c.to_f32_vec();
            let inp_f32_l = Layout::contiguous(inp_l.shape().clone());
            let k_f32_l = Layout::contiguous(kernel_l.shape().clone());
            let out_f32 = conv_transpose1d_gemm_typed(&inp_f32, &inp_f32_l, &k_f32, &k_f32_l, p)?;
            Ok(CpuStorage::BF16(Vec::from_f32_slice(&out_f32)))
        }
        _ => unreachable!("conv_transpose1d_gemm called with unsupported dtype"),
    }
}

pub(super) fn conv_transpose2d_gemm(
    inp: &CpuStorage,
    inp_l: &Layout,
    kernel: &CpuStorage,
    kernel_l: &Layout,
    p: &ParamsConvTranspose2D,
) -> Result<CpuStorage> {
    match (inp, kernel) {
        (CpuStorage::F32(inp), CpuStorage::F32(k)) => Ok(CpuStorage::F32(
            conv_transpose2d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        (CpuStorage::F64(inp), CpuStorage::F64(k)) => Ok(CpuStorage::F64(
            conv_transpose2d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        #[cfg(not(feature = "accelerate"))]
        (CpuStorage::F16(inp), CpuStorage::F16(k)) => Ok(CpuStorage::F16(
            conv_transpose2d_gemm_typed(inp, inp_l, k, kernel_l, p)?,
        )),
        (CpuStorage::BF16(inp), CpuStorage::BF16(k)) => {
            let inp_c = materialize_contiguous(inp, inp_l);
            let k_c = materialize_contiguous(k, kernel_l);
            let inp_f32 = inp_c.to_f32_vec();
            let k_f32 = k_c.to_f32_vec();
            let inp_f32_l = Layout::contiguous(inp_l.shape().clone());
            let k_f32_l = Layout::contiguous(kernel_l.shape().clone());
            let out_f32 = conv_transpose2d_gemm_typed(&inp_f32, &inp_f32_l, &k_f32, &k_f32_l, p)?;
            Ok(CpuStorage::BF16(Vec::from_f32_slice(&out_f32)))
        }
        _ => unreachable!("conv_transpose2d_gemm called with unsupported dtype"),
    }
}
