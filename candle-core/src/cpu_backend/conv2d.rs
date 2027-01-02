use std::borrow::Cow;

use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::{
    conv::ParamsConv2D,
    cpu_backend::{copy_strided_src_, Im2Col, Map1, Map2, MatMul},
    shape::dims4,
    Layout, Result, WithDType,
};

pub(super) struct Conv2D<'a>(pub(super) &'a crate::conv::ParamsConv2D);

#[allow(dead_code)]
enum Conv2dImpl {
    TiledIm2Col,
    FullIm2Col,
    Direct,
}

const DEFAULT_CONV2D_IMPL: Conv2dImpl = Conv2dImpl::TiledIm2Col;

impl Map2 for Conv2D<'_> {
    const OP: &'static str = "conv2d";
    fn f<T: WithDType + num_traits::Num + Copy + 'static>(
        &self,
        inp: &[T],
        inp_l: &Layout,
        k: &[T],
        k_l: &Layout,
    ) -> Result<Vec<T>> {
        let p = self.0;

        // Specialization: 1x1 convolutions (any stride/padding/dilation) reduce directly to
        // NCHW gather (zero-copy when stride=1, padding=0, dilation=1) + GEMM into NCHW output.
        // Specialization: 1x1 convolutions (any stride/padding/dilation) reduce directly to
        // NCHW gather (zero-copy when stride=1, padding=0, dilation=1) + GEMM into NCHW output.
        if p.k_h == 1 && p.k_w == 1 {
            return conv2d_1x1(p, inp, inp_l, k, k_l);
        }

        // General kernel sizes use L2-tiled im2col + direct-to-dst GEMM.
        match DEFAULT_CONV2D_IMPL {
            Conv2dImpl::TiledIm2Col => conv2d_tiled(p, inp, inp_l, k, k_l),
            Conv2dImpl::Direct => conv2d_direct(p, inp, inp_l, k, k_l),
            Conv2dImpl::FullIm2Col => conv2d_im2col_gemm(p, inp, inp_l, k, k_l),
        }
    }
}

/// Fast kernel for all 1x1 convolutions: `[c_out, c_in] @ [c_in, b*out_h*out_w]`.
///
/// For `stride == 1, padding == 0, dilation == 1` with contiguous NCHW input, this executes a
/// zero-copy GEMM directly into the output buffer. For `b_size > 1`, batches are folded into a
/// single GEMM `[c_out, c_in] @ [c_in, b * spatial]` to avoid repeated kernel packing and Rayon
/// barriers, followed by a parallel plane-copy interleave into NCHW `[b, c_out, spatial]`.
fn conv2d_1x1<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let inp_stride = inp_l.stride();
    let (inp_s0, inp_s1, inp_s2, inp_s3) =
        (inp_stride[0], inp_stride[1], inp_stride[2], inp_stride[3]);
    let k = &k[k_l.start_offset()..];
    let k_stride = k_l.stride();
    let (k_s0, k_s1) = (k_stride[0], k_stride[1]);
    let (out_h, out_w) = (p.out_h(), p.out_w());

    let spatial_size = out_h * out_w;
    let total_out = p.b_size * p.c_out * spatial_size;
    if total_out == 0 {
        return Ok(Vec::new());
    }

    let k_reshaped: Cow<[T]> = if k_s0 == p.c_in && k_s1 == 1 {
        Cow::Borrowed(&k[..p.c_out * p.c_in])
    } else {
        let mut k_reshaped = alloc_uninit_vec::<T>(p.c_out * p.c_in);
        k_reshaped
            .par_chunks_exact_mut(p.c_in)
            .enumerate()
            .for_each(|(c_out_idx, out_row)| {
                let k_row_base = c_out_idx * k_s0;
                for (c_in_idx, slot) in out_row.iter_mut().enumerate() {
                    *slot = k[k_row_base + c_in_idx * k_s1];
                }
            });
        Cow::Owned(k_reshaped)
    };

    let is_identity_1x1 = p.stride == 1 && p.padding == 0 && p.dilation == 1;
    let inp_plane_contig = is_identity_1x1
        && inp_s3 == 1
        && (p.i_w <= 1 || inp_s2 == p.i_w)
        && (p.i_h <= 1 || inp_s1 == spatial_size);
    let inp_batch_contig = inp_plane_contig && (p.b_size <= 1 || inp_s0 == p.c_in * spatial_size);

    let inp_buf: Cow<[T]> = if inp_batch_contig {
        Cow::Borrowed(inp)
    } else if is_identity_1x1 {
        Cow::Owned(nchw_to_contiguous(p, inp, inp_s0, inp_s1, inp_s2, inp_s3))
    } else {
        Cow::Owned(gather_nchw_1x1(p, inp, inp_s0, inp_s1, inp_s2, inp_s3))
    };

    // Write GEMM results straight into the NCHW output buffer without an intermediate buffer.
    // For `b_size == 1`, run a single GEMM across all threads. For `b_size > 1`, parallelize
    // across batches with per-batch thread budgets so concurrent GEMMs share the thread pool
    // without oversubscribing Rayon or repeating sequential fork-join barriers.
    let mut dst = alloc_uninit_vec::<T>(total_out);
    let out_batch_stride = p.c_out * spatial_size;
    let k_layout = Layout::contiguous((p.c_out, p.c_in));
    let inp_layout = Layout::contiguous((p.c_in, spatial_size));
    let num_threads = crate::utils::get_num_threads();
    if p.b_size == 1 {
        MatMul((1, p.c_out, spatial_size, p.c_in)).f_into(
            &k_reshaped,
            &k_layout,
            &inp_buf,
            &inp_layout,
            &mut dst,
            0,
            spatial_size,
            1,
            0,
        )?;
    } else {
        let threads_per_batch = num_threads.div_ceil(p.b_size).max(1);
        dst.par_chunks_exact_mut(out_batch_stride)
            .enumerate()
            .try_for_each(|(b_idx, dst_batch)| {
                let inp_batch =
                    &inp_buf[b_idx * p.c_in * spatial_size..(b_idx + 1) * p.c_in * spatial_size];
                MatMul((1, p.c_out, spatial_size, p.c_in)).f_into(
                    &k_reshaped,
                    &k_layout,
                    inp_batch,
                    &inp_layout,
                    dst_batch,
                    0,
                    spatial_size,
                    1,
                    threads_per_batch,
                )
            })?;
    }
    Ok(dst)
}

/// Gather `[b_size, c_in, i_h, i_w]` directly into NCHW `[b_size, c_in, out_h, out_w]` for
/// general 1x1 convolutions (`stride > 1`, `padding > 0`, or `dilation > 1`).
fn gather_nchw_1x1<T: WithDType + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_s0: usize,
    inp_s1: usize,
    inp_s2: usize,
    inp_s3: usize,
) -> Vec<T> {
    let (out_h, out_w) = (p.out_h(), p.out_w());
    let spatial_size = out_h * out_w;
    let mut out = alloc_uninit_vec::<T>(p.b_size * p.c_in * spatial_size);
    if spatial_size == 0 || p.c_in == 0 {
        return out;
    }

    out.par_chunks_exact_mut(spatial_size)
        .enumerate()
        .for_each(|(bc_idx, dst_plane)| {
            let b_idx = bc_idx / p.c_in;
            let c_idx = bc_idx % p.c_in;
            let src_bc = b_idx * inp_s0 + c_idx * inp_s1;
            if p.padding == 0 {
                if p.stride == 1 && p.dilation == 1 && inp_s3 == 1 {
                    for out_y in 0..out_h {
                        let src_off = src_bc + out_y * inp_s2;
                        dst_plane[out_y * out_w..(out_y + 1) * out_w]
                            .copy_from_slice(&inp[src_off..src_off + out_w]);
                    }
                } else if inp_s3 == 1 {
                    for out_y in 0..out_h {
                        let src_row = src_bc + (out_y * p.stride) * inp_s2;
                        let dst_row = &mut dst_plane[out_y * out_w..(out_y + 1) * out_w];
                        for (out_x, slot) in dst_row.iter_mut().enumerate() {
                            *slot = inp[src_row + out_x * p.stride];
                        }
                    }
                } else {
                    for out_y in 0..out_h {
                        let src_row = src_bc + (out_y * p.stride) * inp_s2;
                        let dst_row = &mut dst_plane[out_y * out_w..(out_y + 1) * out_w];
                        for (out_x, slot) in dst_row.iter_mut().enumerate() {
                            *slot = inp[src_row + (out_x * p.stride) * inp_s3];
                        }
                    }
                }
            } else {
                let pad = p.padding as isize;
                let i_h = p.i_h as isize;
                let i_w = p.i_w as isize;
                let step_x = p.stride as isize;
                for out_y in 0..out_h {
                    let in_y = (out_y * p.stride) as isize - pad;
                    let dst_row = &mut dst_plane[out_y * out_w..(out_y + 1) * out_w];
                    if in_y < 0 || in_y >= i_h {
                        dst_row.fill(T::zero());
                        continue;
                    }
                    let src_row = src_bc + (in_y as usize) * inp_s2;
                    if inp_s3 == 1 {
                        for (out_x, slot) in dst_row.iter_mut().enumerate() {
                            let in_x = (out_x as isize) * step_x - pad;
                            *slot = if in_x >= 0 && in_x < i_w {
                                inp[src_row + in_x as usize]
                            } else {
                                T::zero()
                            };
                        }
                    } else {
                        for (out_x, slot) in dst_row.iter_mut().enumerate() {
                            let in_x = (out_x as isize) * step_x - pad;
                            *slot = if in_x >= 0 && in_x < i_w {
                                inp[src_row + (in_x as usize) * inp_s3]
                            } else {
                                T::zero()
                            };
                        }
                    }
                }
            }
        });
    out
}

/// Convert `[b_size, c_in, i_h, i_w]` into contiguous NCHW `[b_size, c_in, i_h * i_w]` in parallel.
fn nchw_to_contiguous<T: WithDType + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_s0: usize,
    inp_s1: usize,
    inp_s2: usize,
    inp_s3: usize,
) -> Vec<T> {
    let spatial_size = p.i_h * p.i_w;
    let mut out = alloc_uninit_vec::<T>(p.b_size * p.c_in * spatial_size);
    if spatial_size == 0 || p.c_in == 0 {
        return out;
    }
    out.par_chunks_exact_mut(p.c_in * spatial_size)
        .enumerate()
        .for_each(|(b_idx, dst_batch)| {
            let src_batch = &inp[b_idx * inp_s0..];
            if inp_s3 == 1 {
                for c_idx in 0..p.c_in {
                    let dst_plane =
                        &mut dst_batch[c_idx * spatial_size..(c_idx + 1) * spatial_size];
                    let src_c = c_idx * inp_s1;
                    for h_idx in 0..p.i_h {
                        let dst_off = h_idx * p.i_w;
                        let src_off = src_c + h_idx * inp_s2;
                        dst_plane[dst_off..dst_off + p.i_w]
                            .copy_from_slice(&src_batch[src_off..src_off + p.i_w]);
                    }
                }
            } else {
                for c_idx in 0..p.c_in {
                    let dst_plane =
                        &mut dst_batch[c_idx * spatial_size..(c_idx + 1) * spatial_size];
                    let src_c = c_idx * inp_s1;
                    for h_idx in 0..p.i_h {
                        let src_h = src_c + h_idx * inp_s2;
                        let dst_off = h_idx * p.i_w;
                        for w_idx in 0..p.i_w {
                            dst_plane[dst_off + w_idx] = src_batch[src_h + w_idx * inp_s3];
                        }
                    }
                }
            }
        });
    out
}

/// General tiled convolution implementation using gemm.
///
/// Packs `im2col` patches per tile directly from NCHW into L2-sized tiles (`[c_in, k_h, k_w, cur_tile]`)
/// and writes the GEMM result straight into the NCHW output buffer (`beta = 0`) without NHWC
/// transposition, full-im2col allocation, or output copy.
fn conv2d_tiled<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let (inp_s0, inp_s1, inp_s2, inp_s3) = dims4(inp_l.stride())?;
    let k = &k[k_l.start_offset()..];
    let (k_s0, k_s1, k_s2, k_s3) = dims4(k_l.stride())?;
    let (out_h, out_w) = (p.out_h(), p.out_w());

    let total_out_pixels = out_h * out_w;
    let total_dst = p.b_size * p.c_out * total_out_pixels;
    if total_dst == 0 {
        return Ok(Vec::new());
    }

    // Read directly from NCHW whenever the width dimension is contiguous; only materialize
    // contiguous NCHW when `inp_s3 != 1`.
    let inp_buf: Cow<[T]> = if inp_s3 == 1 {
        Cow::Borrowed(inp)
    } else {
        Cow::Owned(nchw_to_contiguous(p, inp, inp_s0, inp_s1, inp_s2, inp_s3))
    };
    let (src_s0, src_s1, src_s2) = if inp_s3 == 1 {
        (inp_s0, inp_s1, inp_s2)
    } else {
        (p.c_in * p.i_h * p.i_w, p.i_h * p.i_w, p.i_w)
    };

    // Flatten kernel in its native [c_out, c_in, k_h, k_w] order (zero-copy when already contiguous).
    let k_size = p.c_in * p.k_h * p.k_w;
    let k_is_contig = (p.k_w <= 1 || k_s3 == 1)
        && (p.k_h <= 1 || k_s2 == p.k_w)
        && (p.c_in <= 1 || k_s1 == p.k_h * p.k_w)
        && (p.c_out <= 1 || k_s0 == k_size);
    let k_flat: Cow<[T]> = if k_is_contig {
        Cow::Borrowed(&k[..p.c_out * k_size])
    } else {
        let mut k_buf = alloc_uninit_vec::<T>(p.c_out * k_size);
        k_buf
            .par_chunks_exact_mut(k_size)
            .enumerate()
            .for_each(|(dst_c_idx, out_k)| {
                let k_c_out = dst_c_idx * k_s0;
                for c_in_idx in 0..p.c_in {
                    let k_c_in = k_c_out + c_in_idx * k_s1;
                    let dst_off = c_in_idx * p.k_h * p.k_w;
                    for kh in 0..p.k_h {
                        let k_h = k_c_in + kh * k_s2;
                        for kw in 0..p.k_w {
                            out_k[dst_off + kh * p.k_w + kw] = k[k_h + kw * k_s3];
                        }
                    }
                }
            });
        Cow::Owned(k_buf)
    };
    let k_layout = Layout::contiguous((p.c_out, k_size));

    // Pick tile size from L2 capacity, SIMD microkernel alignment, and thread-wave balance:
    // 1. Keep `col_tile` within ~768 KiB (~37% of a 2 MiB private L2) so `col_tile`, `packed_lhs`,
    //    and kernel micro-panels coexist in L2 without eviction.
    // 2. Align to multiples of 16 (floor) so GEMM NR=8/16 microkernels avoid narrow tail panels
    //    and tile count never drops below the core count.
    // 3. Avoid tiny sub-SIMD tiles on large-kernel / small-spatial layers (e.g. 3x3 512->512 @14x14)
    //    that amplify L3 kernel traffic.
    // 4. When outer-only parallelism leaves a severe wave tail (<50% of threads busy in the last
    //    wave), step down to the next full wave.
    let num_threads = crate::utils::get_num_threads();
    let l2_tile_cap = (768 * 1024 / (k_size * std::mem::size_of::<T>()).max(1)).clamp(32, 512);
    let tile_size = if total_out_pixels <= l2_tile_cap {
        total_out_pixels
    } else {
        let min_tiles_per_batch = num_threads.div_ceil(p.b_size).max(1);
        let max_tile_for_cores = total_out_pixels.div_ceil(min_tiles_per_batch).max(1);
        let min_eff_tile = if k_size >= 2048 {
            24.min(total_out_pixels)
        } else {
            16.min(l2_tile_cap)
        };
        let align16_floor = |v: usize| -> usize {
            let floored = (v / 16) * 16;
            if floored >= 16 {
                floored
            } else {
                v
            }
        };
        let mut candidate = align16_floor(max_tile_for_cores.min(l2_tile_cap).min(512))
            .max(min_eff_tile)
            .min(total_out_pixels);
        let total_tiles = p.b_size * total_out_pixels.div_ceil(candidate);
        #[allow(clippy::manual_is_multiple_of)]
        if total_tiles > num_threads && total_tiles % num_threads != 0 {
            let cur_waves = total_tiles.div_ceil(num_threads);
            let cur_eff = total_tiles * 100 / (cur_waves * num_threads);
            if cur_eff < 75 {
                let mut best = (candidate, cur_eff);
                for waves in (cur_waves + 1)..=(cur_waves + 3) {
                    let target_per_batch = (waves * num_threads).div_ceil(p.b_size).max(1);
                    let next_ts = align16_floor(total_out_pixels.div_ceil(target_per_batch).max(1))
                        .max(min_eff_tile);
                    if next_ts >= candidate {
                        continue;
                    }
                    let next_total = p.b_size * total_out_pixels.div_ceil(next_ts);
                    let next_waves = next_total.div_ceil(num_threads);
                    let next_eff = next_total * 100 / (next_waves * num_threads);
                    if next_eff > best.1 {
                        best = (next_ts, next_eff);
                        if next_eff >= 85 {
                            break;
                        }
                    }
                }
                candidate = best.0;
            }
        }
        candidate
    };

    let num_tiles = total_out_pixels.div_ceil(tile_size);
    let total_tiles = p.b_size * num_tiles;
    let threads_per_tile = if total_tiles < num_threads {
        num_threads.div_ceil(total_tiles).max(1)
    } else {
        1
    };

    let mut dst = alloc_uninit_vec::<T>(total_dst);
    let dst_ptr_addr = dst.as_mut_ptr() as usize;
    let out_batch_stride = p.c_out * total_out_pixels;

    // Flatten `(b_idx, tile_idx)` into a single parallel work dimension with per-worker reusable
    // `col_tile` scratch buffers (avoiding repeated heap allocations across tiles).
    let total_tiles = p.b_size * num_tiles;
    (0..total_tiles).into_par_iter().try_for_each_init(
        || Vec::<T>::new(),
        |col_scratch, work_idx| -> Result<()> {
            let b_idx = work_idx / num_tiles;
            let tile_idx = work_idx % num_tiles;

            let src_batch = b_idx * src_s0;
            let tile_start = tile_idx * tile_size;
            let tile_end = (tile_start + tile_size).min(total_out_pixels);
            let cur_tile = tile_end - tile_start;

            // Check if this tile touches any padded boundary. For multi-row tiles,
            // x spans the full [0, out_w - 1] width rather than just [first_x, last_x].
            let first_y = tile_start / out_w;
            let first_x = tile_start % out_w;
            let last_idx = tile_end - 1;
            let last_y = last_idx / out_w;
            let last_x = last_idx % out_w;
            let min_x = if first_y == last_y { first_x } else { 0 };
            let max_x = if first_y == last_y { last_x } else { out_w - 1 };
            let in_bounds_all = first_y * p.stride >= p.padding
                && last_y * p.stride + (p.k_h - 1) * p.dilation < p.padding + p.i_h
                && min_x * p.stride >= p.padding
                && max_x * p.stride + (p.k_w - 1) * p.dilation < p.padding + p.i_w;
            let needs_zero = !in_bounds_all;

            let need_len = k_size * cur_tile;
            if col_scratch.capacity() < need_len {
                col_scratch.reserve(need_len - col_scratch.len());
            }
            // SAFETY: Either `in_bounds_all` guarantees every element is overwritten below,
            // or `needs_zero` zeroes the active prefix via `resize`/`fill`.
            unsafe { col_scratch.set_len(need_len) };
            if needs_zero {
                col_scratch.fill(T::zero());
            }
            let col_tile = col_scratch.as_mut_slice();

            // Precompute row segments `(local_offset, out_y, out_x0, row_len)` once per tile
            // so inner loops never execute integer division/modulo.
            let mut segments: [(usize, usize, usize, usize); 64] = [(0, 0, 0, 0); 64];
            let mut seg_vec: Vec<(usize, usize, usize, usize)> = Vec::new();
            let num_rows = last_y - first_y + 1;
            let segs: &mut [(usize, usize, usize, usize)] = if num_rows <= segments.len() {
                &mut segments[..num_rows]
            } else {
                seg_vec.resize(num_rows, (0, 0, 0, 0));
                &mut seg_vec[..]
            };
            let mut local_off = 0usize;
            for (r, seg) in segs.iter_mut().enumerate() {
                let out_y = first_y + r;
                let out_x0 = if r == 0 { first_x } else { 0 };
                let out_x1 = if out_y == last_y { last_x + 1 } else { out_w };
                let row_len = out_x1 - out_x0;
                *seg = (local_off, out_y, out_x0, row_len);
                local_off += row_len;
            }

            // Pack col_tile in `[c_in, k_h, k_w, cur_tile]` layout to match native
            // `[c_out, c_in, k_h, k_w]` kernel layout zero-copy.
            let plane_elems = p.k_h * p.k_w * cur_tile;
            let pad = p.padding as isize;
            let i_h = p.i_h as isize;
            let i_w = p.i_w as isize;

            if p.stride == 1 {
                for c_in_idx in 0..p.c_in {
                    let src_c = src_batch + c_in_idx * src_s1;
                    let c_base = c_in_idx * plane_elems;
                    for kh in 0..p.k_h {
                        let kh_dil = (kh * p.dilation) as isize;
                        let kh_base = c_base + kh * p.k_w * cur_tile;
                        for kw in 0..p.k_w {
                            let kw_dil = (kw * p.dilation) as isize;
                            let dst_plane = &mut col_tile
                                [kh_base + kw * cur_tile..kh_base + (kw + 1) * cur_tile];
                            for &(seg_off, out_y, out_x0, row_len) in segs.iter() {
                                let in_y = (out_y as isize) + kh_dil - pad;
                                let dst_row = &mut dst_plane[seg_off..seg_off + row_len];
                                if in_y < 0 || in_y >= i_h {
                                    continue;
                                }
                                let src_row = &inp_buf[src_c + (in_y as usize) * src_s2..];
                                let in_x0 = (out_x0 as isize) + kw_dil - pad;
                                let in_x1 = in_x0 + (row_len as isize);
                                if in_bounds_all {
                                    dst_row
                                        .copy_from_slice(&src_row[in_x0 as usize..in_x1 as usize]);
                                } else if in_x1 > 0 && in_x0 < i_w {
                                    let src_start = in_x0.max(0) as usize;
                                    let src_end = in_x1.min(i_w) as usize;
                                    let dst_start = (src_start as isize - in_x0) as usize;
                                    let copy_len = src_end - src_start;
                                    dst_row[dst_start..dst_start + copy_len]
                                        .copy_from_slice(&src_row[src_start..src_end]);
                                }
                            }
                        }
                    }
                }
            } else {
                let stride = p.stride;
                let dilation = p.dilation;
                for c_in_idx in 0..p.c_in {
                    let src_c = src_batch + c_in_idx * src_s1;
                    let c_base = c_in_idx * plane_elems;
                    for kh in 0..p.k_h {
                        let kh_dil = kh * dilation;
                        let kh_base = c_base + kh * p.k_w * cur_tile;
                        for kw in 0..p.k_w {
                            let kw_dil = kw * dilation;
                            let dst_plane = &mut col_tile
                                [kh_base + kw * cur_tile..kh_base + (kw + 1) * cur_tile];
                            for &(seg_off, out_y, out_x0, row_len) in segs.iter() {
                                let in_y = (out_y * stride + kh_dil) as isize - pad;
                                if in_y < 0 || in_y >= i_h {
                                    continue;
                                }
                                let src_row = &inp_buf[src_c + (in_y as usize) * src_s2..];
                                let dst_row = &mut dst_plane[seg_off..seg_off + row_len];
                                let in_x0 = (out_x0 * stride + kw_dil) as isize - pad;
                                if in_bounds_all {
                                    let base = in_x0 as usize;
                                    if stride == 2 {
                                        for (i, slot) in dst_row.iter_mut().enumerate() {
                                            *slot = src_row[base + i * 2];
                                        }
                                    } else {
                                        for (i, slot) in dst_row.iter_mut().enumerate() {
                                            *slot = src_row[base + i * stride];
                                        }
                                    }
                                } else {
                                    let step = stride as isize;
                                    for (i, slot) in dst_row.iter_mut().enumerate() {
                                        let in_x = in_x0 + (i as isize) * step;
                                        if in_x >= 0 && in_x < i_w {
                                            *slot = src_row[in_x as usize];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let col_layout = Layout::contiguous((k_size, cur_tile));
            let matmul = MatMul((1, p.c_out, cur_tile, k_size));
            // SAFETY: Every `(b_idx, tile_idx)` writes to a disjoint `(b_idx, c_out, tile_start..tile_end)`
            // region of `dst` via raw pointer without creating aliasing `&mut [T]` slices.
            unsafe {
                let dst_ptr = (dst_ptr_addr as *mut T).add(b_idx * out_batch_stride + tile_start);
                matmul.f_into_ptr(
                    &k_flat,
                    &k_layout,
                    col_tile,
                    &col_layout,
                    dst_ptr,
                    out_batch_stride,
                    total_out_pixels,
                    1,
                    threads_per_tile,
                )?;
            }
            Ok(())
        },
    )?;

    Ok(dst)
}

/// General direct convolution impl. Decently fast for small inputs and kernels, but loses to full/tiled gemm.
fn conv2d_direct<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let (inp_s0, inp_s1, inp_s2, inp_s3) = crate::shape::dims4(inp_l.stride())?;
    let k = &k[k_l.start_offset()..];
    let (k_s0, k_s1, k_s2, k_s3) = crate::shape::dims4(k_l.stride())?;
    let (out_h, out_w) = (p.out_h(), p.out_w());

    // Output shape: [b_size, c_out, out_h, out_w].
    let dst = vec![T::zero(); p.b_size * p.c_out * out_h * out_w];

    // Convert NCHW input to NHWC layout for direct convolution.
    let cont_s0 = p.i_h * p.i_w * p.c_in;
    let cont_s1 = p.i_w * p.c_in;
    let cont_s2 = p.c_in;
    let mut inp_cont = vec![T::zero(); p.b_size * p.c_in * p.i_h * p.i_w];
    for b_idx in 0..p.b_size {
        for h_idx in 0..p.i_h {
            for w_idx in 0..p.i_w {
                for c_idx in 0..p.c_in {
                    let src_idx = b_idx * inp_s0 + c_idx * inp_s1 + h_idx * inp_s2 + w_idx * inp_s3;
                    let dst_idx = b_idx * cont_s0 + h_idx * cont_s1 + w_idx * cont_s2 + c_idx;
                    inp_cont[dst_idx] = inp[src_idx]
                }
            }
        }
    }
    let inp_cont_len = inp_cont.len();

    let k_cache: Vec<Vec<T>> = (0..p.c_out)
        .map(|dst_c_idx| {
            (0..p.k_h * p.k_w)
                .flat_map(|kw_kh| {
                    let offset_h = kw_kh / p.k_w;
                    let offset_w = kw_kh % p.k_w;
                    (0..p.c_in).map(move |c_in_idx| {
                        k[dst_c_idx * k_s0 + c_in_idx * k_s1 + offset_h * k_s2 + offset_w * k_s3]
                    })
                })
                .collect()
        })
        .collect();

    for b_idx in 0..p.b_size {
        for offset_h in 0..p.k_h {
            for offset_w in 0..p.k_w {
                let k_offset = offset_h * p.k_w + offset_w;

                (0..p.c_out).into_par_iter().for_each(|dst_c_idx| {
                    let k_cont = &k_cache[dst_c_idx][k_offset * p.c_in..(k_offset + 1) * p.c_in];
                    let base_dst_idx = dst_c_idx * out_w * out_h;
                    let batch_dst_idx = base_dst_idx + b_idx * p.c_out * out_h * out_w;
                    let batch_src_idx = b_idx * cont_s0;

                    for dst_h in 0..out_h {
                        let src_h = p.stride * dst_h + offset_h * p.dilation;
                        if src_h < p.padding || src_h >= p.i_h + p.padding {
                            continue;
                        }
                        let src_h = src_h - p.padding;
                        let h_dst_idx = batch_dst_idx + dst_h * out_w;
                        let h_src_idx = batch_src_idx + src_h * cont_s1;

                        for dst_w in 0..out_w {
                            let src_w = p.stride * dst_w + offset_w * p.dilation;
                            if src_w < p.padding || src_w >= p.i_w + p.padding {
                                continue;
                            }
                            let src_w = src_w - p.padding;
                            let dst_idx = h_dst_idx + dst_w;
                            let inp_idx_1 = h_src_idx + src_w * cont_s2;
                            let inp_idx_2 = (inp_idx_1 + p.c_in).min(inp_cont_len);
                            let inp_cont = &inp_cont[inp_idx_1..inp_idx_2];
                            let mut d = T::zero();
                            unsafe {
                                T::vec_dot(inp_cont.as_ptr(), k_cont.as_ptr(), &mut d, p.c_in);
                                let ptr = dst.as_ptr().add(dst_idx) as *mut T;
                                *ptr += d;
                            }
                        }
                    }
                });
            }
        }
    }

    Ok(dst)
}

#[allow(clippy::uninit_vec)]
fn alloc_uninit_vec<T: WithDType + Copy + 'static>(size: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(size);
    unsafe { v.set_len(size) };
    v
}

/// Full im2col + gemm convolution implementation.
///
/// For large inputs im2col and copy_strided_src for output gets expensive.
fn conv2d_im2col_gemm<T: WithDType + num_traits::Num + Copy + 'static>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    kernel: &[T],
    kernel_l: &Layout,
) -> Result<Vec<T>> {
    let op = Im2Col {
        h_k: p.k_h,
        w_k: p.k_w,
        padding: p.padding,
        stride: p.stride,
        dilation: p.dilation,
    };
    let col = op.f(inp, inp_l)?;
    let b = p.b_size;
    let n = p.c_out;
    let (h_out, w_out) = (p.out_h(), p.out_w());
    let k = op.h_k * op.w_k * p.c_in;
    let m = h_out * w_out;
    let col_l = Layout::contiguous((b, m, k));
    let res: Vec<T> = if kernel_l.is_contiguous() {
        let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_l.start_offset())
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, kernel, &kernel_l)?
    } else {
        // copy_strided_src_ materializes the kernel into kernel_c starting at index 0, so the
        // matmul layout must use offset 0, not the original (strided) kernel's start offset.
        let mut kernel_c = alloc_uninit_vec(kernel_l.shape().elem_count());
        copy_strided_src_(kernel, &mut kernel_c, 0, kernel_l);
        let kernel_l = Layout::contiguous_with_offset((1, n, k), 0)
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, &kernel_c, &kernel_l)?
    };
    let res_l = Layout::contiguous((b, h_out, w_out, p.c_out))
        .transpose(1, 2)?
        .transpose(1, 3)?;
    let mut res_t = alloc_uninit_vec(res_l.shape().elem_count());
    copy_strided_src_(&res, &mut res_t, 0, &res_l);
    Ok(res_t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, IndexOp, Tensor};

    fn deterministic_vec(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 1.25)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conv2d_case(
        in_dims: (usize, usize, usize, usize),
        k_dims: (usize, usize, usize, usize),
        padding: usize,
        stride: usize,
        dilation: usize,
        transpose_inp: bool,
        slice_inp: bool,
        transpose_k: bool,
        tol: f32,
    ) {
        let (b, c_in, h, w) = in_dims;
        let (c_out, c_in_k, kh, kw) = k_dims;
        assert_eq!(c_in, c_in_k);
        let p = crate::conv::ParamsConv2D {
            b_size: b,
            i_h: h,
            i_w: w,
            k_h: kh,
            k_w: kw,
            c_out,
            c_in,
            padding,
            stride,
            dilation,
            cudnn_fwd_algo: None,
        };

        let raw_inp = deterministic_vec(b * c_in * h * w, 1.0);
        let raw_k = deterministic_vec(c_out * c_in * kh * kw, 2.0);

        let (inp_buf, inp_l) = if transpose_inp {
            // Non-contiguous input along spatial dims (NHWC-like strides).
            let l = Layout::contiguous((b, h, w, c_in))
                .transpose(1, 3)
                .unwrap()
                .transpose(2, 3)
                .unwrap();
            let mut buf = vec![0f32; b * c_in * h * w];
            copy_strided_src_(&raw_inp, &mut buf, 0, &l);
            (buf, l)
        } else if slice_inp {
            // Non-contiguous sliced input with non-zero start_offset.
            let full = Tensor::from_vec(
                deterministic_vec((b + 1) * c_in * (h + 2) * (w + 3), 3.0),
                (b + 1, c_in, h + 2, w + 3),
                &Device::Cpu,
            )
            .unwrap();
            let sub = full.i((1..b + 1, .., 1..h + 1, 2..w + 2)).unwrap();
            let (s, l) = sub.storage_and_layout();
            let vec = match &*s {
                crate::Storage::Cpu(c) => c.as_slice::<f32>().unwrap().to_vec(),
                _ => unreachable!(),
            };
            (vec, l.clone())
        } else {
            (raw_inp, Layout::contiguous((b, c_in, h, w)))
        };

        let (k_buf, k_l) = if transpose_k {
            let l = Layout::contiguous((c_out, kh, kw, c_in))
                .transpose(1, 3)
                .unwrap()
                .transpose(2, 3)
                .unwrap();
            let mut buf = vec![0f32; c_out * c_in * kh * kw];
            copy_strided_src_(&raw_k, &mut buf, 0, &l);
            (buf, l)
        } else {
            (raw_k, Layout::contiguous((c_out, c_in, kh, kw)))
        };

        let expected = conv2d_im2col_gemm(&p, &inp_buf, &inp_l, &k_buf, &k_l).unwrap();
        let actual = Conv2D(&p).f(&inp_buf, &inp_l, &k_buf, &k_l).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "mismatch at idx {idx} for in={in_dims:?} k={k_dims:?} pad={padding} stride={stride} dil={dilation}: got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn conv2d_1x1_matches_im2col_gemm() {
        // Identity 1x1: single batch and multi-batch, contiguous and non-contiguous.
        run_conv2d_case(
            (1, 16, 17, 19),
            (24, 16, 1, 1),
            0,
            1,
            1,
            false,
            false,
            false,
            1e-4,
        );
        run_conv2d_case(
            (3, 12, 9, 11),
            (8, 12, 1, 1),
            0,
            1,
            1,
            false,
            false,
            false,
            1e-4,
        );
        run_conv2d_case(
            (2, 8, 10, 7),
            (6, 8, 1, 1),
            0,
            1,
            1,
            true,
            false,
            true,
            1e-4,
        );
        run_conv2d_case(
            (2, 8, 10, 7),
            (6, 8, 1, 1),
            0,
            1,
            1,
            false,
            true,
            false,
            1e-4,
        );
        // Strided, padded, dilated, and non-square 1x1.
        run_conv2d_case(
            (1, 16, 15, 13),
            (12, 16, 1, 1),
            0,
            2,
            1,
            false,
            true,
            false,
            1e-4,
        );
        run_conv2d_case(
            (3, 6, 11, 9),
            (4, 6, 1, 1),
            1,
            2,
            1,
            false,
            false,
            true,
            1e-4,
        );
        run_conv2d_case((2, 4, 9, 9), (3, 4, 1, 1), 1, 1, 2, true, false, true, 1e-4);
        run_conv2d_case(
            (1, 1, 7, 5),
            (1, 1, 1, 1),
            0,
            2,
            1,
            false,
            true,
            false,
            1e-4,
        );
        // Large spatial output where kernel > input (empty output).
        run_conv2d_case(
            (1, 4, 2, 2),
            (3, 4, 1, 1),
            0,
            1,
            3,
            false,
            false,
            false,
            1e-4,
        );
    }

    #[test]
    fn conv2d_tiled_matches_im2col_gemm() {
        // Small single-tile cases (in_bounds_all and padded boundaries).
        run_conv2d_case(
            (1, 8, 7, 9),
            (6, 8, 3, 3),
            0,
            1,
            1,
            false,
            false,
            false,
            1e-4,
        );
        run_conv2d_case(
            (2, 8, 7, 9),
            (6, 8, 3, 3),
            1,
            1,
            1,
            false,
            false,
            false,
            1e-4,
        );
        run_conv2d_case((2, 1, 8, 8), (1, 1, 3, 3), 1, 1, 1, false, true, true, 1e-4);
        // Strided, dilated, asymmetric kernels, and non-contiguous inputs/kernels.
        run_conv2d_case(
            (2, 6, 13, 11),
            (5, 6, 3, 5),
            2,
            2,
            1,
            false,
            true,
            false,
            1e-4,
        );
        run_conv2d_case(
            (1, 4, 15, 17),
            (6, 4, 1, 5),
            2,
            2,
            1,
            false,
            false,
            false,
            1e-4,
        );
        run_conv2d_case(
            (2, 3, 19, 19),
            (4, 3, 5, 3),
            4,
            3,
            3,
            false,
            true,
            true,
            1e-4,
        );
        run_conv2d_case(
            (2, 5, 11, 13),
            (4, 5, 3, 3),
            1,
            1,
            2,
            true,
            false,
            true,
            1e-4,
        );
        // Large multi-tile cases spanning multiple output rows and padded borders.
        run_conv2d_case(
            (1, 32, 32, 32),
            (16, 32, 3, 3),
            1,
            1,
            1,
            false,
            false,
            false,
            1e-3,
        );
        run_conv2d_case(
            (2, 16, 29, 31),
            (12, 16, 3, 3),
            2,
            2,
            1,
            false,
            true,
            false,
            1e-3,
        );
        run_conv2d_case(
            (1, 24, 27, 25),
            (16, 24, 5, 5),
            2,
            1,
            1,
            false,
            false,
            true,
            1e-3,
        );
        // f64 multi-tile verification.
        let p64 = crate::conv::ParamsConv2D {
            b_size: 2,
            i_h: 11,
            i_w: 13,
            k_h: 3,
            k_w: 3,
            c_out: 5,
            c_in: 4,
            padding: 1,
            stride: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let inp64: Vec<f64> = deterministic_vec(2 * 4 * 11 * 13, 0.5)
            .into_iter()
            .map(f64::from)
            .collect();
        let k64: Vec<f64> = deterministic_vec(5 * 4 * 3 * 3, 1.5)
            .into_iter()
            .map(f64::from)
            .collect();
        let inp_l = Layout::contiguous((2, 4, 11, 13));
        let k_l = Layout::contiguous((5, 4, 3, 3));
        let exp64 = conv2d_im2col_gemm(&p64, &inp64, &inp_l, &k64, &k_l).unwrap();
        let act64 = Conv2D(&p64).f(&inp64, &inp_l, &k64, &k_l).unwrap();
        for (&a, &e) in act64.iter().zip(exp64.iter()) {
            assert!(
                (a - e).abs() <= 1e-10,
                "f64 mismatch: got {a}, expected {e}"
            );
        }
    }
}
