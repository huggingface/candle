#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Single-batch (B=1) CPU flash attention kernels. B>1 routes to varlen via mod.rs.

use candle::{Device, Result, Storage, Tensor, WithDType};
use rayon::prelude::*;

use super::dot_f32;
use super::online_softmax::online_softmax_step;

/// Fused softmax(qk^T*scale)v on CPU, B=1 only. Output shape (1, H, S, Dv).
pub fn run_flash_attn_cpu<T>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    softmax_scale: f32,
    max_bias: Option<f32>,
    softcap: Option<f32>,
) -> Result<Tensor>
where
    T: WithDType,
{
    let qshape = q.dims();
    let kshape = k.dims();
    let vshape = v.dims();
    if qshape.len() != 4 || kshape.len() != 4 || vshape.len() != 4 {
        candle::bail!(
            "standard::run_flash_attn_cpu expects 4D tensors (got q={qshape:?}, k={kshape:?}, v={vshape:?})"
        );
    }
    let b = qshape[0];
    if b != 1 {
        candle::bail!(
            "standard::run_flash_attn_cpu is B=1 only (got B={b}). \
             Multi-batch should be routed through the varlen path."
        );
    }
    if kshape[0] != 1 || vshape[0] != 1 {
        candle::bail!(
            "standard::run_flash_attn_cpu expects batch size 1 for k and v (got k={}, v={})",
            kshape[0],
            vshape[0]
        );
    }
    if qshape[3] != kshape[3] {
        candle::bail!(
            "standard::run_flash_attn_cpu head_dim mismatch between q ({}) and k ({})",
            qshape[3],
            kshape[3]
        );
    }
    if kshape[1] != vshape[1] {
        candle::bail!(
            "standard::run_flash_attn_cpu kv_len mismatch between k ({}) and v ({})",
            kshape[1],
            vshape[1]
        );
    }
    let (h, k_h, v_h) = (qshape[2], kshape[2], vshape[2]);
    if k_h == 0 || v_h == 0 || h % k_h != 0 || h % v_h != 0 {
        candle::bail!(
            "standard::run_flash_attn_cpu incompatible head counts (h_q={h}, h_k={k_h}, h_v={v_h})"
        );
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        candle::bail!(
            "standard::run_flash_attn_cpu dtype mismatch (q={:?}, k={:?}, v={:?})",
            q.dtype(),
            k.dtype(),
            v.dtype()
        );
    }
    if let Some(m) = mask {
        if m.dtype() != q.dtype() {
            candle::bail!(
                "standard::run_flash_attn_cpu mask dtype {:?} does not match q dtype {:?}",
                m.dtype(),
                q.dtype()
            );
        }
        let needed = if qshape[1] == 1 {
            kshape[1]
        } else {
            qshape[1] * kshape[1]
        };
        if m.elem_count() < needed {
            candle::bail!(
                "standard::run_flash_attn_cpu mask has {} elements, expected at least {needed}",
                m.elem_count()
            );
        }
    }

    // The kernels index Q and K along the head dimension with stride 1 so dot_f32 can use SIMD.
    // Keep the zero-copy fast path whenever the head dimension is already contiguous, and only
    // materialize when stride[3] != 1 with head_dim > 1.
    let q_cont = if qshape[3] > 1 && q.stride()[3] != 1 {
        Some(q.contiguous()?)
    } else {
        None
    };
    let q = q_cont.as_ref().unwrap_or(q);

    let k_cont = if kshape[3] > 1 && k.stride()[3] != 1 {
        Some(k.contiguous()?)
    } else {
        None
    };
    let k = k_cont.as_ref().unwrap_or(k);

    let (q_guard, q_layout) = q.storage_and_layout();
    let q_data: &[T] = if let Storage::Cpu(cpu) = &*q_guard {
        let data = cpu.as_slice::<T>()?;
        &data[q_layout.start_offset()..]
    } else {
        return Err(candle::Error::Msg("Expected CPU storage for q".into()));
    };
    let (k_guard, k_layout) = k.storage_and_layout();
    let k_data: &[T] = if let Storage::Cpu(cpu) = &*k_guard {
        let data = cpu.as_slice::<T>()?;
        &data[k_layout.start_offset()..]
    } else {
        return Err(candle::Error::Msg("Expected CPU storage for k".into()));
    };
    let (v_guard, v_layout) = v.storage_and_layout();
    let v_data: &[T] = if let Storage::Cpu(cpu) = &*v_guard {
        let data = cpu.as_slice::<T>()?;
        &data[v_layout.start_offset()..]
    } else {
        return Err(candle::Error::Msg("Expected CPU storage for v".into()));
    };
    // Kernel indexes mask as flat 2D (q_pos * kv_len + kv_pos), so force contiguous.
    let mask_cont = mask.map(|m| m.contiguous()).transpose()?;
    let mask_guard = mask_cont.as_ref().map(|m| m.storage_and_layout());
    let mask_data: Option<&[T]> = if let Some((guard, layout)) = &mask_guard {
        if let Storage::Cpu(cpu) = &**guard {
            let data = cpu.as_slice::<T>()?;
            Some(&data[layout.start_offset()..])
        } else {
            return Err(candle::Error::Msg("Expected CPU storage for mask".into()));
        }
    } else {
        None
    };

    let q_stride = q.stride();
    let k_stride = k.stride();
    let v_stride = v.stride();

    let max_bias = max_bias.unwrap_or(0.0);
    let logit_softcap = softcap.unwrap_or(0.0);
    let lean = mask_data.is_none() && max_bias == 0.0 && logit_softcap == 0.0;

    if q.shape().dims()[1] == 1 {
        if lean {
            return flash_attn_decode_lean::<T>(
                q_data,
                k_data,
                v_data,
                q.shape().dims(),
                k.shape().dims(),
                v.shape().dims(),
                q_stride,
                k_stride,
                v_stride,
                softmax_scale,
            );
        }
        return flash_attn_decode::<T>(
            q_data,
            k_data,
            v_data,
            mask_data,
            q.shape().dims(),
            k.shape().dims(),
            v.shape().dims(),
            q_stride,
            k_stride,
            v_stride,
            softmax_scale,
            max_bias,
            logit_softcap,
        );
    }

    if lean {
        return flash_attn_prefill_lean::<T>(
            q_data,
            k_data,
            v_data,
            q.shape().dims(),
            k.shape().dims(),
            v.shape().dims(),
            q_stride,
            k_stride,
            v_stride,
            softmax_scale,
        );
    }
    flash_attn_prefill::<T>(
        q_data,
        k_data,
        v_data,
        mask_data,
        q.shape().dims(),
        k.shape().dims(),
        v.shape().dims(),
        q_stride,
        k_stride,
        v_stride,
        softmax_scale,
        max_bias,
        logit_softcap,
    )
}

#[allow(clippy::too_many_arguments)]
fn flash_attn_decode_lean<T: WithDType>(
    q_data: &[T],
    k_data: &[T],
    v_data: &[T],
    qshape: &[usize],
    kshape: &[usize],
    vshape: &[usize],
    qstride: &[usize],
    kstride: &[usize],
    vstride: &[usize],
    scale: f32,
) -> Result<Tensor> {
    let (h, d) = (qshape[2], qshape[3]);
    let kv_len = kshape[1];
    let k_h = kshape[2];
    let v_h = vshape[2];
    let rk2 = h / k_h;
    let rv2 = h / v_h;
    let dv = vshape[3];
    let v_contiguous = dv <= 1 || vstride[3] == 1;

    let mut out = vec![0f32; h * dv];

    out.par_chunks_mut(dv).enumerate().for_each_init(
        || vec![0f32; dv],
        |acc, (h_i, out_chunk)| {
            let k_head = h_i / rk2;
            let v_head = h_i / rv2;

            let q_base = h_i * qstride[2];
            let q_row = &q_data[q_base..q_base + d];

            acc.fill(0.0);
            let mut m = f32::NEG_INFINITY;
            let mut ssum = 0.0f32;

            for kv_pos in 0..kv_len {
                let k_base = kv_pos * kstride[1] + k_head * kstride[2];
                let k_row = &k_data[k_base..k_base + d];

                let score = dot_f32(q_row, k_row) * scale;

                let v_base = kv_pos * vstride[1] + v_head * vstride[2];

                online_softmax_step(score, &mut m, &mut ssum, acc, |acc, w| {
                    if v_contiguous {
                        let v_row = &v_data[v_base..v_base + dv];
                        for d_i in 0..dv {
                            acc[d_i] += v_row[d_i].to_f64() as f32 * w;
                        }
                    } else {
                        for d_i in 0..dv {
                            acc[d_i] += v_data[v_base + d_i * vstride[3]].to_f64() as f32 * w;
                        }
                    }
                });
            }

            let inv_s = if ssum > 0.0 { 1.0 / ssum } else { 0.0 };
            for (out_v, acc_v) in out_chunk.iter_mut().zip(acc.iter()) {
                *out_v = *acc_v * inv_s;
            }
        },
    );

    Tensor::from_vec(out, (1usize, h, 1usize, dv), &Device::Cpu)
}

#[allow(clippy::too_many_arguments)]
fn flash_attn_decode<T: WithDType>(
    q_data: &[T],
    k_data: &[T],
    v_data: &[T],
    mask_vec: Option<&[T]>,
    qshape: &[usize],
    kshape: &[usize],
    vshape: &[usize],
    qstride: &[usize],
    kstride: &[usize],
    vstride: &[usize],
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
) -> Result<Tensor> {
    let (h, d) = (qshape[2], qshape[3]);
    let kv_len = kshape[1];
    let k_h = kshape[2];
    let v_h = vshape[2];
    let rk2 = h / k_h;
    let rv2 = h / v_h;
    let dv = vshape[3];

    let n2 = if h == 0 {
        1
    } else {
        2_usize.pow((h as f32).log2().ceil() as u32)
    };

    let (scale_pre, do_softcap) = if logit_softcap != 0.0 {
        (scale / logit_softcap, true)
    } else {
        (scale, false)
    };

    let v_contiguous = dv <= 1 || vstride[3] == 1;

    let mut out = vec![0f32; h * dv];

    out.par_chunks_mut(dv).enumerate().for_each_init(
        || vec![0f32; dv],
        |acc, (h_i, out_chunk)| {
            let slope = if max_bias > 0.0 {
                2.0f32.powf(-max_bias * ((h_i + 1) as f32) / n2 as f32)
            } else {
                1.0
            };

            let k_head = h_i / rk2;
            let v_head = h_i / rv2;

            let q_base = h_i * qstride[2];
            let q_row = &q_data[q_base..q_base + d];

            acc.fill(0.0);
            let mut m = f32::NEG_INFINITY;
            let mut ssum = 0.0f32;

            for kv_pos in 0..kv_len {
                let mv = if let Some(mv_vec) = mask_vec {
                    let mval = mv_vec[kv_pos];
                    slope * mval.to_f64() as f32
                } else {
                    0.0
                };
                if mv == f32::NEG_INFINITY {
                    continue;
                }

                let k_base = kv_pos * kstride[1] + k_head * kstride[2];
                let k_row = &k_data[k_base..k_base + d];

                let mut score = dot_f32(q_row, k_row) * scale_pre;
                if do_softcap {
                    score = logit_softcap * score.tanh();
                }
                score += mv;

                let v_base = kv_pos * vstride[1] + v_head * vstride[2];

                online_softmax_step(score, &mut m, &mut ssum, acc, |acc, w| {
                    if v_contiguous {
                        let v_row = &v_data[v_base..v_base + dv];
                        for d_i in 0..dv {
                            acc[d_i] += v_row[d_i].to_f64() as f32 * w;
                        }
                    } else {
                        for d_i in 0..dv {
                            acc[d_i] += v_data[v_base + d_i * vstride[3]].to_f64() as f32 * w;
                        }
                    }
                });
            }

            let inv_s = if ssum > 0.0 { 1.0 / ssum } else { 0.0 };
            for (out_v, acc_v) in out_chunk.iter_mut().zip(acc.iter()) {
                *out_v = *acc_v * inv_s;
            }
        },
    );

    Tensor::from_vec(out, (1usize, h, 1usize, dv), &Device::Cpu)
}

#[allow(clippy::too_many_arguments)]
fn flash_attn_prefill_lean<T: WithDType>(
    q_data: &[T],
    k_data: &[T],
    v_data: &[T],
    qshape: &[usize],
    kshape: &[usize],
    vshape: &[usize],
    qstride: &[usize],
    kstride: &[usize],
    vstride: &[usize],
    scale: f32,
) -> Result<Tensor> {
    let (q_len, h, d) = (qshape[1], qshape[2], qshape[3]);
    let kv_len = kshape[1];
    let k_h = kshape[2];
    let v_h = vshape[2];
    let rk2 = h / k_h;
    let rv2 = h / v_h;
    let dv = vshape[3];
    let v_contiguous = dv <= 1 || vstride[3] == 1;

    let mut out = vec![0f32; h * q_len * dv];

    out.par_chunks_mut(dv)
        .with_min_len(64)
        .enumerate()
        .for_each_init(
            || vec![0f32; dv],
            |acc, (row_idx, out_chunk)| {
                let h_i = row_idx / q_len;
                let q_pos = row_idx % q_len;

                let k_head = h_i / rk2;
                let v_head = h_i / rv2;

                let q_base = q_pos * qstride[1] + h_i * qstride[2];
                let q_row = &q_data[q_base..q_base + d];

                acc.fill(0.0);
                let mut m = f32::NEG_INFINITY;
                let mut ssum = 0.0f32;

                for kv_pos in 0..kv_len {
                    let k_base = kv_pos * kstride[1] + k_head * kstride[2];
                    let k_row = &k_data[k_base..k_base + d];

                    let score = dot_f32(q_row, k_row) * scale;

                    let v_base = kv_pos * vstride[1] + v_head * vstride[2];

                    online_softmax_step(score, &mut m, &mut ssum, acc, |acc, w| {
                        if v_contiguous {
                            let v_row = &v_data[v_base..v_base + dv];
                            for d_i in 0..dv {
                                acc[d_i] += v_row[d_i].to_f64() as f32 * w;
                            }
                        } else {
                            for d_i in 0..dv {
                                acc[d_i] += v_data[v_base + d_i * vstride[3]].to_f64() as f32 * w;
                            }
                        }
                    });
                }

                let inv_s = if ssum > 0.0 { 1.0 / ssum } else { 0.0 };
                for (out_v, acc_v) in out_chunk.iter_mut().zip(acc.iter()) {
                    *out_v = *acc_v * inv_s;
                }
            },
        );

    Tensor::from_vec(out, (1usize, h, q_len, dv), &Device::Cpu)
}

#[allow(clippy::too_many_arguments)]
fn flash_attn_prefill<T: WithDType>(
    q_data: &[T],
    k_data: &[T],
    v_data: &[T],
    mask_vec: Option<&[T]>,
    qshape: &[usize],
    kshape: &[usize],
    vshape: &[usize],
    qstride: &[usize],
    kstride: &[usize],
    vstride: &[usize],
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
) -> Result<Tensor> {
    let (q_len, h, d) = (qshape[1], qshape[2], qshape[3]);
    let kv_len = kshape[1];
    let k_h = kshape[2];
    let v_h = vshape[2];
    let rk2 = h / k_h;
    let rv2 = h / v_h;
    let dv = vshape[3];

    let n2 = if h == 0 {
        1
    } else {
        2_usize.pow((h as f32).log2().ceil() as u32)
    };

    let (scale_pre, do_softcap) = if logit_softcap != 0.0 {
        (scale / logit_softcap, true)
    } else {
        (scale, false)
    };

    let v_contiguous = dv <= 1 || vstride[3] == 1;

    let mut out = vec![0f32; h * q_len * dv];

    out.par_chunks_mut(dv)
        .with_min_len(64)
        .enumerate()
        .for_each_init(
            || vec![0f32; dv],
            |acc, (row_idx, out_chunk)| {
                let h_i = row_idx / q_len;
                let q_pos = row_idx % q_len;

                let slope = if max_bias > 0.0 {
                    2.0f32.powf(-max_bias * ((h_i + 1) as f32) / n2 as f32)
                } else {
                    1.0
                };

                let k_head = h_i / rk2;
                let v_head = h_i / rv2;

                let q_base = q_pos * qstride[1] + h_i * qstride[2];
                let q_row = &q_data[q_base..q_base + d];

                acc.fill(0.0);
                let mut m = f32::NEG_INFINITY;
                let mut ssum = 0.0f32;

                for kv_pos in 0..kv_len {
                    let mv = if let Some(mv_vec) = mask_vec {
                        let mval = mv_vec[q_pos * kv_len + kv_pos];
                        slope * mval.to_f64() as f32
                    } else {
                        0.0
                    };
                    if mv == f32::NEG_INFINITY {
                        continue;
                    }

                    let k_base = kv_pos * kstride[1] + k_head * kstride[2];
                    let k_row = &k_data[k_base..k_base + d];

                    let mut score = dot_f32(q_row, k_row) * scale_pre;
                    if do_softcap {
                        score = logit_softcap * score.tanh();
                    }
                    score += mv;

                    let v_base = kv_pos * vstride[1] + v_head * vstride[2];

                    online_softmax_step(score, &mut m, &mut ssum, acc, |acc, w| {
                        if v_contiguous {
                            let v_row = &v_data[v_base..v_base + dv];
                            for d_i in 0..dv {
                                acc[d_i] += v_row[d_i].to_f64() as f32 * w;
                            }
                        } else {
                            for d_i in 0..dv {
                                acc[d_i] += v_data[v_base + d_i * vstride[3]].to_f64() as f32 * w;
                            }
                        }
                    });
                }

                let inv_s = if ssum > 0.0 { 1.0 / ssum } else { 0.0 };
                for (out_v, acc_v) in out_chunk.iter_mut().zip(acc.iter()) {
                    *out_v = *acc_v * inv_s;
                }
            },
        );

    Tensor::from_vec(out, (1usize, h, q_len, dv), &Device::Cpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::DType;

    fn reference_sdpa(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f32,
        max_bias: Option<f32>,
        softcap: Option<f32>,
    ) -> Result<Tensor> {
        let (_b, q_len, h, _d) = q.dims4()?;
        let (_bk, kv_len, k_h, _dk) = k.dims4()?;
        let dv = v.dims()[3];
        let q_ref = q.contiguous()?.transpose(1, 2)?; // (1, H, S, D)
        let k_ref = k.contiguous()?.transpose(1, 2)?; // (1, KV_H, KV_S, D)
        let v_ref = v.contiguous()?.transpose(1, 2)?; // (1, KV_H, KV_S, Dv)

        let k_ref = if k_h == h {
            k_ref
        } else {
            let reps = h / k_h;
            k_ref
                .reshape((1, k_h, 1, kv_len, _dk))?
                .broadcast_as((1, k_h, reps, kv_len, _dk))?
                .reshape((1, h, kv_len, _dk))?
        };
        let v_ref = if k_h == h {
            v_ref
        } else {
            let reps = h / k_h;
            v_ref
                .reshape((1, k_h, 1, kv_len, dv))?
                .broadcast_as((1, k_h, reps, kv_len, dv))?
                .reshape((1, h, kv_len, dv))?
        };

        let mut att = (q_ref * scale as f64)?.matmul(&k_ref.t()?)?;
        if let Some(sc) = softcap {
            if sc != 0.0 {
                att = ((att / sc as f64)?.tanh()? * sc as f64)?;
            }
        }
        if let Some(m) = mask {
            let m4 = if m.rank() == 1 {
                m.reshape((1, 1, 1, kv_len))?
            } else if m.rank() == 2 {
                m.reshape((1, 1, q_len, kv_len))?
            } else if m.rank() == 3 {
                m.unsqueeze(0)?
            } else {
                m.clone()
            };
            let m_f32 = m4.to_dtype(DType::F32)?;
            let biased = if let Some(mb) = max_bias {
                if mb > 0.0 {
                    let n2 = if h == 0 {
                        1
                    } else {
                        2_usize.pow((h as f32).log2().ceil() as u32)
                    };
                    let slopes: Vec<f32> = (0..h)
                        .map(|hi| 2.0f32.powf(-mb * ((hi + 1) as f32) / n2 as f32))
                        .collect();
                    let slopes = Tensor::from_vec(slopes, (1, h, 1, 1), q.device())?;
                    slopes.broadcast_mul(&m_f32)?
                } else {
                    m_f32
                }
            } else {
                m_f32
            };
            att = att.broadcast_add(&biased)?;
        }
        let probs = crate::ops::softmax_last_dim(&att)?;
        probs.matmul(&v_ref)
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, tol: f32, label: &str) {
        assert_eq!(
            actual.dims(),
            expected.dims(),
            "{label}: shape mismatch {:?} vs {:?}",
            actual.dims(),
            expected.dims()
        );
        let a: Vec<f32> = actual
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let e: Vec<f32> = expected
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let max_diff = a
            .iter()
            .zip(e.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < tol,
            "{label}: max_diff={max_diff:.6e} >= tol={tol:.6e}"
        );
    }

    fn deterministic_tensor(dims: &[usize], seed: f32) -> Tensor {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.41 + seed).sin()) * 0.8)
            .collect();
        Tensor::from_vec(data, dims, &Device::Cpu).unwrap()
    }

    #[test]
    fn standard_handles_non_contiguous_qk_head_stride() -> Result<()> {
        let scale = 1.0 / 8.0_f32.sqrt();

        // Decode (S=1) and Prefill (S=5) with transposed head_dim stride: (1, S, D, H) -> (1, S, H, D)
        for &q_len in &[1usize, 5usize] {
            let (h, kv_len, d) = (4, 7, 8);
            let q_base = deterministic_tensor(&[1, q_len, d, h], 0.3);
            let k_base = deterministic_tensor(&[1, kv_len, d, h], 1.7);
            let v_base = deterministic_tensor(&[1, kv_len, d, h], 2.9);

            let q_nc = q_base.transpose(2, 3)?; // stride[3] = h != 1
            let k_nc = k_base.transpose(2, 3)?; // stride[3] = h != 1
            let v_nc = v_base.transpose(2, 3)?;
            assert_ne!(q_nc.stride()[3], 1);
            assert_ne!(k_nc.stride()[3], 1);

            let q_c = q_nc.contiguous()?;
            let k_c = k_nc.contiguous()?;
            let v_c = v_nc.contiguous()?;

            let mask = Tensor::from_vec(
                (0..q_len * kv_len)
                    .map(|i| {
                        if i % 5 == 0 {
                            f32::NEG_INFINITY
                        } else {
                            -((i % kv_len) as f32) - 0.25
                        }
                    })
                    .collect::<Vec<_>>(),
                (1, 1, q_len, kv_len),
                &Device::Cpu,
            )?;

            for (label, m_opt, mb, sc) in [
                ("lean", None, None, None),
                ("masked_alibi_softcap", Some(&mask), Some(4.0), Some(15.0)),
            ] {
                let out_nc = run_flash_attn_cpu::<f32>(&q_nc, &k_nc, &v_nc, m_opt, scale, mb, sc)?;
                let out_c = run_flash_attn_cpu::<f32>(&q_c, &k_c, &v_c, m_opt, scale, mb, sc)?;
                let expected = reference_sdpa(&q_c, &k_c, &v_c, m_opt, scale, mb, sc)?;
                assert_close(&out_nc, &out_c, 1e-5, &format!("{label}_q{q_len}_nc_vs_c"));
                assert_close(
                    &out_nc,
                    &expected,
                    1e-5,
                    &format!("{label}_q{q_len}_nc_vs_ref"),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn standard_supports_asymmetric_value_head_dim_dv() -> Result<()> {
        for &(q_len, d, dv) in &[
            (1usize, 16usize, 8usize),
            (1, 8, 16),
            (5, 16, 6),
            (4, 6, 12),
        ] {
            let (h, kv_len) = (4, 7);
            let scale = 1.0 / (d as f32).sqrt();
            let q = deterministic_tensor(&[1, h, q_len, d], 0.5).transpose(1, 2)?;
            let k = deterministic_tensor(&[1, h, kv_len, d], 1.3).transpose(1, 2)?;
            let v = deterministic_tensor(&[1, h, kv_len, dv], 2.1).transpose(1, 2)?;

            let mask = Tensor::from_vec(
                (0..q_len * kv_len)
                    .map(|i| if i % 4 == 0 { f32::NEG_INFINITY } else { 0.0 })
                    .collect::<Vec<_>>(),
                (1, 1, q_len, kv_len),
                &Device::Cpu,
            )?;

            let out_lean = run_flash_attn_cpu::<f32>(&q, &k, &v, None, scale, None, None)?;
            let exp_lean = reference_sdpa(&q, &k, &v, None, scale, None, None)?;
            assert_close(
                &out_lean,
                &exp_lean,
                1e-5,
                &format!("asymmetric_dv_lean_q{q_len}_d{d}_dv{dv}"),
            );

            let out_masked =
                run_flash_attn_cpu::<f32>(&q, &k, &v, Some(&mask), scale, Some(2.0), Some(20.0))?;
            let exp_masked = reference_sdpa(&q, &k, &v, Some(&mask), scale, Some(2.0), Some(20.0))?;
            assert_close(
                &out_masked,
                &exp_masked,
                1e-5,
                &format!("asymmetric_dv_masked_q{q_len}_d{d}_dv{dv}"),
            );
        }
        Ok(())
    }

    #[test]
    fn standard_rejects_invalid_shapes_and_short_mask() -> Result<()> {
        let dev = &Device::Cpu;
        let q = Tensor::zeros((1, 2, 4, 8), DType::F32, dev)?;
        let k = Tensor::zeros((1, 5, 2, 8), DType::F32, dev)?;
        let v = Tensor::zeros((1, 5, 2, 8), DType::F32, dev)?;

        // Head dim mismatch between Q and K.
        let k_bad_d = Tensor::zeros((1, 5, 2, 4), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(&q, &k_bad_d, &v, None, 0.25, None, None).is_err());

        // KV sequence length mismatch between K and V.
        let v_bad_len = Tensor::zeros((1, 3, 2, 8), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(&q, &k, &v_bad_len, None, 0.25, None, None).is_err());

        // Non-divisible GQA head counts.
        let k_bad_h = Tensor::zeros((1, 5, 3, 8), DType::F32, dev)?;
        let v_bad_h = Tensor::zeros((1, 5, 3, 8), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(&q, &k_bad_h, &v_bad_h, None, 0.25, None, None).is_err());

        // Non-1 batch size on K or V.
        let k_bad_b = Tensor::zeros((2, 5, 2, 8), DType::F32, dev)?;
        let v_bad_b = Tensor::zeros((2, 5, 2, 8), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(&q, &k_bad_b, &v_bad_b, None, 0.25, None, None).is_err());

        // Mask too small for decode and prefill.
        let short_mask_decode = Tensor::zeros((2,), DType::F32, dev)?;
        let q_dec = Tensor::zeros((1, 1, 4, 8), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(
            &q_dec,
            &k,
            &v,
            Some(&short_mask_decode),
            0.25,
            None,
            None
        )
        .is_err());
        let short_mask_prefill = Tensor::zeros((2 * 5 - 1,), DType::F32, dev)?;
        assert!(
            run_flash_attn_cpu::<f32>(&q, &k, &v, Some(&short_mask_prefill), 0.25, None, None)
                .is_err()
        );

        // Wrong rank (3D) rejected cleanly instead of panicking.
        let q3 = Tensor::zeros((1, 4, 8), DType::F32, dev)?;
        assert!(run_flash_attn_cpu::<f32>(&q3, &k, &v, None, 0.25, None, None).is_err());

        Ok(())
    }

    #[test]
    fn standard_gqa_asymmetric_dv_and_half_dtypes() -> Result<()> {
        let (h_q, h_kv, q_len, kv_len, d, dv) = (8, 2, 3, 5, 16, 10);
        let scale = 1.0 / (d as f32).sqrt();

        // Transposed Q/K/V with GQA and asymmetric Dv in f16 and bf16.
        let q_f32 = deterministic_tensor(&[1, q_len, d, h_q], 0.7).transpose(2, 3)?;
        let k_f32 = deterministic_tensor(&[1, kv_len, d, h_kv], 1.9).transpose(2, 3)?;
        let v_f32 = deterministic_tensor(&[1, kv_len, dv, h_kv], 3.1).transpose(2, 3)?;

        let expected = reference_sdpa(&q_f32, &k_f32, &v_f32, None, scale, None, None)?;

        let q_f16 = q_f32.to_dtype(DType::F16)?;
        let k_f16 = k_f32.to_dtype(DType::F16)?;
        let v_f16 = v_f32.to_dtype(DType::F16)?;
        let y_f16 =
            run_flash_attn_cpu::<half::f16>(&q_f16, &k_f16, &v_f16, None, scale, None, None)?;
        assert_close(&y_f16, &expected, 5e-3, "gqa_asymmetric_dv_f16");

        let q_bf16 = q_f32.to_dtype(DType::BF16)?;
        let k_bf16 = k_f32.to_dtype(DType::BF16)?;
        let v_bf16 = v_f32.to_dtype(DType::BF16)?;
        let y_bf16 =
            run_flash_attn_cpu::<half::bf16>(&q_bf16, &k_bf16, &v_bf16, None, scale, None, None)?;
        assert_close(&y_bf16, &expected, 2e-2, "gqa_asymmetric_dv_bf16");

        // Zero kv_len returns zeros of shape (1, H, S, Dv) cleanly.
        let k_empty = Tensor::zeros((1, 0, h_kv, d), DType::F32, &Device::Cpu)?;
        let v_empty = Tensor::zeros((1, 0, h_kv, dv), DType::F32, &Device::Cpu)?;
        let out_empty =
            run_flash_attn_cpu::<f32>(&q_f32, &k_empty, &v_empty, None, scale, None, None)?;
        assert_eq!(out_empty.dims(), &[1, h_q, q_len, dv]);
        Ok(())
    }
}
