//! Ascend CANN backend parity verification binary for `candle-core`.
//!
//! Compares every `BackendStorage` / `BackendDevice` primitive plus 3 representative model blocks
//! (Llama/Qwen text-gen, BERT/MiniLM embedding, Whisper conv1d encoder) on `Device::new_cann(0)`
//! against `Device::Cpu` (`F32`, `cosine >= 0.9995`, exact match for discrete/cmp/index outputs),
//! followed by a 10-round HBM leak check (`<= 1%` drift).

use std::process::ExitCode;

use candle_core::{DType, Device, Result, Tensor, D};

struct Report {
    passed: usize,
    failed: Vec<String>,
}

impl Report {
    fn new() -> Self {
        Self {
            passed: 0,
            failed: Vec::new(),
        }
    }

    fn record(&mut self, name: &str, res: Result<()>) {
        match res {
            Ok(()) => {
                self.passed += 1;
            }
            Err(e) => {
                let msg = e.to_string().replace('\n', " | ");
                self.failed.push(format!("{name}: {msg}"));
            }
        }
    }

    fn total(&self) -> usize {
        self.passed + self.failed.len()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = (xf - yf).abs();
        if d > max_err {
            max_err = d;
        }
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    };
    (cos, max_err)
}

fn assert_close(name: &str, got: &Tensor, expected: &Tensor, tol: f64) -> Result<()> {
    if got.dims() != expected.dims() {
        candle_core::bail!("{name}: shape mismatch {:?} vs {:?}", got.dims(), expected.dims());
    }
    let gv = got.flatten_all()?.to_vec1::<f32>()?;
    let ev = expected.flatten_all()?.to_vec1::<f32>()?;
    let (cos, max_err) = cosine_and_max_err(&gv, &ev);
    let ok = max_err.is_finite() && cos.is_finite() && (cos >= 0.9995 || max_err <= tol) && max_err <= tol.max(5e-2);
    if !ok {
        candle_core::bail!("{name}: cos={cos:.6} max_err={max_err:.6}");
    }
    Ok(())
}

fn assert_exact_u8(name: &str, got: &Tensor, expected: &Tensor) -> Result<()> {
    let gv = got.flatten_all()?.to_vec1::<u8>()?;
    let ev = expected.flatten_all()?.to_vec1::<u8>()?;
    if gv != ev {
        candle_core::bail!("{name}: got {gv:?} expected {ev:?}");
    }
    Ok(())
}

fn assert_exact_u32(name: &str, got: &Tensor, expected: &Tensor) -> Result<()> {
    let gv = got.flatten_all()?.to_vec1::<u32>()?;
    let ev = expected.flatten_all()?.to_vec1::<u32>()?;
    if gv != ev {
        candle_core::bail!("{name}: got {gv:?} expected {ev:?}");
    }
    Ok(())
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = ((s.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 40) as f32 / (1u32 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn det_tensor(shape: &[usize], seed: u64, scale: f32, dev: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    Tensor::from_vec(det_vec(n, seed, scale), shape, dev)
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.sqr()?;
    let mean = sq.mean_keepdim(D::Minus1)?;
    let denom = (mean + eps)?.sqrt()?;
    x.broadcast_div(&denom)?.broadcast_mul(gamma)
}

fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = (var + eps)?.sqrt()?;
    centered
        .broadcast_div(&denom)?
        .broadcast_mul(gamma)?
        .broadcast_add(beta)
}

fn run_text_gen_block(dev: &Device) -> Result<(Tensor, u32)> {
    let (b, seq, d, heads, kv_heads, hd) = (1, 4, 16, 2, 1, 8);
    let x = det_tensor(&[b, seq, d], 101, 0.5, dev)?;
    let gn1 = Tensor::ones(&[d], DType::F32, dev)?;
    let gn2 = Tensor::ones(&[d], DType::F32, dev)?;
    let wq = det_tensor(&[d, heads * hd], 102, 0.25, dev)?;
    let wk = det_tensor(&[d, kv_heads * hd], 103, 0.25, dev)?;
    let wv = det_tensor(&[d, kv_heads * hd], 104, 0.25, dev)?;
    let wo = det_tensor(&[heads * hd, d], 105, 0.25, dev)?;
    let wg = det_tensor(&[d, 24], 106, 0.25, dev)?;
    let wu = det_tensor(&[d, 24], 107, 0.25, dev)?;
    let wd = det_tensor(&[24, d], 108, 0.25, dev)?;
    let lm_head = det_tensor(&[d, 32], 109, 0.25, dev)?;

    let h = rms_norm(&x, &gn1, 1e-5)?.reshape((b * seq, d))?;
    let q = h.matmul(&wq)?.reshape((b, seq, heads, hd))?.transpose(1, 2)?.contiguous()?;
    let k = h.matmul(&wk)?.reshape((b, seq, kv_heads, hd))?.transpose(1, 2)?;
    let v = h.matmul(&wv)?.reshape((b, seq, kv_heads, hd))?.transpose(1, 2)?;
    // GQA repeat 1 -> 2
    let k = Tensor::cat(&[&k, &k], 1)?.contiguous()?;
    let v = Tensor::cat(&[&v, &v], 1)?.contiguous()?;
    // RoPE on last dim using cos/sin split
    let cos = det_tensor(&[1, 1, seq, hd], 110, 0.8, dev)?;
    let sin = det_tensor(&[1, 1, seq, hd], 111, 0.5, dev)?;
    let q = (q.broadcast_mul(&cos)? + q.neg()?.broadcast_mul(&sin)?)?;
    let k = (k.broadcast_mul(&cos)? + k.neg()?.broadcast_mul(&sin)?)?;

    let scale = 1.0 / (hd as f64).sqrt();
    let att = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
    let att_max = att.max_keepdim(D::Minus1)?;
    let exp_a = att.broadcast_sub(&att_max)?.exp()?;
    let probs = exp_a.broadcast_div(&exp_a.sum_keepdim(D::Minus1)?)?;
    let ctx = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b * seq, heads * hd))?;
    let attn_out = ctx.matmul(&wo)?.reshape((b, seq, d))?;
    let x = (x + attn_out)?;

    let h2 = rms_norm(&x, &gn2, 1e-5)?.reshape((b * seq, d))?;
    let ffn = (h2.matmul(&wg)?.silu()? * h2.matmul(&wu)?)?.matmul(&wd)?.reshape((b, seq, d))?;
    let out = (x + ffn)?;
    let last = out.narrow(1, seq - 1, 1)?.reshape((1, d))?;
    let logits = last.matmul(&lm_head)?;
    let tok = logits.argmax_keepdim(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
    Ok((logits, tok))
}

fn run_embedding_block(dev: &Device) -> Result<Tensor> {
    let (b, seq, d) = (2, 5, 16);
    let x = det_tensor(&[b, seq, d], 201, 0.5, dev)?;
    let g = Tensor::ones(&[d], DType::F32, dev)?;
    let beta = Tensor::zeros(&[d], DType::F32, dev)?;
    let w1 = det_tensor(&[d, 32], 202, 0.25, dev)?;
    let w2 = det_tensor(&[32, d], 203, 0.25, dev)?;

    let h = layer_norm(&x, &g, &beta, 1e-5)?;
    let h = h.reshape((b * seq, d))?.matmul(&w1)?.gelu()?.matmul(&w2)?.reshape((b, seq, d))?;
    let h = layer_norm(&(x + h)?, &g, &beta, 1e-5)?;
    let pooled = h.sum_keepdim(1)?.affine(1.0 / seq as f64, 0.0)?.reshape((b, d))?;
    let norm = pooled.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    pooled.broadcast_div(&norm)
}

fn run_whisper_encoder_block(dev: &Device) -> Result<Tensor> {
    let (b, n_mels, frames, d) = (1, 8, 16, 16);
    let mel = det_tensor(&[b, n_mels, frames], 301, 0.5, dev)?;
    let c1w = det_tensor(&[d, n_mels, 3], 302, 0.2, dev)?;
    let c2w = det_tensor(&[d, d, 3], 303, 0.2, dev)?;
    let g = Tensor::ones(&[d], DType::F32, dev)?;
    let beta = Tensor::zeros(&[d], DType::F32, dev)?;
    let wq = det_tensor(&[d, d], 304, 0.2, dev)?;
    let wk = det_tensor(&[d, d], 305, 0.2, dev)?;
    let wv = det_tensor(&[d, d], 306, 0.2, dev)?;
    let wo = det_tensor(&[d, d], 307, 0.2, dev)?;

    let h = mel.conv1d(&c1w, 1, 1, 1, 1)?.gelu()?;
    let h = h.conv1d(&c2w, 1, 2, 1, 1)?.gelu()?;
    let h = h.transpose(1, 2)?.contiguous()?; // [b, frames/2, d]
    let seq = h.dim(1)?;
    let n = layer_norm(&h, &g, &beta, 1e-5)?.reshape((b * seq, d))?;
    let q = n.matmul(&wq)?.reshape((b, seq, d))?;
    let k = n.matmul(&wk)?.reshape((b, seq, d))?;
    let v = n.matmul(&wv)?.reshape((b, seq, d))?;
    let att = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * (1.0 / (d as f64).sqrt()))?;
    let amax = att.max_keepdim(D::Minus1)?;
    let ex = att.broadcast_sub(&amax)?.exp()?;
    let probs = ex.broadcast_div(&ex.sum_keepdim(D::Minus1)?)?;
    let ctx = probs.matmul(&v)?.reshape((b * seq, d))?.matmul(&wo)?.reshape((b, seq, d))?;
    h + ctx
}

fn run_all(cann: &Device) -> (Report, Option<String>) {
    let cpu = Device::Cpu;
    let mut rep = Report::new();

    // 1. Unary (19)
    let u_gen_c = Tensor::from_vec(vec![-2.3f32, -1.5, -0.3, 0.2, 0.9, 1.7, 2.5, 3.2], (2, 4), &cpu).unwrap();
    let u_pos_c = Tensor::from_vec(vec![0.3f32, 0.8, 1.5, 2.4, 3.1, 4.0, 5.2, 6.7], (2, 4), &cpu).unwrap();
    let u_gen_n = u_gen_c.to_device(cann).unwrap();
    let u_pos_n = u_pos_c.to_device(cann).unwrap();
    macro_rules! check_un {
        ($name:literal, $c:expr, $n:expr, $op:ident) => {
            rep.record($name, (|| assert_close($name, &$n.$op()?, &$c.$op()?, 1e-3))());
        };
    }
    check_un!("unary_exp", u_gen_c, u_gen_n, exp);
    check_un!("unary_log", u_pos_c, u_pos_n, log);
    check_un!("unary_sin", u_gen_c, u_gen_n, sin);
    check_un!("unary_cos", u_gen_c, u_gen_n, cos);
    check_un!("unary_abs", u_gen_c, u_gen_n, abs);
    check_un!("unary_neg", u_gen_c, u_gen_n, neg);
    check_un!("unary_recip", u_pos_c, u_pos_n, recip);
    check_un!("unary_sqr", u_gen_c, u_gen_n, sqr);
    check_un!("unary_sqrt", u_pos_c, u_pos_n, sqrt);
    check_un!("unary_gelu", u_gen_c, u_gen_n, gelu);
    check_un!("unary_gelu_erf", u_gen_c, u_gen_n, gelu_erf);
    check_un!("unary_erf", u_gen_c, u_gen_n, erf);
    check_un!("unary_relu", u_gen_c, u_gen_n, relu);
    check_un!("unary_silu", u_gen_c, u_gen_n, silu);
    check_un!("unary_tanh", u_gen_c, u_gen_n, tanh);
    check_un!("unary_floor", u_gen_c, u_gen_n, floor);
    check_un!("unary_ceil", u_gen_c, u_gen_n, ceil);
    check_un!("unary_round", u_gen_c, u_gen_n, round);
    check_un!("unary_sign", u_gen_c, u_gen_n, sign);

    // 2. Binary (6)
    let a_c = det_tensor(&[2, 4], 11, 2.0, &cpu).unwrap();
    let b_c = Tensor::from_vec(vec![0.5f32, -1.2, 2.0, 1.5, -0.7, 3.0, 0.8, -2.1], (2, 4), &cpu).unwrap();
    let a_n = a_c.to_device(cann).unwrap();
    let b_n = b_c.to_device(cann).unwrap();
    macro_rules! check_bin {
        ($name:literal, $op:ident) => {
            rep.record($name, (|| assert_close($name, &a_n.$op(&b_n)?, &a_c.$op(&b_c)?, 1e-3))());
        };
    }
    check_bin!("bin_add", add);
    check_bin!("bin_sub", sub);
    check_bin!("bin_mul", mul);
    check_bin!("bin_div", div);
    check_bin!("bin_maximum", maximum);
    check_bin!("bin_minimum", minimum);

    // 3. Cmp (6 -> exact U8)
    macro_rules! check_cmp {
        ($name:literal, $op:ident) => {
            rep.record($name, (|| assert_exact_u8($name, &a_n.$op(&b_n)?, &a_c.$op(&b_c)?))());
        };
    }
    check_cmp!("cmp_eq", eq);
    check_cmp!("cmp_ne", ne);
    check_cmp!("cmp_le", le);
    check_cmp!("cmp_ge", ge);
    check_cmp!("cmp_lt", lt);
    check_cmp!("cmp_gt", gt);

    // 4. Reduce (5)
    rep.record("reduce_sum", (|| assert_close("reduce_sum", &a_n.sum_keepdim(1)?, &a_c.sum_keepdim(1)?, 1e-3))());
    rep.record("reduce_min", (|| assert_close("reduce_min", &a_n.min_keepdim(1)?, &a_c.min_keepdim(1)?, 1e-3))());
    rep.record("reduce_max", (|| assert_close("reduce_max", &a_n.max_keepdim(1)?, &a_c.max_keepdim(1)?, 1e-3))());
    rep.record("reduce_argmin", (|| assert_exact_u32("reduce_argmin", &a_n.argmin_keepdim(1)?, &a_c.argmin_keepdim(1)?))());
    rep.record("reduce_argmax", (|| assert_exact_u32("reduce_argmax", &a_n.argmax_keepdim(1)?, &a_c.argmax_keepdim(1)?))());

    // 5. Affine / Powf / Elu / Where
    rep.record("affine", (|| assert_close("affine", &u_gen_n.affine(1.5, -0.25)?, &u_gen_c.affine(1.5, -0.25)?, 1e-3))());
    rep.record("powf", (|| assert_close("powf", &u_pos_n.powf(1.5)?, &u_pos_c.powf(1.5)?, 1e-3))());
    rep.record("elu", (|| assert_close("elu", &u_gen_n.elu(1.0)?, &u_gen_c.elu(1.0)?, 1e-3))());
    rep.record("where_cond", (|| {
        let cond_c = a_c.gt(&b_c)?;
        let cond_n = cond_c.to_device(cann)?;
        assert_close("where_cond", &cond_n.where_cond(&a_n, &b_n)?, &cond_c.where_cond(&a_c, &b_c)?, 1e-3)
    })());

    // 6. Gather / IndexSelect / Scatter / ScatterAdd / IndexAdd
    rep.record("gather", (|| {
        let ids_c = Tensor::from_vec(vec![3u32, 1, 0, 2], (2, 2), &cpu)?;
        let ids_n = ids_c.to_device(cann)?;
        assert_close("gather", &a_n.gather(&ids_n, 1)?, &a_c.gather(&ids_c, 1)?, 1e-4)
    })());
    rep.record("index_select", (|| {
        let ids_c = Tensor::from_vec(vec![1u32, 0, 1], 3, &cpu)?;
        let ids_n = ids_c.to_device(cann)?;
        assert_close("index_select", &a_n.index_select(&ids_n, 0)?, &a_c.index_select(&ids_c, 0)?, 1e-4)
    })());
    rep.record("scatter_set", (|| {
        let dst_c = Tensor::zeros((2, 3), DType::F32, &cpu)?;
        let dst_n = Tensor::zeros((2, 3), DType::F32, cann)?;
        let ids_c = Tensor::from_vec(vec![2u32, 0, 1, 2], (2, 2), &cpu)?;
        let src_c = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &cpu)?;
        dst_c.scatter_set(&ids_c, &src_c, 1)?;
        dst_n.scatter_set(&ids_c.to_device(cann)?, &src_c.to_device(cann)?, 1)?;
        assert_close("scatter_set", &dst_n, &dst_c, 1e-4)
    })());
    rep.record("scatter_add_set", (|| {
        let dst_c = Tensor::ones((2, 3), DType::F32, &cpu)?;
        let dst_n = Tensor::ones((2, 3), DType::F32, cann)?;
        let ids_c = Tensor::from_vec(vec![0u32, 0, 1, 2], (2, 2), &cpu)?;
        let src_c = Tensor::from_vec(vec![2.0f32, 3.0, 4.0, 5.0], (2, 2), &cpu)?;
        dst_c.scatter_add_set(&ids_c, &src_c, 1)?;
        dst_n.scatter_add_set(&ids_c.to_device(cann)?, &src_c.to_device(cann)?, 1)?;
        assert_close("scatter_add_set", &dst_n, &dst_c, 1e-4)
    })());
    rep.record("index_add", (|| {
        let base_c = Tensor::ones((2, 3), DType::F32, &cpu)?;
        let base_n = Tensor::ones((2, 3), DType::F32, cann)?;
        let ids_c = Tensor::from_vec(vec![1u32, 0], 2, &cpu)?;
        let src_c = Tensor::from_vec(vec![2.0f32, 3.0, 4.0, 5.0, 6.0, 7.0], (2, 3), &cpu)?;
        let got = base_n.index_add(&ids_c.to_device(cann)?, &src_c.to_device(cann)?, 0)?;
        let exp = base_c.index_add(&ids_c, &src_c, 0)?;
        assert_close("index_add", &got, &exp, 1e-4)
    })());

    // 7. Conv / Pool / Upsample
    rep.record("conv1d", (|| {
        let x_c = det_tensor(&[1, 3, 9], 21, 1.0, &cpu)?;
        let k_c = det_tensor(&[4, 3, 3], 22, 0.5, &cpu)?;
        let got = x_c.to_device(cann)?.conv1d(&k_c.to_device(cann)?, 1, 1, 1, 1)?;
        let exp = x_c.conv1d(&k_c, 1, 1, 1, 1)?;
        assert_close("conv1d", &got, &exp, 2e-3)
    })());
    rep.record("conv_transpose1d", (|| {
        let x_c = det_tensor(&[1, 3, 5], 23, 1.0, &cpu)?;
        let k_c = det_tensor(&[3, 4, 3], 24, 0.5, &cpu)?;
        let got = x_c.to_device(cann)?.conv_transpose1d(&k_c.to_device(cann)?, 1, 0, 1, 1, 1)?;
        let exp = x_c.conv_transpose1d(&k_c, 1, 0, 1, 1, 1)?;
        assert_close("conv_transpose1d", &got, &exp, 2e-3)
    })());
    rep.record("conv2d", (|| {
        let x_c = det_tensor(&[1, 2, 6, 6], 25, 1.0, &cpu)?;
        let k_c = det_tensor(&[3, 2, 3, 3], 26, 0.4, &cpu)?;
        let got = x_c.to_device(cann)?.conv2d(&k_c.to_device(cann)?, 1, 1, 1, 1)?;
        let exp = x_c.conv2d(&k_c, 1, 1, 1, 1)?;
        assert_close("conv2d", &got, &exp, 2e-3)
    })());
    rep.record("conv_transpose2d", (|| {
        let x_c = det_tensor(&[1, 2, 4, 4], 27, 1.0, &cpu)?;
        let k_c = det_tensor(&[2, 3, 3, 3], 28, 0.4, &cpu)?;
        let got = x_c.to_device(cann)?.conv_transpose2d(&k_c.to_device(cann)?, 1, 0, 1, 1)?;
        let exp = x_c.conv_transpose2d(&k_c, 1, 0, 1, 1)?;
        assert_close("conv_transpose2d", &got, &exp, 2e-3)
    })());
    rep.record("avg_pool2d", (|| {
        let x_c = det_tensor(&[1, 2, 4, 4], 29, 1.0, &cpu)?;
        assert_close("avg_pool2d", &x_c.to_device(cann)?.avg_pool2d(2)?, &x_c.avg_pool2d(2)?, 1e-3)
    })());
    rep.record("max_pool2d", (|| {
        let x_c = det_tensor(&[1, 2, 4, 4], 30, 1.0, &cpu)?;
        assert_close("max_pool2d", &x_c.to_device(cann)?.max_pool2d(2)?, &x_c.max_pool2d(2)?, 1e-3)
    })());
    rep.record("upsample_nearest1d", (|| {
        let x_c = det_tensor(&[1, 2, 3], 31, 1.0, &cpu)?;
        assert_close("upsample_nearest1d", &x_c.to_device(cann)?.upsample_nearest1d(6)?, &x_c.upsample_nearest1d(6)?, 1e-4)
    })());
    rep.record("upsample_nearest2d", (|| {
        let x_c = det_tensor(&[1, 2, 2, 2], 32, 1.0, &cpu)?;
        assert_close("upsample_nearest2d", &x_c.to_device(cann)?.upsample_nearest2d(4, 4)?, &x_c.upsample_nearest2d(4, 4)?, 1e-4)
    })());
    rep.record("upsample_bilinear2d", (|| {
        let x_c = det_tensor(&[1, 2, 2, 2], 33, 1.0, &cpu)?;
        assert_close("upsample_bilinear2d", &x_c.to_device(cann)?.upsample_bilinear2d(3, 3, true)?, &x_c.upsample_bilinear2d(3, 3, true)?, 1e-3)
    })());

    // 8. Matmul / CopyStrided / RNG
    rep.record("matmul_2d", (|| {
        let l = det_tensor(&[8, 16], 41, 0.5, &cpu)?;
        let r = det_tensor(&[16, 12], 42, 0.5, &cpu)?;
        assert_close("matmul_2d", &l.to_device(cann)?.matmul(&r.to_device(cann)?)?, &l.matmul(&r)?, 5e-3)
    })());
    rep.record("matmul_3d_batched", (|| {
        let l = det_tensor(&[3, 4, 8], 43, 0.5, &cpu)?;
        let r = det_tensor(&[3, 8, 6], 44, 0.5, &cpu)?;
        assert_close("matmul_3d_batched", &l.to_device(cann)?.matmul(&r.to_device(cann)?)?, &l.matmul(&r)?, 5e-3)
    })());
    rep.record("copy_strided_transpose", (|| {
        let x_c = det_tensor(&[3, 5], 45, 1.0, &cpu)?;
        assert_close("copy_strided_transpose", &x_c.to_device(cann)?.t()?.contiguous()?, &x_c.t()?.contiguous()?, 1e-4)
    })());
    rep.record("rand_uniform", (|| {
        cann.set_seed(12345)?;
        let t = Tensor::rand(0.0f32, 1.0f32, (4, 4), cann)?;
        let v = t.flatten_all()?.to_vec1::<f32>()?;
        if !v.iter().all(|&x| x.is_finite() && (0.0..=1.0).contains(&x)) {
            candle_core::bail!("out of range: {v:?}");
        }
        Ok(())
    })());
    rep.record("rand_normal", (|| {
        cann.set_seed(12345)?;
        let t = Tensor::randn(0.0f32, 1.0f32, (4, 4), cann)?;
        let v = t.flatten_all()?.to_vec1::<f32>()?;
        let non_const = v.iter().any(|&x| (x - v[0]).abs() > 1e-6);
        if !(v.iter().all(|x| x.is_finite()) && non_const) {
            candle_core::bail!("invalid normal: {v:?}");
        }
        Ok(())
    })());

    // 9. Three representative end-to-end model blocks
    rep.record("model_text_gen_llama_block", (|| {
        let (logits_c, tok_c) = run_text_gen_block(&cpu)?;
        let (logits_n, tok_n) = run_text_gen_block(cann)?;
        assert_close("model_text_gen_logits", &logits_n, &logits_c, 5e-3)?;
        if tok_n != tok_c {
            candle_core::bail!("greedy token mismatch: cann={tok_n} cpu={tok_c}");
        }
        Ok(())
    })());
    rep.record("model_embedding_bert_block", (|| {
        let emb_c = run_embedding_block(&cpu)?;
        let emb_n = run_embedding_block(cann)?;
        assert_close("model_embedding_bert", &emb_n, &emb_c, 5e-3)
    })());
    rep.record("model_whisper_conv1d_encoder_block", (|| {
        let w_c = run_whisper_encoder_block(&cpu)?;
        let w_n = run_whisper_encoder_block(cann)?;
        assert_close("model_whisper_encoder", &w_n, &w_c, 5e-3)
    })());

    // 10. Multi-DType operator matrix (`BF16`, `F16`, `F64`, `I16`, `I64`, `U32`, `U8`)
    let assert_close_f32_cast = |name: &str, got: &Tensor, expected: &Tensor, min_cos: f64, max_tol: f64| -> Result<()> {
        if got.dims() != expected.dims() {
            candle_core::bail!("{name}: shape mismatch {:?} vs {:?}", got.dims(), expected.dims());
        }
        let gv = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let ev = expected.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let (cos, max_err) = cosine_and_max_err(&gv, &ev);
        if !max_err.is_finite() || !cos.is_finite() || (cos < min_cos && max_err > max_tol) || max_err > max_tol.max(5e-1) {
            candle_core::bail!("{name}: cos={cos:.6} max_err={max_err:.6}");
        }
        Ok(())
    };

    rep.record("dtype_bf16_matrix", (|| {
        let a_c = det_tensor(&[2, 4], 51, 1.5, &cpu)?.to_dtype(DType::BF16)?;
        let b_c = det_tensor(&[2, 4], 52, 1.5, &cpu)?.to_dtype(DType::BF16)?;
        let a_n = a_c.to_device(cann)?;
        let b_n = b_c.to_device(cann)?;
        assert_close_f32_cast("bf16_neg", &a_n.neg()?, &a_c.neg()?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_abs", &a_n.abs()?, &a_c.abs()?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_exp", &a_n.exp()?, &a_c.exp()?, 0.999, 5e-2)?;
        assert_close_f32_cast("bf16_gelu", &a_n.gelu()?, &a_c.gelu()?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_silu", &a_n.silu()?, &a_c.silu()?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_relu", &a_n.relu()?, &a_c.relu()?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_add", &a_n.add(&b_n)?, &a_c.add(&b_c)?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_sub", &a_n.sub(&b_n)?, &a_c.sub(&b_c)?, 0.999, 2e-2)?;
        assert_close_f32_cast("bf16_mul", &a_n.mul(&b_n)?, &a_c.mul(&b_c)?, 0.999, 2e-2)?;
        let b_pos_c = det_tensor(&[2, 4], 53, 1.0, &cpu)?.abs()?.affine(1.0, 0.5)?.to_dtype(DType::BF16)?;
        let b_pos_n = b_pos_c.to_device(cann)?;
        assert_close_f32_cast("bf16_div", &a_n.div(&b_pos_n)?, &a_c.div(&b_pos_c)?, 0.999, 5e-2)?;
        assert_close_f32_cast("bf16_sum", &a_n.sum_keepdim(1)?, &a_c.sum_keepdim(1)?, 0.999, 5e-2)?;
        assert_exact_u8("bf16_gt", &a_n.gt(&b_n)?, &a_c.gt(&b_c)?)?;
        assert_close("bf16_to_f32", &a_n.to_dtype(DType::F32)?, &a_c.to_dtype(DType::F32)?, 1e-6)?;
        let l_c = det_tensor(&[8, 16], 54, 0.5, &cpu)?.to_dtype(DType::BF16)?;
        let r_c = det_tensor(&[16, 12], 55, 0.5, &cpu)?.to_dtype(DType::BF16)?;
        assert_close_f32_cast(
            "bf16_matmul",
            &l_c.to_device(cann)?.matmul(&r_c.to_device(cann)?)?,
            &l_c.matmul(&r_c)?,
            0.999,
            5e-2,
        )
    })());

    rep.record("dtype_f16_matrix", (|| {
        let a_c = det_tensor(&[2, 4], 61, 1.5, &cpu)?.to_dtype(DType::F16)?;
        let b_c = det_tensor(&[2, 4], 62, 1.5, &cpu)?.to_dtype(DType::F16)?;
        let a_n = a_c.to_device(cann)?;
        let b_n = b_c.to_device(cann)?;
        assert_close_f32_cast("f16_neg", &a_n.neg()?, &a_c.neg()?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_abs", &a_n.abs()?, &a_c.abs()?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_exp", &a_n.exp()?, &a_c.exp()?, 0.999, 2e-2)?;
        assert_close_f32_cast("f16_silu", &a_n.silu()?, &a_c.silu()?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_relu", &a_n.relu()?, &a_c.relu()?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_add", &a_n.add(&b_n)?, &a_c.add(&b_c)?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_sub", &a_n.sub(&b_n)?, &a_c.sub(&b_c)?, 0.999, 1e-2)?;
        assert_close_f32_cast("f16_mul", &a_n.mul(&b_n)?, &a_c.mul(&b_c)?, 0.999, 1e-2)?;
        let b_pos_c = det_tensor(&[2, 4], 63, 1.0, &cpu)?.abs()?.affine(1.0, 0.5)?.to_dtype(DType::F16)?;
        let b_pos_n = b_pos_c.to_device(cann)?;
        assert_close_f32_cast("f16_div", &a_n.div(&b_pos_n)?, &a_c.div(&b_pos_c)?, 0.999, 2e-2)?;
        assert_close_f32_cast("f16_sum", &a_n.sum_keepdim(1)?, &a_c.sum_keepdim(1)?, 0.999, 2e-2)?;
        assert_exact_u8("f16_gt", &a_n.gt(&b_n)?, &a_c.gt(&b_c)?)?;
        assert_close("f16_to_f32", &a_n.to_dtype(DType::F32)?, &a_c.to_dtype(DType::F32)?, 1e-6)?;
        let l_c = det_tensor(&[8, 16], 64, 0.5, &cpu)?.to_dtype(DType::F16)?;
        let r_c = det_tensor(&[16, 12], 65, 0.5, &cpu)?.to_dtype(DType::F16)?;
        assert_close_f32_cast(
            "f16_matmul",
            &l_c.to_device(cann)?.matmul(&r_c.to_device(cann)?)?,
            &l_c.matmul(&r_c)?,
            0.999,
            2e-2,
        )
    })());

    rep.record("dtype_f64_matrix", (|| {
        let a_c = Tensor::from_vec(vec![-2.25f64, -0.5, 0.75, 1.5, 2.0, -3.5], (2, 3), &cpu)?;
        let b_c = Tensor::from_vec(vec![1.25f64, 2.0, -1.5, 0.5, 4.0, -2.0], (2, 3), &cpu)?;
        let a_n = a_c.to_device(cann)?;
        let b_n = b_c.to_device(cann)?;
        let check_f64 = |name: &str, g: &Tensor, e: &Tensor| -> Result<()> {
            let gv = g.flatten_all()?.to_vec1::<f64>()?;
            let ev = e.flatten_all()?.to_vec1::<f64>()?;
            let m = gv.iter().zip(ev.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            if !m.is_finite() || m > 1e-6 {
                candle_core::bail!("{name}: max_err={m:.3e}");
            }
            Ok(())
        };
        check_f64("f64_neg", &a_n.neg()?, &a_c.neg()?)?;
        check_f64("f64_abs", &a_n.abs()?, &a_c.abs()?)?;
        check_f64("f64_add", &a_n.add(&b_n)?, &a_c.add(&b_c)?)?;
        check_f64("f64_sub", &a_n.sub(&b_n)?, &a_c.sub(&b_c)?)?;
        check_f64("f64_mul", &a_n.mul(&b_n)?, &a_c.mul(&b_c)?)?;
        check_f64("f64_div", &a_n.div(&b_n)?, &a_c.div(&b_c)?)?;
        check_f64("f64_sum", &a_n.sum_keepdim(1)?, &a_c.sum_keepdim(1)?)?;
        assert_exact_u8("f64_lt", &a_n.lt(&b_n)?, &a_c.lt(&b_c)?)?;
        assert_close("f64_to_f32", &a_n.to_dtype(DType::F32)?, &a_c.to_dtype(DType::F32)?, 1e-6)
    })());

    rep.record("dtype_int_u8_u32_i16_i64_matrix", (|| {
        // I64
        let a64_c = Tensor::from_vec(vec![10i64, -3, 7, 2, -8, 12], (2, 3), &cpu)?;
        let b64_c = Tensor::from_vec(vec![4i64, 5, -2, 2, 1, 3], (2, 3), &cpu)?;
        let a64_n = a64_c.to_device(cann)?;
        let b64_n = b64_c.to_device(cann)?;
        let ids_c = Tensor::from_vec(vec![1u32, 0], 2, &cpu)?;
        let ids_n = ids_c.to_device(cann)?;
        let cond_c = a64_c.gt(&b64_c)?;
        let cond_n = a64_n.gt(&b64_n)?;
        assert_exact_u8("i64_eq", &a64_n.eq(&b64_n)?, &a64_c.eq(&b64_c)?)?;
        assert_exact_u8("i64_gt", &cond_n, &cond_c)?;
        let check_i64 = |name: &str, g: &Tensor, e: &Tensor| -> Result<()> {
            let gv = g.flatten_all()?.to_vec1::<i64>()?;
            let ev = e.flatten_all()?.to_vec1::<i64>()?;
            if gv != ev {
                candle_core::bail!("{name}: got {gv:?} expected {ev:?}");
            }
            Ok(())
        };
        check_i64("i64_add", &a64_n.add(&b64_n)?, &a64_c.add(&b64_c)?)?;
        check_i64("i64_sub", &a64_n.sub(&b64_n)?, &a64_c.sub(&b64_c)?)?;
        check_i64("i64_mul", &a64_n.mul(&b64_n)?, &a64_c.mul(&b64_c)?)?;
        check_i64("i64_where", &cond_n.where_cond(&a64_n, &b64_n)?, &cond_c.where_cond(&a64_c, &b64_c)?)?;
        check_i64("i64_index_select", &a64_n.index_select(&ids_n, 0)?, &a64_c.index_select(&ids_c, 0)?)?;
        assert_close("i64_to_f32", &a64_n.to_dtype(DType::F32)?, &a64_c.to_dtype(DType::F32)?, 1e-6)?;

        // I16
        let a16_c = Tensor::from_vec(vec![10i16, -3, 7, 2, -8, 12], (2, 3), &cpu)?;
        let b16_c = Tensor::from_vec(vec![4i16, 5, -2, 2, 1, 3], (2, 3), &cpu)?;
        let a16_n = a16_c.to_device(cann)?;
        let b16_n = b16_c.to_device(cann)?;
        let c16_c = a16_c.gt(&b16_c)?;
        let c16_n = a16_n.gt(&b16_n)?;
        assert_exact_u8("i16_eq", &a16_n.eq(&b16_n)?, &a16_c.eq(&b16_c)?)?;
        assert_exact_u8("i16_gt", &c16_n, &c16_c)?;
        check_i64("i16_add", &a16_n.add(&b16_n)?.to_dtype(DType::I64)?, &a16_c.add(&b16_c)?.to_dtype(DType::I64)?)?;
        check_i64("i16_sub", &a16_n.sub(&b16_n)?.to_dtype(DType::I64)?, &a16_c.sub(&b16_c)?.to_dtype(DType::I64)?)?;
        check_i64("i16_mul", &a16_n.mul(&b16_n)?.to_dtype(DType::I64)?, &a16_c.mul(&b16_c)?.to_dtype(DType::I64)?)?;
        check_i64("i16_where", &c16_n.where_cond(&a16_n, &b16_n)?.to_dtype(DType::I64)?, &c16_c.where_cond(&a16_c, &b16_c)?.to_dtype(DType::I64)?)?;
        check_i64("i16_index_select", &a16_n.index_select(&ids_n, 0)?.to_dtype(DType::I64)?, &a16_c.index_select(&ids_c, 0)?.to_dtype(DType::I64)?)?;
        assert_close("i16_to_f32", &a16_n.to_dtype(DType::F32)?, &a16_c.to_dtype(DType::F32)?, 1e-6)?;

        // U32
        let au32_c = Tensor::from_vec(vec![10u32, 3, 7, 2, 8, 12], (2, 3), &cpu)?;
        let bu32_c = Tensor::from_vec(vec![4u32, 2, 1, 2, 5, 3], (2, 3), &cpu)?;
        let au32_n = au32_c.to_device(cann)?;
        let bu32_n = bu32_c.to_device(cann)?;
        let cu32_c = au32_c.gt(&bu32_c)?;
        let cu32_n = au32_n.gt(&bu32_n)?;
        assert_exact_u8("u32_eq", &au32_n.eq(&bu32_n)?, &au32_c.eq(&bu32_c)?)?;
        assert_exact_u8("u32_gt", &cu32_n, &cu32_c)?;
        assert_exact_u32("u32_add", &au32_n.add(&bu32_n)?, &au32_c.add(&bu32_c)?)?;
        assert_exact_u32("u32_sub", &au32_n.sub(&bu32_n)?, &au32_c.sub(&bu32_c)?)?;
        assert_exact_u32("u32_mul", &au32_n.mul(&bu32_n)?, &au32_c.mul(&bu32_c)?)?;
        assert_exact_u32("u32_where", &cu32_n.where_cond(&au32_n, &bu32_n)?, &cu32_c.where_cond(&au32_c, &bu32_c)?)?;
        assert_exact_u32("u32_index_select", &au32_n.index_select(&ids_n, 0)?, &au32_c.index_select(&ids_c, 0)?)?;
        check_i64("u32_to_i64", &au32_n.to_dtype(DType::I64)?, &au32_c.to_dtype(DType::I64)?)?;

        // U8
        let au8_c = Tensor::from_vec(vec![10u8, 3, 7, 2, 8, 12], (2, 3), &cpu)?;
        let bu8_c = Tensor::from_vec(vec![4u8, 2, 1, 2, 5, 3], (2, 3), &cpu)?;
        let au8_n = au8_c.to_device(cann)?;
        let bu8_n = bu8_c.to_device(cann)?;
        let cu8_c = au8_c.gt(&bu8_c)?;
        let cu8_n = au8_n.gt(&bu8_n)?;
        assert_exact_u8("u8_eq", &au8_n.eq(&bu8_n)?, &au8_c.eq(&bu8_c)?)?;
        assert_exact_u8("u8_gt", &cu8_n, &cu8_c)?;
        assert_exact_u8("u8_add", &au8_n.add(&bu8_n)?, &au8_c.add(&bu8_c)?)?;
        assert_exact_u8("u8_sub", &au8_n.sub(&bu8_n)?, &au8_c.sub(&bu8_c)?)?;
        assert_exact_u8("u8_mul", &au8_n.mul(&bu8_n)?, &au8_c.mul(&bu8_c)?)?;
        assert_exact_u8("u8_where", &cu8_n.where_cond(&au8_n, &bu8_n)?, &cu8_c.where_cond(&au8_c, &bu8_c)?)?;
        assert_exact_u8("u8_index_select", &au8_n.index_select(&ids_n, 0)?, &au8_c.index_select(&ids_c, 0)?)?;
        check_i64("u8_to_i64", &au8_n.to_dtype(DType::I64)?, &au8_c.to_dtype(DType::I64)?)
    })());

    // 11. 10-round HBM leak check (<= 1% drift of total HBM)
    let mut hbm_note = None;
    rep.record("hbm_leak_10_rounds", (|| {
        let rt = cann.as_cann_device()?.runtime();
        cann.synchronize()?;
        let base = rt.mem_info().map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        for _ in 0..10 {
            let _ = run_text_gen_block(cann)?;
            let _ = run_embedding_block(cann)?;
            let _ = run_whisper_encoder_block(cann)?;
        }
        cann.synchronize()?;
        let after = rt.mem_info().map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let drop_bytes = base.free_bytes.saturating_sub(after.free_bytes);
        let drift_pct = if base.total_bytes > 0 {
            (drop_bytes as f64 / base.total_bytes as f64) * 100.0
        } else {
            0.0
        };
        hbm_note = Some(format!(
            "free_before={} free_after={} drift_pct={drift_pct:.4}",
            base.free_bytes, after.free_bytes
        ));
        if drift_pct > 1.0 {
            candle_core::bail!("HBM leak drift {drift_pct:.4}% > 1.0%");
        }
        Ok(())
    })());

    (rep, hbm_note)
}

fn main() -> ExitCode {
    let cann = match Device::new_cann(0) {
        Ok(d) => d,
        Err(e) => {
            println!(
                "{{\"status\":\"UNAVAILABLE\",\"error\":\"{}\"}}",
                json_escape(&e.to_string())
            );
            return ExitCode::from(1);
        }
    };
    let (rep, hbm_note) = run_all(&cann);
    let status = if rep.failed.is_empty() { "PASS" } else { "FAIL" };
    let failed_json: Vec<String> = rep
        .failed
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let hbm_json = match hbm_note {
        Some(n) => format!("\"{}\"", json_escape(&n)),
        None => "null".to_string(),
    };
    println!(
        "{{\"status\":\"{status}\",\"passed\":{},\"total\":{},\"hbm\":{hbm_json},\"failed\":[{}]}}",
        rep.passed,
        rep.total(),
        failed_json.join(",")
    );
    if rep.failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
