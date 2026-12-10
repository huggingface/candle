#[cfg(feature = "metal")]
mod metal_sdpa_tests {
    use candle::{DType, Device, Result, Shape, Tensor};
    use rand::SeedableRng;
    use rand_distr::Distribution;
    use std::ops::{Div, Mul};

    fn randn<S: Into<Shape>>(
        rng: &mut rand::rngs::StdRng,
        shape: S,
        dev: &Device,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let elem_count = shape.elem_count();
        let normal = rand_distr::Normal::new(0.0, 1.0).unwrap();
        let vs: Vec<f32> = (0..elem_count).map(|_| normal.sample(rng)).collect();
        Tensor::from_vec(vs, &shape, dev)
    }

    #[test]
    fn sdpa_full() -> Result<()> {
        // Test the full SDPA kernel path (q_seq > 8)
        const BS: usize = 4;
        const R: usize = 16;
        const L: usize = 16;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        // Larger sequences have higher accumulated error
        assert!(error <= 0.02, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector() -> Result<()> {
        // Allow vectorized, seqlen = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 1;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(4242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.000, "{}", error);
        Ok(())
    }

    /// Additive mask `(b, 1, 1, l)` of a ragged batch: the rows are padded on the right, padded on
    /// the left, have holes, or are not padded at all. Every row keeps at least one key.
    fn ragged_mask(b: usize, l: usize) -> Result<Tensor> {
        let mut mask = vec![0f32; b * l];
        for (i, row) in mask.chunks_mut(l).enumerate() {
            for (j, m) in row.iter_mut().enumerate() {
                let masked = match i % 4 {
                    0 => false,
                    1 => j >= l.div_ceil(2),
                    2 => j < l / 3,
                    _ => j % 3 == 0 && j + 1 < l,
                };
                if masked {
                    *m = f32::NEG_INFINITY;
                }
            }
        }
        Tensor::from_vec(mask, (b, 1, 1, l), &Device::Cpu)
    }

    /// Additive mask `(b, h, 1, w)`: a finite bias for each key, a few keys are removed (but never
    /// one of every 16).
    fn random_mask(
        rng: &mut rand::rngs::StdRng,
        (b, h, w): (usize, usize, usize),
    ) -> Result<Tensor> {
        let mut mask = randn(rng, (b, h, 1, w), &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, m) in mask.iter_mut().enumerate() {
            if *m < -1.5 && (i % w) % 16 != 0 {
                *m = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(mask, (b, h, 1, w), &Device::Cpu)
    }

    /// Runs `sdpa` with a single query and compares it with the reference
    /// `softmax(softcap(q k^T * scale) + mask) v`, computed in f32 on the cpu from the same
    /// (rounded) inputs. `mask` is converted to `dtype` and moved to the device, then `view` makes
    /// the tensor given to `sdpa` out of it (so that broadcast and offset views can be tested).
    fn check_masked_decode(
        device: &Device,
        dtype: DType,
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        mask: &Tensor,
        view: impl Fn(&Tensor) -> Result<Tensor>,
        softcapping: f32,
    ) -> Result<()> {
        let (b, h, _, d) = q.dims4()?;
        let (_, kv_h, l, _) = k.dims4()?;
        let scale = 1. / (d as f32).sqrt();
        let to_device = |t: &Tensor| t.to_dtype(dtype)?.to_device(device);
        let (q, k, v) = (to_device(q)?, to_device(k)?, to_device(v)?);
        let mask = view(&to_device(mask)?)?;
        let out = candle_nn::ops::sdpa(&q, &k, &v, Some(&mask), false, scale, softcapping)?;

        let cpu = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F32);
        let (q, k, v, mask) = (cpu(&q)?, cpu(&k)?, cpu(&v)?, cpu(&mask)?);
        // The query heads of a kv head are adjacent: `(b, h, 1, d)` is `(b, kv_h, h / kv_h, d)`.
        let att = (q.reshape((b, kv_h, h / kv_h, d))?.matmul(&k.t()?)? * scale as f64)?;
        let att = if softcapping != 1. {
            let cap = softcapping as f64;
            ((att / cap)?.tanh()? * cap)?
        } else {
            att
        };
        let att = att.reshape((b, h, 1, l))?.broadcast_add(&mask)?;
        let att = candle_nn::ops::softmax_last_dim(&att)?.reshape((b, kv_h, h / kv_h, l))?;
        let expected = att.matmul(&v)?.reshape((b, h, 1, d))?;

        assert_eq!(out.dims(), expected.dims());
        // `max_all` can miss a NaN: a NaN is counted here as an infinite difference.
        let diff = (cpu(&out)? - &expected)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|x| if x.is_nan() { f32::INFINITY } else { x })
            .fold(0f32, f32::max);
        let tol = match dtype {
            DType::F32 => 1e-4,
            DType::F16 => 2e-3,
            _ => 1e-2,
        };
        assert!(
            diff <= tol,
            "{dtype:?} b={b} h={h}:{kv_h} l={l} d={d} softcapping={softcapping} mask dims {:?} \
             strides {:?}: max abs diff {diff} > {tol}",
            mask.dims(),
            mask.stride()
        );
        Ok(())
    }

    #[test]
    fn sdpa_vector_mask() -> Result<()> {
        // A single query attending to a ragged batch must not attend to the padding.
        const B: usize = 4;
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(12345);
        for d in [32, 64, 96, 128, 256, 512] {
            for l in [5, 96] {
                // 8 query heads, 2 kv heads, the mask is shared by the heads.
                let q = randn(&mut rng, (B, 8, 1, d), &Device::Cpu)?;
                let k = randn(&mut rng, (B, 2, l, d), &Device::Cpu)?;
                let v = randn(&mut rng, (B, 2, l, d), &Device::Cpu)?;
                let mask = ragged_mask(B, l)?;
                for dtype in [DType::F32, DType::F16, DType::BF16] {
                    let view = |m: &Tensor| m.broadcast_as((B, 8, 1, l));
                    check_masked_decode(&device, dtype, (&q, &k, &v), &mask, view, 1.)?;
                }
            }
        }

        // A mask that cannot be used is an error, it is not ignored: it has to be (b, heads, 1, kv)
        // and to have the dtype of q.
        let q = randn(&mut rng, (B, 8, 1, 64), &device)?;
        let k = randn(&mut rng, (B, 2, 16, 64), &device)?;
        let mask = ragged_mask(B, 16)?.to_device(&device)?;
        let shared = mask.broadcast_as((B, 8, 1, 16))?;
        let sdpa = |mask: &Tensor| candle_nn::ops::sdpa(&q, &k, &k, Some(mask), false, 0.125, 1.);
        assert!(sdpa(&shared).is_ok());
        assert!(sdpa(&mask).is_err());
        assert!(sdpa(&shared.to_dtype(DType::F16)?).is_err());
        Ok(())
    }

    #[test]
    fn sdpa_vector_2pass_mask() -> Result<()> {
        // 1024 keys or more use the 2 pass kernels.
        const B: usize = 4;
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(54321);
        for (l, d) in [(1024, 128), (2500, 64)] {
            let q = randn(&mut rng, (B, 4, 1, d), &Device::Cpu)?;
            let k = randn(&mut rng, (B, 2, l, d), &Device::Cpu)?;
            let v = randn(&mut rng, (B, 2, l, d), &Device::Cpu)?;
            let mask = ragged_mask(B, l)?;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let view = |m: &Tensor| m.broadcast_as((B, 4, 1, l));
                check_masked_decode(&device, dtype, (&q, &k, &v), &mask, view, 1.)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_vector_mask_strides() -> Result<()> {
        // The mask is read through its strides and its offset: a different one for every head, a
        // view of a larger tensor, keys that are not contiguous, with softcapping, for the 1 and
        // the 2 pass kernels.
        const B: usize = 3;
        const H: usize = 8;
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(2468);
        for l in [96, 1500] {
            // Multi-query attention: a single kv head.
            let q = randn(&mut rng, (B, H, 1, 64), &Device::Cpu)?;
            let k = randn(&mut rng, (B, 1, l, 64), &Device::Cpu)?;
            let v = randn(&mut rng, (B, 1, l, 64), &Device::Cpu)?;
            let per_head = random_mask(&mut rng, (B, H, l))?;
            let larger = random_mask(&mut rng, (B + 1, H, l + 8))?;
            // The same mask stored as (b, kv, 1, heads).
            let by_key = per_head.permute((0, 3, 2, 1))?.contiguous()?;
            for dtype in [DType::F32, DType::F16] {
                let qkv = (&q, &k, &v);
                check_masked_decode(&device, dtype, qkv, &per_head, |m| Ok(m.clone()), 1.)?;
                // The batch and the start of the keys are skipped: a nonzero offset.
                let view = |m: &Tensor| m.narrow(0, 1, B)?.narrow(3, 5, l);
                check_masked_decode(&device, dtype, qkv, &larger, view, 1.)?;
                // Seen as (b, heads, 1, kv), the stride of the keys is the number of heads.
                let view = |m: &Tensor| m.permute((0, 3, 2, 1));
                check_masked_decode(&device, dtype, qkv, &by_key, view, 1.)?;
                check_masked_decode(&device, dtype, qkv, &per_head, |m| Ok(m.clone()), 30.)?;
            }
        }
        Ok(())
    }

    #[test]
    fn sdpa_full_softcapping() -> Result<()> {
        // Test softcapping with sdpa_vector kernel (q_seq = 1)
        // NOTE: Vector kernel only supports q_seq = 1 correctly
        // Full kernel does NOT support softcapping
        const BS: usize = 4;
        const R: usize = 1; // Vector kernel requires q_seq = 1
        const L: usize = 4;
        const DK: usize = 64;
        const H: usize = 3;
        const SOFTCAP: f64 = 50.;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(
                &att.to_dtype(DType::F32)?
                    .div(SOFTCAP)?
                    .tanh()?
                    .mul(SOFTCAP)?,
            )?
            .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output =
            candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, SOFTCAP as f32)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        // Slightly higher error for cross-attention case (R=1, L=4)
        assert!(error <= 0.002, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector_softcapping() -> Result<()> {
        // Allow vectorized, seqlen = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 1;
        const DK: usize = 64;
        const H: usize = 3;
        const SOFTCAP: f64 = 50.;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(42424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(
                &att.to_dtype(DType::F32)?
                    .div(SOFTCAP)?
                    .tanh()?
                    .mul(SOFTCAP)?,
            )?
            .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output =
            candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, SOFTCAP as f32)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.0001, "{}", error);
        Ok(())
    }

    #[test]
    fn sdpa_vector_cross() -> Result<()> {
        // Allow vectorized, seqlen = 1. Simulat cross attention case where R != L, R = 1
        const BS: usize = 4;
        const R: usize = 1;
        const L: usize = 24;
        const DK: usize = 64;
        const H: usize = 3;

        let scale: f64 = f64::from(DK as u32).sqrt().recip();
        let device = Device::new_metal(0)?;
        let mut rng = rand::rngs::StdRng::seed_from_u64(4242424242);
        let q = randn(&mut rng, (BS, H, R, DK), &device)?;
        let k = randn(&mut rng, (BS, H, L, DK), &device)?;
        let v = randn(&mut rng, (BS, H, L, DK), &device)?;
        let ground_truth = {
            let att = (q.clone() * scale)?.matmul(&k.clone().t()?)?;
            let att = candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?
                .to_dtype(q.dtype())?;
            att.matmul(&v.clone())?
        };
        let sdpa_output = candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.)?;
        assert_eq!(ground_truth.shape(), sdpa_output.shape());
        let error: f32 = ((&ground_truth - &sdpa_output)?.abs()? / &ground_truth.abs()?)?
            .sum_all()?
            .to_scalar()?;
        assert!(error <= 0.0013, "{}", error);
        Ok(())
    }
}
