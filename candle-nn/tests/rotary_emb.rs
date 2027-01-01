#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, Result, Tensor, D};
use candle_nn::rotary_emb::{self, RopeConfig, RopeLayout, RopeScaling, RotaryEmbedding};

fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (a, b) = (a.to_dtype(DType::F32)?, b.to_dtype(DType::F32)?);
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_vec0::<f32>()
}

// The table the model files build: f32 angles from f32 inverse frequencies.
fn angles(
    dim: usize,
    theta: f64,
    factors: Option<&[f32]>,
    start: usize,
    end: usize,
    dev: &Device,
) -> Result<Tensor> {
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .enumerate()
        .map(|(j, i)| factors.map_or(1., |f| f[j]) / theta.powf(i as f64 / dim as f64) as f32)
        .collect();
    let inv_freq = Tensor::new(inv_freq, dev)?.reshape((1, ()))?;
    Tensor::arange(start as u32, end as u32, dev)?
        .to_dtype(DType::F32)?
        .reshape(((), 1))?
        .matmul(&inv_freq)
}

fn rope_layouts(dev: &Device) -> Result<()> {
    let (t, d, offset) = (6, 16, 3);
    let q = Tensor::randn(0f32, 1., (2, 4, t, d), dev)?;
    let k = Tensor::randn(0f32, 1., (2, 4, t, d), dev)?;
    let freqs = angles(d, 10000., None, offset, offset + t, dev)?;
    let (cos, sin) = (freqs.cos()?, freqs.sin()?);
    let cfg = RopeConfig::new(d, 10000., 32);

    let (q2, k2) = RotaryEmbedding::new(&cfg, dev)?.apply(&q, &k, offset)?;
    assert_eq!(max_diff(&q2, &rotary_emb::rope(&q, &cos, &sin)?)?, 0.);
    assert_eq!(max_diff(&k2, &rotary_emb::rope(&k, &cos, &sin)?)?, 0.);

    let emb = RotaryEmbedding::new(&cfg.clone().with_layout(RopeLayout::Interleaved), dev)?;
    let expected = rotary_emb::rope_i(&q, &cos, &sin)?;
    assert_eq!(max_diff(&emb.rotate(&q, offset)?, &expected)?, 0.);

    let q_thd = q.transpose(1, 2)?.contiguous()?;
    let emb = RotaryEmbedding::new(&cfg.with_layout(RopeLayout::Thd), dev)?;
    let expected = rotary_emb::rope_thd(&q_thd, &cos, &sin)?;
    assert_eq!(max_diff(&emb.rotate(&q_thd, offset)?, &expected)?, 0.);

    let freqs = angles(8, 10000., None, offset, offset + t, dev)?;
    let emb = RotaryEmbedding::new(&RopeConfig::new(8, 10000., 32), dev)?;
    let rot = q.narrow(D::Minus1, 0, 8)?.contiguous()?;
    let rot = rotary_emb::rope(&rot, &freqs.cos()?, &freqs.sin()?)?;
    let expected = Tensor::cat(&[&rot, &q.narrow(D::Minus1, 8, 8)?], D::Minus1)?;
    assert_eq!(max_diff(&emb.rotate(&q, offset)?, &expected)?, 0.);
    Ok(())
}

// Rows for any window equal the full f32 table cast to the dtype, including across the
// LongRoPE boundary.
fn rope_windows(dev: &Device) -> Result<()> {
    let (dim, theta, max, original) = (128, 10000f64, 4096, 1024);
    let short: Vec<f32> = (0..dim / 2).map(|i| 1. + i as f32 * 0.01).collect();
    let long: Vec<f32> = (0..dim / 2).map(|i| 1.5 + i as f32 * 0.05).collect();
    let longrope = RopeScaling::LongRope {
        short_factor: short.clone(),
        long_factor: long.clone(),
        original_max_position_embeddings: Some(original),
    };
    let long_freqs = Tensor::cat(
        &[
            angles(dim, theta, Some(&short), 0, original, dev)?,
            angles(dim, theta, Some(&long), original, max, dev)?,
        ],
        0,
    )?;
    let cases = [
        (RopeScaling::None, angles(dim, theta, None, 0, max, dev)?),
        (longrope, long_freqs),
    ];
    let windows = [(0, 1), (0, 512), (100, 1), (original - 3, 6), (max - 8, 8)];
    for (scaling, freqs) in cases {
        let cfg = RopeConfig::new(dim, theta, max).with_scaling(scaling);
        let emb = RotaryEmbedding::new(&cfg, dev)?;
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (cos, sin) = (freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?);
            for (offset, len) in windows {
                let (c, s) = emb.cos_sin(offset, len, dtype)?;
                assert_eq!(c.dtype(), dtype);
                assert_eq!(max_diff(&c, &cos.narrow(0, offset, len)?)?, 0.);
                assert_eq!(max_diff(&s, &sin.narrow(0, offset, len)?)?, 0.);
            }
        }
        assert!(emb.cos_sin(max - 1, 2, DType::F32).is_err());
    }
    Ok(())
}

fn rope_cache(dev: &Device) -> Result<()> {
    let emb = RotaryEmbedding::new(&RopeConfig::new(16, 10000., 64), dev)?;
    let (c, _) = emb.cos_sin(7, 5, DType::F32)?;
    assert_eq!(emb.clone().cos_sin(7, 5, DType::F32)?.0.id(), c.id());
    assert_ne!(emb.cos_sin(7, 5, DType::BF16)?.0.id(), c.id());
    assert_ne!(emb.cos_sin(8, 5, DType::F32)?.0.id(), c.id());
    Ok(())
}

test_device!(
    rope_layouts,
    rope_layouts_cpu,
    rope_layouts_gpu,
    rope_layouts_metal
);
test_device!(
    rope_windows,
    rope_windows_cpu,
    rope_windows_gpu,
    rope_windows_metal
);
test_device!(rope_cache, rope_cache_cpu, rope_cache_gpu, rope_cache_metal);
