#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{DType, Device, Result, Tensor};

#[test]
fn kv_cache() -> Result<()> {
    let mut cache = candle_nn::kv_cache::Cache::new(0, 16);
    for _ in [0, 1] {
        assert_eq!(cache.current_seq_len(), 0);
        let data = cache.current_data()?;
        assert!(data.is_none());
        let t = Tensor::new(&[1f32, 2., 3.], &Device::Cpu)?;
        cache.append(&t)?;
        let data = cache.current_data()?.unwrap();
        assert_eq!(data.to_vec1::<f32>()?, [1., 2., 3.]);
        let t = Tensor::new(&[4f32], &Device::Cpu)?;
        cache.append(&t)?;
        let data = cache.current_data()?.unwrap();
        assert_eq!(data.to_vec1::<f32>()?, [1., 2., 3., 4.]);
        let t = Tensor::new(&[0f32, 5., 6., 7.], &Device::Cpu)?;
        cache.append(&t)?;
        let data = cache.current_data()?.unwrap();
        assert_eq!(data.to_vec1::<f32>()?, [1., 2., 3., 4., 0., 5., 6., 7.]);
        assert_eq!(cache.current_seq_len(), 8);
        cache.reset();
    }
    Ok(())
}

#[test]
fn rotating_kv_cache() -> Result<()> {
    let mut cache = candle_nn::kv_cache::RotatingCache::new(0, 6);
    for _ in [0, 1] {
        assert_eq!(cache.offset(), 0);
        assert_eq!(cache.current_seq_len(), 0);
        let data = cache.current_data()?;
        assert!(data.is_none());
        assert_eq!(cache.positions(1), &[0]);
        assert_eq!(cache.positions(2), &[0, 1]);
        let t = Tensor::new(&[1., 2., 3.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [1., 2., 3.]);
        assert_eq!(cache.positions(0), &[0, 1, 2]);
        assert_eq!(cache.positions(1), &[0, 1, 2, 3]);
        assert_eq!(cache.positions(2), &[0, 1, 2, 3, 4]);
        assert_eq!(cache.positions(3), &[0, 1, 2, 3, 4, 5]);
        assert_eq!(cache.positions(4), &[6, 1, 2, 3, 4, 5]);
        let t = Tensor::new(&[4.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [1., 2., 3., 4.]);
        let t = Tensor::new(&[0., 5., 6., 7.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [6., 7., 3., 4., 0., 5.]);
        assert_eq!(cache.current_seq_len(), 8);
        assert_eq!(cache.offset(), 2);

        let t = Tensor::new(&[8.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [6., 7., 8., 4., 0., 5.]);
        assert_eq!(cache.current_seq_len(), 9);
        assert_eq!(cache.offset(), 3);

        let t = Tensor::new(&[9., 10., 11.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [6., 7., 8., 9., 10., 11.]);
        assert_eq!(cache.current_seq_len(), 12);
        assert_eq!(cache.offset(), 0);

        let t = Tensor::new(&[12.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [12., 7., 8., 9., 10., 11.]);
        assert_eq!(cache.current_seq_len(), 13);
        assert_eq!(cache.offset(), 1);

        let mask = cache.attn_mask(2, &Device::Cpu)?.unwrap();
        assert_eq!(
            mask.to_vec2::<u8>()?,
            &[[0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        );
        let mask = cache.attn_mask(3, &Device::Cpu)?.unwrap();
        assert_eq!(
            mask.to_vec2::<u8>()?,
            &[[0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]],
        );
        assert_eq!(cache.positions(0), &[12, 7, 8, 9, 10, 11]);
        assert_eq!(cache.positions(2), &[12, 13, 14, 9, 10, 11]);
        assert_eq!(cache.positions(3), &[12, 13, 14, 15, 10, 11]);
        assert_eq!(cache.positions(8), &[13, 14, 15, 16, 17, 18, 19, 20]);
        let t = Tensor::new(&[0., 1., 2., 3., 4., 5., 6., 7., 8.], &Device::Cpu)?;
        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [0., 1., 2., 3., 4., 5., 6., 7., 8.]);
        assert_eq!(cache.current_seq_len(), 22);
        assert_eq!(cache.offset(), 0);
        assert_eq!(cache.positions(0), &[16, 17, 18, 19, 20, 21]);
        assert_eq!(cache.positions(1), &[22, 17, 18, 19, 20, 21]);

        let mask = cache.attn_mask(1, &Device::Cpu)?;
        assert!(mask.is_none());
        let mask = cache.attn_mask(2, &Device::Cpu)?.unwrap();
        assert_eq!(
            mask.to_vec2::<u8>()?,
            &[[0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        );
        let mask = cache.attn_mask(3, &Device::Cpu)?.unwrap();
        assert_eq!(
            mask.to_vec2::<u8>()?,
            &[[0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
        );
        let t = Tensor::new(&[42.], &Device::Cpu)?;

        let data = cache.append(&t)?;
        assert_eq!(data.to_vec1::<f64>()?, [42., 4., 5., 6., 7., 8.]);
        assert_eq!(cache.current_seq_len(), 23);
        assert_eq!(cache.offset(), 1);

        cache.reset();
    }
    Ok(())
}

fn assert_tensor_close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.shape(), b.shape());
    let a = a.flatten_all()?.to_vec1::<f32>()?;
    let b = b.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(a.len(), b.len());
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(max_diff < 1e-6, "max difference {max_diff}");
    Ok(())
}

#[test]
fn prealloc_kv_cache_prefill_and_decode() -> Result<()> {
    let (b, heads, max_len, dim) = (1, 2, 8, 4);
    let mut cache = candle_nn::kv_cache::PreallocKvCache::new(
        b,
        heads,
        max_len,
        dim,
        DType::F32,
        &Device::Cpu,
    )?;
    assert_eq!(cache.seq_len(), 0);
    assert_eq!(cache.max_seq_len(), max_len);

    let k = Tensor::from_vec(
        (0..b * heads * 3 * dim).map(|i| i as f32 * 0.1).collect(),
        (b, heads, 3, dim),
        &Device::Cpu,
    )?;
    let v = Tensor::from_vec(
        (0..b * heads * 3 * dim)
            .map(|i| 1. + i as f32 * 0.1)
            .collect(),
        (b, heads, 3, dim),
        &Device::Cpu,
    )?;
    let (k_view, v_view) = cache.append(&k, &v)?;
    assert_eq!(cache.seq_len(), 3);
    assert_eq!(k_view.dims(), &[b, heads, 3, dim]);
    assert_eq!(v_view.dims(), &[b, heads, 3, dim]);
    assert_eq!(
        k_view.stride(),
        &[heads * max_len * dim, max_len * dim, dim, 1]
    );
    assert_tensor_close(&k_view, &k)?;
    assert_tensor_close(&v_view, &v)?;

    // Single-row decode appends.
    let k1 = Tensor::from_vec(
        vec![10f32; b * heads * dim],
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let v1 = Tensor::from_vec(
        vec![20f32; b * heads * dim],
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let (k_view, v_view) = cache.append(&k1, &v1)?;
    assert_eq!(cache.seq_len(), 4);
    assert_tensor_close(&k_view.narrow(2, 3, 1)?, &k1)?;
    assert_tensor_close(&v_view.narrow(2, 3, 1)?, &v1)?;

    // Multi-row append.
    let k2 = Tensor::from_vec(
        vec![30f32; b * heads * 2 * dim],
        (b, heads, 2, dim),
        &Device::Cpu,
    )?;
    let v2 = Tensor::from_vec(
        vec![40f32; b * heads * 2 * dim],
        (b, heads, 2, dim),
        &Device::Cpu,
    )?;
    let (k_view, _) = cache.append(&k2, &v2)?;
    assert_eq!(cache.seq_len(), 6);
    assert_tensor_close(&k_view.narrow(2, 4, 2)?, &k2)?;

    // Overflow leaves the cache unchanged.
    let k3 = Tensor::zeros((b, heads, 3, dim), DType::F32, &Device::Cpu)?;
    let v3 = Tensor::zeros((b, heads, 3, dim), DType::F32, &Device::Cpu)?;
    assert!(cache.append(&k3, &v3).is_err());
    assert_eq!(cache.seq_len(), 6);

    cache.reset();
    assert_eq!(cache.seq_len(), 0);
    let (k_view, _) = cache.append(&k1, &v1)?;
    assert_eq!(cache.seq_len(), 1);
    assert_tensor_close(&k_view, &k1)?;
    Ok(())
}

#[test]
fn prealloc_kv_cache_batched_decode() -> Result<()> {
    let (b, heads, max_len, dim) = (2, 2, 4, 4);
    let mut cache = candle_nn::kv_cache::PreallocKvCache::new(
        b,
        heads,
        max_len,
        dim,
        DType::F32,
        &Device::Cpu,
    )?;
    let k = Tensor::from_vec(
        (0..b * heads * dim).map(|i| i as f32).collect(),
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let v = Tensor::from_vec(
        (0..b * heads * dim).map(|i| i as f32 + 1.).collect(),
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let (k_view, v_view) = cache.append(&k, &v)?;
    assert_eq!(cache.seq_len(), 1);
    assert_eq!(k_view.dims(), &[b, heads, 1, dim]);
    assert_tensor_close(&k_view, &k)?;
    assert_tensor_close(&v_view, &v)?;
    Ok(())
}

#[test]
fn prealloc_kv_cache_dtype_conversion() -> Result<()> {
    let (b, heads, max_len, dim) = (1, 2, 4, 4);
    let mut cache = candle_nn::kv_cache::PreallocKvCache::new(
        b,
        heads,
        max_len,
        dim,
        DType::F16,
        &Device::Cpu,
    )?;
    let k = Tensor::from_vec(
        (0..b * heads * dim).map(|i| i as f32 * 0.25).collect(),
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let v = Tensor::from_vec(
        (0..b * heads * dim).map(|i| i as f32 * 0.5).collect(),
        (b, heads, 1, dim),
        &Device::Cpu,
    )?;
    let (k_view, v_view) = cache.append(&k, &v)?;
    assert_eq!(k_view.dtype(), DType::F16);
    assert_eq!(v_view.dtype(), DType::F16);
    let expected_k = k.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    let expected_v = v.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    assert_tensor_close(&k_view.to_dtype(DType::F32)?, &expected_k)?;
    assert_tensor_close(&v_view.to_dtype(DType::F32)?, &expected_v)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn prealloc_kv_cache_vulkan_f16_append() -> Result<()> {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let Ok(dev) = Device::new_vulkan(gpu_id) else {
        return Ok(());
    };
    let cpu = Device::Cpu;
    let (heads, max_len, dim) = (2usize, 6usize, 8usize);
    let mut cache =
        candle_nn::kv_cache::PreallocKvCache::new(1, heads, max_len, dim, DType::F16, &dev)?;
    let rows = 3usize;
    let k_vals: Vec<f32> = (0..heads * rows * dim)
        .map(|i| ((i * 5) % 23) as f32 / 8.0 - 1.0)
        .collect();
    let v_vals: Vec<f32> = (0..heads * rows * dim)
        .map(|i| -(((i * 7) % 19) as f32 / 9.0 - 1.0))
        .collect();
    let k = Tensor::from_vec(k_vals.clone(), (1, heads, rows, dim), &dev)?;
    let v = Tensor::from_vec(v_vals.clone(), (1, heads, rows, dim), &dev)?;
    let (kv_k, kv_v) = cache.append(&k, &v)?;
    assert_eq!(kv_k.dims(), &[1, heads, rows, dim]);
    assert_eq!(kv_v.dtype(), DType::F16);
    assert_eq!(kv_k.dtype(), DType::F16);
    let check_cache = |cache: &candle_nn::kv_cache::PreallocKvCache,
                       k_src: &[f32],
                       v_src: &[f32],
                       start: usize,
                       nrows: usize|
     -> Result<()> {
        let got_k = cache
            .k_tensor()
            .to_device(&cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got_v = cache
            .v_tensor()
            .to_device(&cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for h in 0..heads {
            for r in 0..max_len {
                for c in 0..dim {
                    let (exp_k, exp_v) = if r >= start && r < start + nrows {
                        let idx = (h * nrows + (r - start)) * dim + c;
                        (
                            half::f16::from_f32(k_src[idx]).to_f32(),
                            half::f16::from_f32(v_src[idx]).to_f32(),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    let out_idx = (h * max_len + r) * dim + c;
                    assert!(
                        (got_k[out_idx] - exp_k).abs() <= 1e-6,
                        "k h={h} r={r} c={c}: got {} expected {exp_k}",
                        got_k[out_idx]
                    );
                    assert!(
                        (got_v[out_idx] - exp_v).abs() <= 1e-6,
                        "v h={h} r={r} c={c}: got {} expected {exp_v}",
                        got_v[out_idx]
                    );
                }
            }
        }
        Ok(())
    };
    check_cache(&cache, &k_vals, &v_vals, 0, rows)?;
    // Single-row decode appends hit the fused row-copy kernel.
    for row in rows..max_len {
        let k1_vals: Vec<f32> = (0..heads * dim)
            .map(|i| ((row * 100 + i * 3) % 37) as f32 / 10.0 - 1.5)
            .collect();
        let v1_vals: Vec<f32> = (0..heads * dim)
            .map(|i| -(((row * 50 + i) % 29) as f32 / 7.0 - 2.0))
            .collect();
        let k1 = Tensor::from_vec(k1_vals.clone(), (1, heads, 1, dim), &dev)?;
        let v1 = Tensor::from_vec(v1_vals.clone(), (1, heads, 1, dim), &dev)?;
        let (kv_k1, kv_v1) = cache.append(&k1, &v1)?;
        assert_eq!(kv_k1.dims(), &[1, heads, row + 1, dim]);
        assert_eq!(kv_v1.dims(), &[1, heads, row + 1, dim]);
        let got_k = kv_k1
            .to_device(&cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for h in 0..heads {
            for c in 0..dim {
                let exp = half::f16::from_f32(k1_vals[h * dim + c]).to_f32();
                let idx = (h * (row + 1) + row) * dim + c;
                assert!(
                    (got_k[idx] - exp).abs() <= 1e-6,
                    "decode k h={h} row={row} c={c}: got {} expected {exp}",
                    got_k[idx]
                );
            }
        }
        let got_v = kv_v1
            .to_device(&cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for h in 0..heads {
            for c in 0..dim {
                let exp = half::f16::from_f32(v1_vals[h * dim + c]).to_f32();
                let idx = (h * (row + 1) + row) * dim + c;
                assert!(
                    (got_v[idx] - exp).abs() <= 1e-6,
                    "decode v h={h} row={row} c={c}: got {} expected {exp}",
                    got_v[idx]
                );
            }
        }
    }
    // Filled to max_len: one more row must error.
    let extra = Tensor::zeros((1, heads, 1, dim), DType::F32, &dev)?;
    assert!(cache.append(&extra, &extra).is_err());
    Ok(())
}
