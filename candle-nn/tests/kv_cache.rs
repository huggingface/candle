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
