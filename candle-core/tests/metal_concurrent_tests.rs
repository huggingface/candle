#![cfg(feature = "metal")]

use candle_core::{DType, Device, Result, Tensor};

#[test]
fn random_reseeding() -> Result<()> {
    let device = Device::new_metal(0)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for normal in [false, true] {
            for len in [1, 15, 2048, 100_003] {
                let template = Tensor::zeros(len, dtype, &device)?;
                let draw = || {
                    if normal {
                        template.randn_like(0., 1.)
                    } else {
                        template.rand_like(0., 1.)
                    }
                };
                let values = |tensor: &Tensor| tensor.to_dtype(DType::F32)?.to_vec1::<f32>();
                let mut first_seed = None;
                for seed in [42, 43, 42 + (1 << 32), u64::MAX] {
                    device.set_seed(seed)?;
                    let first = values(&draw()?)?;
                    let second = values(&draw()?)?;
                    assert_ne!(first, second, "the random sequence must advance");
                    if let Some(first_seed) = &first_seed {
                        assert_ne!(&first, first_seed, "both halves of the seed must be used");
                    }

                    // Reseed with work still queued. Readbacks must not change the sequence.
                    device.set_seed(seed)?;
                    let queued_first = draw()?;
                    let queued_second = draw()?;
                    device.set_seed(seed)?;
                    let reset_first = draw()?;
                    assert_eq!(device.get_current_seed()?, seed);
                    for tensor in [&queued_first, &reset_first] {
                        assert_eq!(
                            values(tensor)?,
                            first,
                            "dtype={dtype:?}, normal={normal}, len={len}, seed={seed}"
                        );
                    }
                    assert_eq!(values(&queued_second)?, second);
                    first_seed.get_or_insert(first);
                }
            }
        }
    }
    Ok(())
}

// readbacks must wait on the command buffer holding their own blit, not shared device state
#[test]
fn concurrent_readback() -> Result<()> {
    let device = Device::new_metal(0)?;
    std::thread::scope(|scope| {
        for thread in 0..8usize {
            let device = device.clone();
            scope.spawn(move || {
                for iter in 0..100usize {
                    let value = (thread * 1000 + iter) as f64;
                    let a = Tensor::full(value as f32, (64, 64), &device).unwrap();
                    let b = a.affine(2.0, 1.0).unwrap();
                    let values = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let expected = (2.0 * value + 1.0) as f32;
                    assert!(
                        values.iter().all(|&x| x == expected),
                        "thread {thread} iter {iter}: expected {expected}, got {:?}",
                        &values[..4]
                    );
                }
            });
        }
    });
    Ok(())
}

#[test]
fn concurrent_quantized_data_roundtrip() -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    let device = Device::new_metal(0)?;
    std::thread::scope(|scope| {
        for thread in 0..8usize {
            let device = device.clone();
            scope.spawn(move || {
                for iter in 0..25usize {
                    let src = Tensor::rand(-1f32, 1f32, (256, 256), &device).unwrap();
                    let q = QTensor::quantize(&src, GgmlDType::Q8_0).unwrap();
                    let bytes = q.data().unwrap();
                    let q2 = QTensor::quantize(&src, GgmlDType::Q8_0).unwrap();
                    let bytes2 = q2.data().unwrap();
                    assert_eq!(
                        bytes, bytes2,
                        "thread {thread} iter {iter}: data() readback mismatch"
                    );
                }
            });
        }
    });
    Ok(())
}
