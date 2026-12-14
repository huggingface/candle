#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use anyhow::Result;
use candle::{test_utils, DType, Device, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder, VarMap};
use std::collections::HashMap;

#[test]
fn layer_norm() -> Result<()> {
    let device = &Device::Cpu;
    let w = Tensor::new(&[3f32], device)?;
    let b = Tensor::new(&[0.5f32], device)?;
    let ln2 = LayerNorm::new(Tensor::cat(&[&w, &w], 0)?, Tensor::cat(&[&b, &b], 0)?, 1e-8);
    let ln3 = LayerNorm::new(
        Tensor::cat(&[&w, &w, &w], 0)?,
        Tensor::cat(&[&b, &b, &b], 0)?,
        1e-8,
    );
    let ln = LayerNorm::new(w, b, 1e-8);
    assert_eq!(ln.eps(), 1e-8);
    assert!(ln.remove_mean());

    let two = Tensor::new(&[[[2f32]]], device)?;
    let res = ln.forward(&two)?.flatten_all()?;
    assert_eq!(res.to_vec1::<f32>()?, [0.5f32]);

    let inp = Tensor::new(&[[[4f32, 0f32]]], device)?;
    let res = ln2.forward(&inp)?;
    assert_eq!(res.to_vec3::<f32>()?, [[[3.5f32, -2.5]]]);

    let inp = Tensor::new(&[[[1f32, 2., 3.], [4., 5., 6.], [9., 8., 7.]]], device)?;
    let res = ln3.forward(&inp)?;
    assert_eq!(
        test_utils::to_vec3_round(&res, 4)?,
        [[
            [-3.1742, 0.5, 4.1742],
            [-3.1742, 0.5, 4.1742],
            [4.1742, 0.5, -3.1742]
        ]]
    );
    let mean = (res.sum_keepdim(2)? / 3.0)?;
    // The average value should be `b`.
    assert_eq!(
        test_utils::to_vec3_round(&mean, 4)?,
        [[[0.5], [0.5], [0.5]]]
    );
    let std = (res.broadcast_sub(&mean)?.sqr()?.sum_keepdim(2)?.sqrt()? / 3.0)?;
    // The standard deviation should be sqrt(`w`).
    assert_eq!(
        test_utils::to_vec3_round(&std, 4)?,
        [[[1.7321], [1.7321], [1.7321]]]
    );

    // Verify that rms_norm sets remove_mean to false.
    let rms = LayerNorm::rms_norm(Tensor::new(&[1f32], device)?, 1e-5);
    assert_eq!(rms.eps(), 1e-5);
    assert!(!rms.remove_mean());

    Ok(())
}

#[test]
fn rms_norm_from_varmap() -> Result<()> {
    // Regression for #3972: fresh VarMap must allow lazy Init, and affine=false
    // must not probe bias/beta names.
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let rms = candle_nn::rms_norm(8, 1e-6, vb.pp("norm"))?;
    assert_eq!(rms.weight().dims(), &[8]);
    assert!(varmap.data().lock().unwrap().contains_key("norm.weight"));
    assert!(!varmap.data().lock().unwrap().contains_key("norm.bias"));
    Ok(())
}

#[test]
fn layer_norm_from_varmap() -> Result<()> {
    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let ln = candle_nn::layer_norm(4, 1e-5, vb.pp("ln"))?;
    assert_eq!(ln.weight().dims(), &[4]);
    assert!(ln.bias().is_some());
    assert_eq!(ln.bias().unwrap().dims(), &[4]);
    let data = varmap.data().lock().unwrap();
    assert!(data.contains_key("ln.weight"));
    assert!(data.contains_key("ln.bias"));
    Ok(())
}

#[test]
fn layer_norm_gamma_beta_aliases() -> Result<()> {
    let device = &Device::Cpu;
    let gamma = Tensor::new(&[1f32, 1., 1., 1.], device)?;
    let beta = Tensor::new(&[0f32, 0., 0., 0.], device)?;
    let tensors: HashMap<String, Tensor> = [
        ("ln.gamma".to_string(), gamma),
        ("ln.beta".to_string(), beta),
    ]
    .into_iter()
    .collect();
    let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
    let ln = candle_nn::layer_norm(4, 1e-5, vb.pp("ln"))?;
    assert_eq!(ln.weight().dims(), &[4]);
    assert!(ln.bias().is_some());
    assert_eq!(ln.bias().unwrap().dims(), &[4]);
    Ok(())
}

#[test]
fn layer_norm_constant_and_large_mean_no_nan() -> Result<()> {
    let device = &Device::Cpu;
    let ncols = 64;
    let w = Tensor::ones(ncols, DType::F32, device)?;
    let b = Tensor::zeros(ncols, DType::F32, device)?;
    let ln = LayerNorm::new(w, b, 1e-5);

    // Constant finite vector where single-pass `E[x^2] - E[x]^2` evaluates to `-0.0087890625f`,
    // making `var + 1e-5f < 0` and producing NaN via `(var + eps).sqrt().recip()`.
    let c = f32::from_bits(0x42c8_3f36); // 100.123459f32
    let inp = Tensor::full(c, (1, ncols), device)?;
    let out = ln.forward(&inp)?.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(out.len(), ncols);
    for &v in &out {
        assert!(v.is_finite(), "expected finite output, got {v}");
        assert!(
            v.abs() < 0.05,
            "expected near-zero for constant input, got {v}"
        );
    }

    // Large mean + small variance: two-pass variance stays accurate without cancellation.
    let mut vals = vec![10_000.0f32; ncols];
    for v in vals.iter_mut().step_by(2) {
        *v = 10_001.0f32;
    }
    let inp2 = Tensor::from_vec(vals, (1, ncols), device)?;
    let out2 = ln.forward(&inp2)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, &v) in out2.iter().enumerate() {
        let expected = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
        assert!(
            (v - expected).abs() < 1e-3,
            "idx {i}: expected {expected}, got {v}"
        );
    }

    // NaN inputs must still propagate as NaN.
    let nan_inp = Tensor::full(f32::NAN, (1, ncols), device)?;
    let nan_out = ln.forward(&nan_inp)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(nan_out.iter().all(|v| v.is_nan()));
    Ok(())
}
