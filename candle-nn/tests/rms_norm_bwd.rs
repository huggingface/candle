// Gradient parity for the fused rms_norm against the composed rms_norm_slow,
// which autograd differentiates by construction.
#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, Module, Result, Tensor, Var};

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()
}

fn check(name: &str, a: &Tensor, b: &Tensor, tol: f32) -> Result<()> {
    let d = max_abs_diff(a, b)?;
    assert!(d <= tol, "{name}: max abs diff {d} > {tol}");
    Ok(())
}

fn rms_norm_module_has_grad(device: &Device) -> Result<()> {
    // The module takes the fused path for a contiguous input; it must still
    // record a backprop op so the gradient reaches the input and the weight.
    let x = Var::randn(0f32, 1.0, (2, 8), device)?;
    let w = Var::ones(8, DType::F32, device)?;
    let m = candle_nn::RmsNorm::new(w.as_tensor().clone(), 1e-5);
    let grads = m.forward(x.as_tensor())?.sqr()?.sum_all()?.backward()?;
    assert!(grads.get(&x).is_some(), "no grad for x through RmsNorm");
    assert!(
        grads.get(&w).is_some(),
        "no grad for the weight through RmsNorm"
    );
    Ok(())
}

fn rms_norm_bwd(device: &Device) -> Result<()> {
    let x = Var::randn(0f32, 1.5, (2, 5, 32), device)?;
    let alpha = Var::randn(1f32, 0.3, 32, device)?;
    let w = Tensor::randn(0f32, 1.0, (2, 5, 32), device)?;
    let eps = 1e-5;

    let y = candle_nn::ops::rms_norm(x.as_tensor(), alpha.as_tensor(), eps)?;
    let g = (&y * &w)?.sum_all()?.backward()?;
    let y_ref = candle_nn::ops::rms_norm_slow(x.as_tensor(), alpha.as_tensor(), eps)?;
    let g_ref = (&y_ref * &w)?.sum_all()?.backward()?;

    check("rms_norm fwd", &y, &y_ref, 1e-5)?;
    check(
        "rms_norm dx",
        g.get(&x).unwrap(),
        g_ref.get(&x).unwrap(),
        1e-4,
    )?;
    check(
        "rms_norm dalpha",
        g.get(&alpha).unwrap(),
        g_ref.get(&alpha).unwrap(),
        1e-4,
    )?;
    Ok(())
}

fn rms_norm_bwd_noncontig_grad(device: &Device) -> Result<()> {
    // The incoming gradient reaches the bwd through a transpose.
    let x = Var::randn(0f32, 1.5, (4, 6), device)?;
    let alpha = Var::randn(1f32, 0.3, 6, device)?;
    let w = Tensor::randn(0f32, 1.0, (6, 4), device)?;
    let eps = 1e-5;
    let y = candle_nn::ops::rms_norm(x.as_tensor(), alpha.as_tensor(), eps)?;
    let g = (y.t()? * &w)?.sum_all()?.backward()?;
    let y_ref = candle_nn::ops::rms_norm_slow(x.as_tensor(), alpha.as_tensor(), eps)?;
    let g_ref = (y_ref.t()? * &w)?.sum_all()?.backward()?;
    check(
        "rms_norm dx (transposed grad)",
        g.get(&x).unwrap(),
        g_ref.get(&x).unwrap(),
        1e-4,
    )?;
    check(
        "rms_norm dalpha (transposed grad)",
        g.get(&alpha).unwrap(),
        g_ref.get(&alpha).unwrap(),
        1e-4,
    )
}

fn rms_norm_bwd_bf16(device: &Device) -> Result<()> {
    // The half types differentiate with f32 statistics: compare against the
    // f32 composed path on the same bf16-representable inputs.
    let x_bf = Tensor::randn(0f32, 1.5, (2, 5, 32), device)?.to_dtype(DType::BF16)?;
    let a_bf = Tensor::randn(1f32, 0.3, 32, device)?.to_dtype(DType::BF16)?;
    let w = Tensor::randn(0f32, 1.0, (2, 5, 32), device)?
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?;
    let eps = 1e-5;

    let x = Var::from_tensor(&x_bf)?;
    let alpha = Var::from_tensor(&a_bf)?;
    let y = candle_nn::ops::rms_norm(x.as_tensor(), alpha.as_tensor(), eps)?;
    let g = (y.to_dtype(DType::F32)? * &w)?.sum_all()?.backward()?;

    let x_ref = Var::from_tensor(&x_bf.to_dtype(DType::F32)?)?;
    let a_ref = Var::from_tensor(&a_bf.to_dtype(DType::F32)?)?;
    let y_ref = candle_nn::ops::rms_norm_slow(x_ref.as_tensor(), a_ref.as_tensor(), eps)?;
    let g_ref = (&y_ref * &w)?.sum_all()?.backward()?;

    // The fused path rounds its f32 result to bf16 once; the reference is all
    // f32. Half a bf16 ulp at the magnitudes here: dx below 8, dalpha below 32.
    check(
        "rms_norm bf16 dx",
        g.get(&x).unwrap(),
        g_ref.get(&x_ref).unwrap(),
        2e-2,
    )?;
    check(
        "rms_norm bf16 dalpha",
        g.get(&alpha).unwrap(),
        g_ref.get(&a_ref).unwrap(),
        1e-1,
    )
}

test_device!(
    rms_norm_module_has_grad,
    rms_norm_module_has_grad_cpu,
    rms_norm_module_has_grad_gpu,
    rms_norm_module_has_grad_metal
);
test_device!(
    rms_norm_bwd,
    rms_norm_bwd_cpu,
    rms_norm_bwd_gpu,
    rms_norm_bwd_metal
);
test_device!(
    rms_norm_bwd_noncontig_grad,
    rms_norm_bwd_noncontig_grad_cpu,
    rms_norm_bwd_noncontig_grad_gpu,
    rms_norm_bwd_noncontig_grad_metal
);
test_device!(
    rms_norm_bwd_bf16,
    rms_norm_bwd_bf16_cpu,
    rms_norm_bwd_bf16_gpu,
    rms_norm_bwd_bf16_metal
);
