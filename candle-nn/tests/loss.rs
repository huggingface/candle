#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::test_utils::to_vec0_round;
use candle::{test_device, DType, Device, Result, Tensor, Var};
/* Equivalent python code:
import torch
import torch.nn.functional as F
input = torch.tensor([
    [ 1.1050,  0.3013, -1.5394, -2.1528, -0.8634],
    [ 1.0730, -0.9419, -0.1670, -0.6582,  0.5061],
    [ 0.8318,  1.1154, -0.3610,  0.5351,  1.0830]])

target = torch.tensor([1, 0, 4])
print(F.nll_loss(F.log_softmax(input, dim=1), target))
print(F.cross_entropy(input, target))
*/
#[test]
fn nll_and_cross_entropy() -> Result<()> {
    let cpu = Device::Cpu;
    let input = Tensor::new(
        &[
            [1.1050f32, 0.3013, -1.5394, -2.1528, -0.8634],
            [1.0730, -0.9419, -0.1670, -0.6582, 0.5061],
            [0.8318, 1.1154, -0.3610, 0.5351, 1.0830],
        ],
        &cpu,
    )?;
    let target = Tensor::new(&[1u32, 0, 4], &cpu)?;

    let log_softmax = candle_nn::ops::log_softmax(&input, 1)?;
    let loss = candle_nn::loss::nll(&log_softmax, &target)?;
    assert_eq!(to_vec0_round(&loss, 4)?, 1.1312);
    let loss = candle_nn::loss::cross_entropy(&input, &target)?;
    assert_eq!(to_vec0_round(&loss, 4)?, 1.1312);
    Ok(())
}

/* Equivalent python code:
import torch
import torch.nn.functional as F

inp = torch.Tensor([[ 2.3611, -0.8813, -0.5006, -0.2178],
        [ 0.0419,  0.0763, -1.0457, -1.6692],
        [-1.0494,  0.8111,  1.5723,  1.2315],
        [ 1.3081,  0.6641,  1.1802, -0.2547],
        [ 0.5292,  0.7636,  0.3692, -0.8318]])

target = torch.Tensor([[0., 1., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.],
        [1., 0., 0., 0.],
        [0., 0., 1., 0.]])

print(F.binary_cross_entropy_with_logits(inp, target))
*/
#[test]
fn binary_cross_entropy_with_logit() -> Result<()> {
    let cpu = Device::Cpu;

    let inp = [
        [2.3611f32, -0.8813, -0.5006, -0.2178],
        [0.0419, 0.0763, -1.0457, -1.6692],
        [-1.0494, 0.8111, 1.5723, 1.2315],
        [1.3081, 0.6641, 1.1802, -0.2547],
        [0.5292, 0.7636, 0.3692, -0.8318],
    ];

    let target = [
        [0.0f32, 1., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.],
        [1., 0., 0., 0.],
        [0., 0., 1., 0.],
    ];

    let inp = Tensor::new(&inp, &cpu)?;
    let target = Tensor::new(&target, &cpu)?;

    let loss = candle_nn::loss::binary_cross_entropy_with_logit(&inp, &target)?;

    assert_eq!(to_vec0_round(&loss, 4)?, 0.8224);
    Ok(())
}

/* Equivalent python code:
import torch
import torch.nn.functional as F

inp = torch.Tensor([[ 2.3611, -0.8813, -0.5006, -0.2178],
        [ 0.0419,  0.0763, -1.0457, -1.6692],
        [-1.0494,  0.8111,  1.5723,  1.2315],
        [ 1.3081,  0.6641,  1.1802, -0.2547],
        [ 0.5292,  0.7636,  0.3692, -0.8318]])

target = torch.Tensor([[0., 1., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.],
        [1., 0., 0., 0.],
        [0., 0., 1., 0.]])

print(F.huber_loss(inp, target))
print(F.huber_loss(inp,target,delta=0.88))
*/
#[test]
fn huber_loss() -> Result<()> {
    let cpu = Device::Cpu;
    let inp = [
        [2.3611f32, -0.8813, -0.5006, -0.2178],
        [0.0419, 0.0763, -1.0457, -1.6692],
        [-1.0494, 0.8111, 1.5723, 1.2315],
        [1.3081, 0.6641, 1.1802, -0.2547],
        [0.5292, 0.7636, 0.3692, -0.8318],
    ];

    let target = [
        [0.0f32, 1., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 1.],
        [1., 0., 0., 0.],
        [0., 0., 1., 0.],
    ];

    let inp = Tensor::new(&inp, &cpu)?;
    let target = Tensor::new(&target, &cpu)?;
    let loss = candle_nn::loss::huber(&inp, &target, 1.0)?;
    assert_eq!(to_vec0_round(&loss, 4)?, 0.4734);
    let loss = candle_nn::loss::huber(&inp, &target, 0.88)?;
    assert_eq!(to_vec0_round(&loss, 4)?, 0.4483);
    Ok(())
}

// Reference cross-entropy loss and gradient for a single row, computed in f64 with log1p so that
// it stays accurate for any margin between the logits.
fn cross_entropy_f64(z: &[f32], t: u32) -> (f64, Vec<f64>) {
    let (z, t) = (z.iter().map(|&v| v as f64).collect::<Vec<_>>(), t as usize);
    let a = (0..z.len()).fold(0, |a, i| if z[i] > z[a] { i } else { a });
    let s: f64 = (0..z.len())
        .filter(|&j| j != a)
        .map(|j| (z[j] - z[a]).exp())
        .sum();
    let loss = z[a] - z[t] + s.ln_1p();
    let mut grad: Vec<f64> = z.iter().map(|v| (v - z[a]).exp() / (1.0 + s)).collect();
    if t == a {
        grad[a] = -s / (1.0 + s)
    } else {
        grad[t] -= 1.0
    }
    (loss, grad)
}

fn cross_entropy_with_grad(
    z: &[f32],
    t: u32,
    dtype: DType,
    device: &Device,
) -> Result<(f64, Vec<f64>)> {
    let z = Var::from_tensor(&Tensor::new(z, device)?.unsqueeze(0)?.to_dtype(dtype)?)?;
    let loss = candle_nn::loss::cross_entropy(&z, &Tensor::new(&[t], device)?)?;
    let grads = loss.backward()?;
    let grad = grads.get(&z).unwrap().flatten_all()?;
    let to_f64 = |t: &Tensor| {
        t.to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)
    };
    Ok((to_f64(&loss)?.to_scalar()?, to_f64(&grad)?.to_vec1()?))
}

// The margins used below include values where the target probability is close to one but has not
// rounded to it yet, and values where it has (above ~16.6 in f32, ~5.5 in bf16).
const SATURATED_LOGITS: [[f32; 3]; 7] = [
    [9., -9., -9.],
    [10., 0., 0.],
    [15., 0., 0.],
    [17., 0., 0.],
    [20., 0., 0.],
    [40., 0., 3.],
    [60., 0., 0.],
];

fn saturated_dtypes(device: &Device) -> Vec<(DType, f64)> {
    if device.is_cpu() {
        vec![(DType::F32, 1e-5), (DType::BF16, 2e-2)]
    } else {
        vec![(DType::F32, 1e-4)]
    }
}

// Once the target probability rounds to one, the analytical `softmax(z) - onehot(t)` gradient is
// exactly zero on the target but not on the other entries, so the gradient does not sum to zero
// anymore and the target logit stops being updated. See "A Fix for Softmax and Cross-Entropy",
// https://arxiv.org/abs/2610.31642. This checks that the gradient obtained by backprop does not
// have this issue, and has to keep passing if cross-entropy or log-softmax get a dedicated kernel
// or backward implementation.
fn cross_entropy_saturated_grad(device: &Device) -> Result<()> {
    for (dtype, rel_tol) in saturated_dtypes(device) {
        for z in SATURATED_LOGITS {
            let (_, grad) = cross_entropy_with_grad(&z, 0, dtype, device)?;
            let (_, grad_ref) = cross_entropy_f64(&z, 0);
            for (g, g_ref) in grad.iter().zip(&grad_ref) {
                assert!(
                    (g - g_ref).abs() <= rel_tol * g_ref.abs(),
                    "{dtype:?} {z:?}: got {grad:?}, expected {grad_ref:?}"
                );
            }
            let sum = grad.iter().sum::<f64>().abs();
            assert!(
                sum <= rel_tol * grad[0].abs(),
                "{dtype:?} {z:?}: the gradient {grad:?} sums to {sum:e}"
            );
        }
    }
    Ok(())
}

// Tied maxima and non-saturated logits, including targets that are not the argmax.
fn cross_entropy_grad(device: &Device) -> Result<()> {
    let cases: [(&[f32], u32); 9] = [
        (&[5., 5., 0.], 0),
        (&[5., 5., 0.], 1),
        (&[5., 5., 0.], 2),
        (&[30., 30., 0.], 1),
        (&[0., 0., 0.], 1),
        (&[1.3, -0.2, 2.1, 0.7], 3),
        (&[-40., 3., 2.9, 0.], 0),
        (&[20., -1., 0.5, 3.], 2),
        (&[20., -1., 0.5, 3.], 0),
    ];
    for (z, t) in cases {
        let (loss, grad) = cross_entropy_with_grad(z, t, DType::F32, device)?;
        let (loss_ref, grad_ref) = cross_entropy_f64(z, t);
        assert!(
            (loss - loss_ref).abs() <= 1e-5 * (1. + loss_ref),
            "{z:?} {t}: got {loss}, expected {loss_ref}"
        );
        for (g, g_ref) in grad.iter().zip(&grad_ref) {
            assert!(
                (g - g_ref).abs() <= 1e-6,
                "{z:?} {t}: got {grad:?}, expected {grad_ref:?}"
            );
        }
    }
    Ok(())
}

// The loss itself should not collapse to zero when the target probability rounds to one.
fn cross_entropy_saturated_loss(device: &Device) -> Result<()> {
    for (dtype, rel_tol) in saturated_dtypes(device) {
        for z in SATURATED_LOGITS {
            let (loss, _) = cross_entropy_with_grad(&z, 0, dtype, device)?;
            let (loss_ref, _) = cross_entropy_f64(&z, 0);
            assert!(
                (loss - loss_ref).abs() <= rel_tol * loss_ref,
                "{dtype:?} {z:?}: got {loss:e}, expected {loss_ref:e}"
            );
        }
    }
    Ok(())
}

test_device!(
    cross_entropy_saturated_grad,
    cross_entropy_saturated_grad_cpu,
    cross_entropy_saturated_grad_gpu,
    cross_entropy_saturated_grad_metal
);
test_device!(
    cross_entropy_grad,
    cross_entropy_grad_cpu,
    cross_entropy_grad_gpu,
    cross_entropy_grad_metal
);
test_device!(
    cross_entropy_saturated_loss,
    cross_entropy_saturated_loss_cpu,
    cross_entropy_saturated_loss_gpu,
    cross_entropy_saturated_loss_metal
);
