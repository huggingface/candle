#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::test_utils::to_vec0_round;
use candle::{Device, Result, Tensor};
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

#[test]
fn binary_cross_entropy_with_logit_numerical_stability() -> Result<()> {
    let cpu = Device::Cpu;
    let inp = candle::Var::new(&[-100.0f32, -20.0, 0.0, 20.0, 100.0], &cpu)?;
    let target = Tensor::new(&[0.0f32, 0.0, 1.0, 1.0, 1.0], &cpu)?;

    let loss = candle_nn::loss::binary_cross_entropy_with_logit(inp.as_tensor(), &target)?;
    let loss_val = loss.to_scalar::<f32>()?;
    assert!(loss_val.is_finite(), "expected finite loss, got {loss_val}");
    // Only the x=0, y=1 element contributes materially: ln(2) / 5 ≈ 0.1386.
    assert!((loss_val - std::f32::consts::LN_2 / 5.0).abs() < 1e-6);

    let grads = loss.backward()?;
    let grad = grads
        .get(inp.as_tensor())
        .expect("missing grad for inp")
        .to_vec1::<f32>()?;
    let expected = [0.0f32, 0.0, -0.1, 0.0, 0.0];
    for (g, e) in grad.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "expected finite grad, got {grad:?}");
        assert!((g - e).abs() < 1e-6, "got {grad:?}, expected {expected:?}");
    }

    // Opposite targets on extreme logits must also be exact (loss ≈ |x|).
    let inp_opp = candle::Var::new(&[-100.0f32, 100.0], &cpu)?;
    let target_opp = Tensor::new(&[1.0f32, 0.0], &cpu)?;
    let loss_opp =
        candle_nn::loss::binary_cross_entropy_with_logit(inp_opp.as_tensor(), &target_opp)?;
    let loss_opp_val = loss_opp.to_scalar::<f32>()?;
    assert!((loss_opp_val - 100.0).abs() < 1e-5, "got {loss_opp_val}");

    let grads_opp = loss_opp.backward()?;
    let grad_opp = grads_opp
        .get(inp_opp.as_tensor())
        .expect("missing grad for inp_opp")
        .to_vec1::<f32>()?;
    assert!((grad_opp[0] - (-0.5)).abs() < 1e-6, "got {grad_opp:?}");
    assert!((grad_opp[1] - 0.5).abs() < 1e-6, "got {grad_opp:?}");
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
