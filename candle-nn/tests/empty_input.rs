// Fused softmax and norm ops on empty input: a zero-width last dim made them
// chunk or divide by zero, and zero rows launched an empty grid.
#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use candle::{test_device, DType, Device, Result, Tensor};

fn fused_ops_empty_input(device: &Device) -> Result<()> {
    for (rows, cols) in [(2, 0), (0, 4)] {
        let x = Tensor::zeros((rows, cols), DType::F32, device)?;
        let w = Tensor::zeros(cols, DType::F32, device)?;
        let y = candle_nn::ops::softmax_last_dim(&x)?;
        assert_eq!(y.dims(), &[rows, cols]);
        let y = candle_nn::ops::rms_norm(&x, &w, 1e-5)?;
        assert_eq!(y.dims(), &[rows, cols]);
        let y = candle_nn::ops::layer_norm(&x, &w, &w, 1e-5)?;
        assert_eq!(y.dims(), &[rows, cols]);
    }
    Ok(())
}

test_device!(
    fused_ops_empty_input,
    fused_ops_empty_input_cpu,
    fused_ops_empty_input_gpu,
    fused_ops_empty_input_metal
);
