#![cfg(feature = "cuda")]

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Tensor};

const THREADS: usize = 4;

// `Device::new_cuda` uses the per-thread stream, so kernels launched from different threads can
// overlap on the GPU and quantized matmuls must not share any scratch memory across threads.
fn concurrent_quantized_matmul(dtype: GgmlDType, rows: usize) -> Result<()> {
    let device = Device::new_cuda(0)?;
    let (n_out, n_in) = (2048, 2048);
    let weight = Tensor::randn(0f32, 1f32, (n_out, n_in), &Device::Cpu)?;
    let weight = QTensor::quantize_onto(&weight, dtype, &device)?;
    let matmul = QMatMul::from_qtensor(weight)?;

    let mut cases = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let xs = Tensor::randn(0f32, 1f32, (rows, n_in), &device)?;
        let expected = matmul.forward(&xs)?.to_vec2::<f32>()?;
        cases.push((xs, expected));
    }
    device.synchronize()?;

    std::thread::scope(|scope| {
        for (thread, (xs, expected)) in cases.iter().enumerate() {
            let matmul = &matmul;
            scope.spawn(move || {
                for iter in 0..25usize {
                    // Queue several matmuls so that the streams stay busy at the same time.
                    let ys = (0..20)
                        .map(|_| matmul.forward(xs).unwrap())
                        .collect::<Vec<_>>();
                    for ys in ys {
                        let ys = ys.to_vec2::<f32>().unwrap();
                        assert!(
                            &ys == expected,
                            "{dtype:?} rows {rows} thread {thread} iter {iter}: result differs from the single-threaded one"
                        );
                    }
                }
            });
        }
    });
    Ok(())
}

// Up to 8 rows go through `fast_mmvq`.
#[test]
fn concurrent_quantized_matmul_vec() -> Result<()> {
    concurrent_quantized_matmul(GgmlDType::Q8_0, 1)?;
    concurrent_quantized_matmul(GgmlDType::Q4K, 8)
}

// More than 8 rows go through `fast_mmq`.
#[test]
fn concurrent_quantized_matmul_mat() -> Result<()> {
    concurrent_quantized_matmul(GgmlDType::Q8_0, 64)?;
    concurrent_quantized_matmul(GgmlDType::Q4K, 512)
}
