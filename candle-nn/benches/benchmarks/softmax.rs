use crate::benchmarks::{BenchDevice, BenchDeviceHandler};
use candle::{DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use criterion::Throughput;
use criterion::{criterion_group, Criterion};
use std::hint::black_box;
use std::time::Instant;

fn run(input: &Tensor) {
    let _ = softmax_last_dim(input).unwrap();
}

fn run_softmax_benchmark(
    c: &mut Criterion,
    device: &Device,
    dtype: DType,
    name: &str,
    shape: (usize, usize, usize),
) {
    let elements = shape.0 * shape.1 * shape.2;

    let input = Tensor::rand(-1000.0f32, 1000.0f32, shape, device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    let flops = elements * dtype.size_in_bytes();
    let mut group = c.benchmark_group(device.bench_name(name));
    group.throughput(Throughput::Bytes(flops as u64));
    group.bench_function("iter", move |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _i in 0..iters {
                run(black_box(&input));
            }
            device.sync().unwrap();
            start.elapsed()
        })
    });
    group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    let device = BenchDeviceHandler::new().unwrap();
    let large = (1, 1024, 1024);
    for d in device.devices {
        if d.is_cpu() {
            // One decode step with 16 attention heads and a short context.
            run_softmax_benchmark(c, &d, DType::F32, "softmax_decode_f32", (1, 16, 64));
        }
        run_softmax_benchmark(c, &d, DType::F32, "softmax_f32", large);
        run_softmax_benchmark(c, &d, DType::BF16, "softmax_bf16", large);
        run_softmax_benchmark(c, &d, DType::F16, "softmax_f16", large);
    }
}

criterion_group!(benches, criterion_benchmark);
