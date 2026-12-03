use crate::benchmarks::{BenchDevice, BenchDeviceHandler};
use candle_core::{DType, Device, Tensor};
use criterion::{criterion_group, Criterion, Throughput};
use std::hint::black_box;
use std::time::Instant;

/// A source of shape `src_dims` accumulated along `dim` into `dst_dim` slots.
struct Case {
    name: &'static str,
    src_dims: &'static [usize],
    dim: usize,
    dst_dim: usize,
}

const CASES: [Case; 4] = [
    // Rows summed into fewer rows: a segment sum, or the gradient of an embedding lookup.
    Case {
        name: "rows",
        src_dims: &[131_072, 256],
        dim: 0,
        dst_dim: 16_384,
    },
    // A flat vector summed into a few bins: a histogram.
    Case {
        name: "flat",
        src_dims: &[1_048_576],
        dim: 0,
        dst_dim: 1_024,
    },
    // Along the last dimension of a batch, many values per row.
    Case {
        name: "last_dim_long",
        src_dims: &[256, 8_192],
        dim: 1,
        dst_dim: 512,
    },
    // Along the last dimension of a batch, few values per row.
    Case {
        name: "last_dim_short",
        src_dims: &[65_536, 32],
        dim: 1,
        dst_dim: 32,
    },
];

/// Deterministic ids below `bound`, with repeats.
fn ids(len: usize, bound: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i as u64 * 2_654_435_761) % bound as u64) as u32)
        .collect()
}

fn run_benchmark<F: Fn()>(c: &mut Criterion, device: &Device, name: &str, bytes: usize, f: F) {
    let mut group = c.benchmark_group(device.bench_name(name));
    group.throughput(Throughput::Bytes(bytes as u64));
    group.bench_function("iter", move |b| {
        b.iter_custom(|iters| {
            let start = Instant::now();
            for _i in 0..iters {
                f();
            }
            device.sync().unwrap();
            start.elapsed()
        })
    });
    group.finish();
}

fn criterion_benchmark(c: &mut Criterion) {
    let handler = BenchDeviceHandler::new().unwrap();
    for device in handler.devices {
        // Metal is kept to the type its index kernels are known to cover.
        let dtypes: &[DType] = if device.is_metal() {
            &[DType::F32]
        } else {
            &[DType::F32, DType::F16, DType::I64]
        };
        for dtype in dtypes.iter().copied() {
            for case in &CASES {
                let suffix = format!("{}_{}", case.name, dtype.as_str());
                let elem_count: usize = case.src_dims.iter().product();
                let bytes = elem_count * dtype.size_in_bytes();
                let mut dst_dims = case.src_dims.to_vec();
                dst_dims[case.dim] = case.dst_dim;
                let src = Tensor::ones(case.src_dims, dtype, &device).unwrap();
                let dst = Tensor::zeros(dst_dims, dtype, &device).unwrap();

                // index_add takes one id per position along the dimension.
                let dim_size = case.src_dims[case.dim];
                let dim_ids =
                    Tensor::from_vec(ids(dim_size, case.dst_dim), dim_size, &device).unwrap();
                run_benchmark(c, &device, &format!("index_add_{suffix}"), bytes, || {
                    black_box(&dst)
                        .index_add(black_box(&dim_ids), black_box(&src), case.dim)
                        .unwrap();
                });

                // scatter_add takes one id per source element.
                let elem_ids =
                    Tensor::from_vec(ids(elem_count, case.dst_dim), case.src_dims, &device)
                        .unwrap();
                run_benchmark(c, &device, &format!("scatter_add_{suffix}"), bytes, || {
                    black_box(&dst)
                        .scatter_add(black_box(&elem_ids), black_box(&src), case.dim)
                        .unwrap();
                });
            }
        }
    }
}

criterion_group!(benches, criterion_benchmark);
