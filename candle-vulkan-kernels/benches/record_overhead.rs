//! Host-side recording and descriptor-cache microbenchmark.
//!
//! Measures CPU overhead without GPU kernel execution: command buffers are
//! recorded and ended but never submitted. Run with:
//! `CANDLE_VULKAN_TEST_GPU=0 cargo bench -p candle-vulkan-kernels --bench record_overhead -- --test`

use std::hint::black_box;
use std::sync::Arc;

use candle_vulkan_kernels::kernel_ash::AshKernels;
use candle_vulkan_kernels::kernels::const_set::call_const_set_f32;
use candle_vulkan_kernels::push_constants::ConstSetParams;
use candle_vulkan_kernels::runtime::{
    buffer_usage, BufferView, CommandPoolRing, DescriptorResources, GpuAllocator, GpuBuffer,
    VulkanContext, VulkanContextOptions,
};
use candle_vulkan_kernels::{KernelName, Source};
use criterion::{criterion_group, criterion_main, Criterion};
use gpu_allocator::MemoryLocation;

struct Bench {
    descriptors: Arc<DescriptorResources>,
    kernels: Arc<AshKernels>,
    command_pool: CommandPoolRing,
    output: BufferView<f32>,
    /// Dropped last: owns the Vulkan device.
    _context: Arc<VulkanContext>,
}

fn setup() -> Option<Bench> {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let context = VulkanContext::new(VulkanContextOptions {
        gpu_id,
        validation: false,
        descriptor_buffer: None,
        timeline_semaphore: None,
    })
    .ok()?;
    let allocator = Arc::new(GpuAllocator::new(&context).ok()?);
    let descriptors =
        Arc::new(DescriptorResources::new(&context, allocator.clone(), 4, 4096, 16384).ok()?);
    let kernels =
        Arc::new(AshKernels::new(context.clone(), allocator.clone(), descriptors.clone()).ok()?);
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        4,
        context.descriptor_buffer_device().cloned(),
    )
    .ok()?;
    let buffer = GpuBuffer::new(
        allocator,
        256 * std::mem::size_of::<f32>() as u64,
        buffer_usage(),
        MemoryLocation::CpuToGpu,
        "record-overhead",
    )
    .ok()?;
    let output = BufferView::new(Arc::new(buffer), 0, 256);
    Some(Bench {
        descriptors,
        kernels,
        command_pool,
        output,
        _context: context,
    })
}

fn record_batch(bench: &Bench, dispatches: usize, vary_params: bool) {
    let mut recorder = bench.command_pool.begin(0).expect("begin command buffer");
    let mut params = ConstSetParams {
        count: 256,
        value: 1.0,
    };
    for index in 0..dispatches {
        if vary_params {
            params.value = index as f32 + 1.0;
        }
        call_const_set_f32(&mut recorder, &bench.kernels, &bench.output, &params, 256)
            .expect("record dispatch");
    }
    black_box(recorder.stats());
    let command_buffer = recorder.finish().expect("end command buffer");
    black_box(command_buffer);
}

fn record_overhead(c: &mut Criterion) {
    let Some(bench) = setup() else {
        eprintln!("skipping record_overhead: no Vulkan device available");
        return;
    };
    let entry = bench
        .kernels
        .load_entry(Source::ConstSet, KernelName::ConstSetF32)
        .expect("const_set entry");
    let binding = [(0u32, bench.output.buffer(), 0u64, bench.output.size())];
    let mut group = c.benchmark_group("vulkan_record_overhead");
    group.bench_function("descriptor_cache_hit", |b| {
        b.iter(|| {
            for _ in 0..1000 {
                let set = bench
                    .kernels
                    .descriptor_set(1, &entry.set_layout, &binding)
                    .expect("descriptor set");
                black_box(set);
            }
        });
    });
    group.bench_function("record_64_dedup", |b| {
        b.iter(|| record_batch(&bench, 64, false));
    });
    group.bench_function("record_64_varying_params", |b| {
        b.iter(|| record_batch(&bench, 64, true));
    });
    group.bench_function("record_64_cold_descriptors", |b| {
        b.iter(|| {
            bench
                .descriptors
                .reset(0)
                .expect("reset descriptor resources");
            record_batch(&bench, 64, false);
        });
    });
    group.finish();
}

criterion_group!(benches, record_overhead);
criterion_main!(benches);
