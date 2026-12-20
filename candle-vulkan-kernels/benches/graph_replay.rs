//! Graph replay vs host recording/submission microbenchmark.
//!
//! Compares a captured add/mul/GEMM sequence replayed through `Graph` against
//! the regular record + submit + wait path (and host recording alone). Run
//! with:
//! `CANDLE_VULKAN_TEST_GPU=0 cargo bench -p candle-vulkan-kernels --bench graph_replay -- --test`

use std::hint::black_box;
use std::sync::Arc;

use candle_vulkan_kernels::kernel_ash::AshKernels;
use candle_vulkan_kernels::kernels::binary_slang::call_binary_slang;
use candle_vulkan_kernels::kernels::const_set::call_const_set_f32;
use candle_vulkan_kernels::kernels::gemm::call_gemm_slang;
use candle_vulkan_kernels::push_constants::{BinaryParams, ConstSetParams, GemmParams};
use candle_vulkan_kernels::runtime::{
    buffer_usage, BufferView, CommandPoolRing, CommandRecorder, DescriptorResources, FenceRing,
    GpuAllocator, GpuBuffer, Graph, GraphArenaLocation, GraphConfig, GraphParams, GraphSyncMode,
    VulkanContext, VulkanContextOptions,
};
use candle_vulkan_kernels::{KernelName, Source, VulkanKernelError};
use criterion::{criterion_group, criterion_main, Criterion};
use gpu_allocator::MemoryLocation;

const SEQ_LEN: usize = 256;
const GEMM_DIM: usize = 16;
const WIDE_LEN: usize = 16;
const WIDE_DISPATCHES: usize = 64;

struct Bench {
    // Declared before `context` so they drop first while the Vulkan device
    // is still alive (Rust drops struct fields in declaration order).
    descriptors: Arc<DescriptorResources>,
    kernels: Arc<AshKernels>,
    command_pool: CommandPoolRing,
    fences: FenceRing,
    graph: Graph,
    graph_wide: Graph,
    graph_params: GraphParams,
    non_graph_params: GraphParams,
    a: BufferView<f32>,
    b: BufferView<f32>,
    c: BufferView<f32>,
    out: BufferView<f32>,
    params: Arc<GpuBuffer>,
    weights: BufferView<f32>,
    context: Arc<VulkanContext>,
}

fn binary_scalar_params(count: usize) -> BinaryParams {
    let mut lhs_dims = [0u64; 8];
    lhs_dims[0] = count as u64;
    let mut rhs_dims = [0u64; 8];
    rhs_dims[0] = 1;
    let mut lhs_data_dims = [0u64; 8];
    lhs_data_dims[0] = count as u64;
    BinaryParams {
        count: count as u64,
        lhs_ndim: 1,
        rhs_ndim: 1,
        lhs_dims,
        rhs_dims,
        lhs_data_ndim: 1,
        lhs_data_dims,
    }
}

fn gemm_params() -> GemmParams {
    GemmParams {
        batch: 1,
        m: GEMM_DIM as u64,
        n: GEMM_DIM as u64,
        k: GEMM_DIM as u64,
        rhs_transposed: 0,
        sk: GEMM_DIM as u64,
        sn: GEMM_DIM as u64,
    }
}

#[allow(clippy::too_many_arguments)]
fn record_sequence(
    recorder: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    a: &BufferView<f32>,
    b: &BufferView<f32>,
    c: &BufferView<f32>,
    out: &BufferView<f32>,
    param0: &BufferView<f32>,
    param1: &BufferView<f32>,
    weights: &BufferView<f32>,
) -> Result<(), VulkanKernelError> {
    call_const_set_f32(
        recorder,
        kernels,
        a,
        &ConstSetParams {
            count: SEQ_LEN as u64,
            value: 1.5,
        },
        SEQ_LEN,
    )?;
    let binary = binary_scalar_params(SEQ_LEN);
    call_binary_slang(
        recorder,
        kernels,
        Source::BinarySlang,
        KernelName::BinaryAddF32,
        a,
        param0,
        b,
        &binary,
        SEQ_LEN,
    )?;
    call_binary_slang(
        recorder,
        kernels,
        Source::BinarySlang,
        KernelName::BinaryMulF32,
        b,
        param1,
        c,
        &binary,
        SEQ_LEN,
    )?;
    call_gemm_slang::<f32>(
        recorder,
        kernels,
        Source::Gemm,
        KernelName::GemmF32,
        c,
        weights,
        out,
        &gemm_params(),
        1,
        GEMM_DIM,
        GEMM_DIM,
        1,
    )?;
    Ok(())
}

fn host_view(allocator: &Arc<GpuAllocator>, len: usize, name: &str) -> BufferView<f32> {
    let buffer = GpuBuffer::new(
        allocator.clone(),
        (len * std::mem::size_of::<f32>()) as u64,
        buffer_usage(),
        MemoryLocation::CpuToGpu,
        name,
    )
    .expect("host buffer");
    BufferView::new(Arc::new(buffer), 0, len)
}

fn setup() -> Option<Bench> {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|value| value.parse().ok())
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
    let fences = FenceRing::new(&context.device, 4).ok()?;
    let weights_buffer = Arc::new(
        GpuBuffer::new(
            allocator.clone(),
            (SEQ_LEN * std::mem::size_of::<f32>()) as u64,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            "graph-bench-weights",
        )
        .ok()?,
    );
    let weights_values: Vec<f32> = (0..SEQ_LEN)
        .map(|index| ((index * 7) % 31) as f32 * 0.0625 - 0.5)
        .collect();
    let weights_bytes: Vec<u8> = weights_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    weights_buffer.write_mapped(0, &weights_bytes).ok()?;
    weights_buffer
        .flush_mapped_range(0, weights_bytes.len() as u64)
        .ok()?;
    let weights = BufferView::<f32>::new(weights_buffer.clone(), 0, SEQ_LEN);

    let kernels_for_capture = kernels.clone();
    let weights_for_capture = weights_buffer.clone();
    let graph = Graph::capture(
        context.clone(),
        allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: 64 * 1024,
            param_block_bytes: 256,
            arena_chunk_bytes: 256 * 1024,
            arena_location: GraphArenaLocation::Host,
            sync_mode: GraphSyncMode::Auto,
        },
        move |capture| {
            let a = capture.alloc::<f32>(SEQ_LEN)?;
            let b = capture.alloc::<f32>(SEQ_LEN)?;
            let c = capture.alloc::<f32>(SEQ_LEN)?;
            let out = capture.alloc::<f32>(SEQ_LEN)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            let param1 = capture.params_view::<f32>(4, 1)?;
            let weights = BufferView::<f32>::new(weights_for_capture.clone(), 0, SEQ_LEN);
            record_sequence(
                capture.recorder(),
                &kernels_for_capture,
                &a,
                &b,
                &c,
                &out,
                &param0,
                &param1,
                &weights,
            )
        },
    )
    .ok()?;

    let kernels_for_wide = kernels.clone();
    let graph_wide = Graph::capture(
        context.clone(),
        allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: 64 * 1024,
            param_block_bytes: 256,
            arena_chunk_bytes: 256 * 1024,
            arena_location: GraphArenaLocation::Host,
            sync_mode: GraphSyncMode::Auto,
        },
        move |capture| {
            let tmp = capture.alloc::<f32>(WIDE_LEN)?;
            let out = capture.alloc::<f32>(WIDE_LEN)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            let param1 = capture.params_view::<f32>(4, 1)?;
            record_wide(
                capture.recorder(),
                &kernels_for_wide,
                &tmp,
                &out,
                &param0,
                &param1,
            )
        },
    )
    .ok()?;

    let params_buffer = Arc::new(
        GpuBuffer::new(
            allocator.clone(),
            256,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            "graph-bench-params",
        )
        .ok()?,
    );
    let a = host_view(&allocator, SEQ_LEN, "graph-bench-a");
    let b = host_view(&allocator, SEQ_LEN, "graph-bench-b");
    let c = host_view(&allocator, SEQ_LEN, "graph-bench-c");
    let out = host_view(&allocator, SEQ_LEN, "graph-bench-out");
    Some(Bench {
        context,
        descriptors,
        kernels,
        command_pool,
        fences,
        graph,
        graph_wide,
        graph_params: GraphParams::default(),
        non_graph_params: GraphParams::default(),
        a,
        b,
        c,
        out,
        params: params_buffer,
        weights,
    })
}

/// Records `WIDE_DISPATCHES` small dispatches alternating add/mul, used to
/// amplify the host recording cost relative to a single submit/wait.
fn record_wide(
    recorder: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    tmp: &BufferView<f32>,
    out: &BufferView<f32>,
    param0: &BufferView<f32>,
    param1: &BufferView<f32>,
) -> Result<(), VulkanKernelError> {
    call_const_set_f32(
        recorder,
        kernels,
        tmp,
        &ConstSetParams {
            count: WIDE_LEN as u64,
            value: 1.0,
        },
        WIDE_LEN,
    )?;
    let binary = binary_scalar_params(WIDE_LEN);
    for index in 0..WIDE_DISPATCHES {
        if index % 2 == 0 {
            call_binary_slang(
                recorder,
                kernels,
                Source::BinarySlang,
                KernelName::BinaryAddF32,
                tmp,
                param0,
                out,
                &binary,
                WIDE_LEN,
            )?;
        } else {
            call_binary_slang(
                recorder,
                kernels,
                Source::BinarySlang,
                KernelName::BinaryMulF32,
                out,
                param1,
                tmp,
                &binary,
                WIDE_LEN,
            )?;
        }
    }
    Ok(())
}

fn non_graph_record(bench: &Bench) -> CommandRecorder<'_> {
    let param0 = BufferView::<f32>::new(bench.params.clone(), 0, 1);
    let param1 = BufferView::<f32>::new(bench.params.clone(), 4, 1);
    let mut recorder = bench.command_pool.begin(0).expect("begin command buffer");
    record_sequence(
        &mut recorder,
        &bench.kernels,
        &bench.a,
        &bench.b,
        &bench.c,
        &bench.out,
        &param0,
        &param1,
        &bench.weights,
    )
    .expect("record sequence");
    recorder
}

fn graph_replay(c: &mut Criterion) {
    let Some(mut bench) = setup() else {
        eprintln!("skipping graph_replay: no Vulkan device available");
        return;
    };
    bench
        .descriptors
        .prepare(0, 4096, 16384)
        .expect("prepare descriptors");
    let mut group = c.benchmark_group("vulkan_graph_replay");
    group.bench_function("graph_replay_sync", |b| {
        b.iter(|| {
            bench.graph_params.scalar0 = (bench.graph_params.scalar0 + 1.0) % 17.0;
            bench
                .graph
                .replay_sync(&bench.graph_params)
                .expect("graph replay");
            black_box(bench.graph.replay_count());
        });
    });
    group.bench_function("non_graph_record_submit_wait", |b| {
        b.iter(|| {
            bench.non_graph_params.scalar0 = (bench.non_graph_params.scalar0 + 1.0) % 17.0;
            bench
                .params
                .write_mapped(0, bench.non_graph_params.as_bytes())
                .expect("write params");
            bench
                .params
                .flush_mapped_range(0, GraphParams::SIZE_U64)
                .expect("flush params");
            let recorder = non_graph_record(&bench);
            let queue = *bench.context.queue.lock().expect("queue lock");
            recorder
                .submit(queue, bench.fences.fence(0).expect("fence"))
                .expect("submit");
            assert!(
                bench.fences.wait(0, 60_000_000_000).expect("wait fence"),
                "fence timeout"
            );
            bench.fences.reset(0).expect("reset fence");
            black_box(bench.out.buffer().buffer());
        });
    });
    group.bench_function("non_graph_record_only", |b| {
        b.iter(|| {
            let recorder = non_graph_record(&bench);
            black_box(recorder.stats());
            let command_buffer = recorder.finish().expect("end command buffer");
            black_box(command_buffer);
        });
    });
    let wide_tmp = bench.a.slice(0..WIDE_LEN as u64);
    let wide_out = bench.out.slice(0..WIDE_LEN as u64);
    let wide_param0 = BufferView::<f32>::new(bench.params.clone(), 0, 1);
    let wide_param1 = BufferView::<f32>::new(bench.params.clone(), 4, 1);
    group.bench_function("graph_wide_replay_sync", |b| {
        b.iter(|| {
            bench.graph_params.scalar0 = (bench.graph_params.scalar0 + 1.0) % 17.0;
            bench
                .graph_wide
                .replay_sync(&bench.graph_params)
                .expect("wide graph replay");
        });
    });
    group.bench_function("non_graph_wide_record_submit_wait", |b| {
        b.iter(|| {
            bench.non_graph_params.scalar0 = (bench.non_graph_params.scalar0 + 1.0) % 17.0;
            bench
                .params
                .write_mapped(0, bench.non_graph_params.as_bytes())
                .expect("write params");
            bench
                .params
                .flush_mapped_range(0, GraphParams::SIZE_U64)
                .expect("flush params");
            let mut recorder = bench
                .command_pool
                .begin(0)
                .expect("begin wide command buffer");
            record_wide(
                &mut recorder,
                &bench.kernels,
                &wide_tmp,
                &wide_out,
                &wide_param0,
                &wide_param1,
            )
            .expect("record wide sequence");
            let queue = *bench.context.queue.lock().expect("queue lock");
            recorder
                .submit(queue, bench.fences.fence(0).expect("fence"))
                .expect("submit wide");
            assert!(
                bench
                    .fences
                    .wait(0, 60_000_000_000)
                    .expect("wait wide fence"),
                "wide fence timeout"
            );
            bench.fences.reset(0).expect("reset wide fence");
            black_box(bench.out.buffer().buffer());
        });
    });
    group.bench_function("non_graph_wide_record_only", |b| {
        b.iter(|| {
            let mut recorder = bench
                .command_pool
                .begin(0)
                .expect("begin wide command buffer");
            record_wide(
                &mut recorder,
                &bench.kernels,
                &wide_tmp,
                &wide_out,
                &wide_param0,
                &wide_param1,
            )
            .expect("record wide sequence");
            let command_buffer = recorder.finish().expect("end wide command buffer");
            black_box(command_buffer);
        });
    });
    group.finish();
}

criterion_group!(benches, graph_replay);
criterion_main!(benches);
