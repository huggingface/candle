//! Graph capture/replay infrastructure tests.

use std::sync::{Arc, Mutex};

use candle_vulkan_kernels::kernel_ash::AshKernels;
use candle_vulkan_kernels::kernels::binary_slang::call_binary_slang;
use candle_vulkan_kernels::kernels::const_set::call_const_set_f32;
use candle_vulkan_kernels::kernels::gemm::call_gemm_slang;
use candle_vulkan_kernels::push_constants::{BinaryParams, ConstSetParams, GemmParams};
use candle_vulkan_kernels::runtime::{
    buffer_usage, BufferView, CommandPoolRing, CommandRecorder, DescriptorResources, FenceRing,
    GpuAllocator, GpuBuffer, Graph, GraphArena, GraphArenaLocation, GraphArenaRegion, GraphConfig,
    GraphParams, GraphSyncMode, VulkanContext, VulkanContextOptions,
};
use candle_vulkan_kernels::{KernelName, Source, VulkanKernelError};
use gpu_allocator::MemoryLocation;

const SEQ_LEN: usize = 256;
const GEMM_DIM: usize = 16;
const SLOT_REGION_BYTES: u64 = 64 * 1024;
const ARENA_CHUNK_BYTES: u64 = 256 * 1024;

fn test_gpu_id() -> usize {
    std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

fn test_context(
    descriptor_buffer: Option<bool>,
    timeline_semaphore: Option<bool>,
) -> Arc<VulkanContext> {
    VulkanContext::new(VulkanContextOptions {
        gpu_id: test_gpu_id(),
        validation: std::env::var("CANDLE_VULKAN_VALIDATION").is_ok(),
        descriptor_buffer,
        timeline_semaphore,
    })
    .expect("vulkan context")
}

struct Resources {
    // Declared before `context` so they drop first while the Vulkan device
    // is still alive (Rust drops struct fields in declaration order).
    command_pool: CommandPoolRing,
    fences: FenceRing,
    kernels: Arc<AshKernels>,
    descriptors: Arc<DescriptorResources>,
    allocator: Arc<GpuAllocator>,
    context: Arc<VulkanContext>,
}

impl Resources {
    fn new(descriptor_buffer: Option<bool>, timeline_semaphore: Option<bool>) -> Self {
        let context = test_context(descriptor_buffer, timeline_semaphore);
        let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
        let descriptors = Arc::new(
            DescriptorResources::new(&context, allocator.clone(), 4, 4096, 16384)
                .expect("descriptor resources"),
        );
        let kernels = Arc::new(
            AshKernels::new(context.clone(), allocator.clone(), descriptors.clone())
                .expect("kernels"),
        );
        let command_pool = CommandPoolRing::new(
            &context.device,
            context.queue_family_index,
            2,
            context.descriptor_buffer_device().cloned(),
        )
        .expect("command pool");
        let fences = FenceRing::new(&context.device, 2).expect("fences");
        Self {
            command_pool,
            fences,
            kernels,
            descriptors,
            allocator,
            context,
        }
    }
}

fn host_buffer(allocator: &Arc<GpuAllocator>, bytes: u64, name: &str) -> Arc<GpuBuffer> {
    Arc::new(
        GpuBuffer::new(
            allocator.clone(),
            bytes,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            name,
        )
        .expect("host buffer"),
    )
}

fn host_view<T>(allocator: &Arc<GpuAllocator>, len: usize, name: &str) -> BufferView<T> {
    let bytes = (len * std::mem::size_of::<T>()) as u64;
    let buffer = host_buffer(allocator, bytes, name);
    BufferView::new(buffer, 0, len)
}

fn read_f32(view: &BufferView<f32>) -> Vec<f32> {
    view.buffer()
        .invalidate_mapped_range(view.offset(), view.size())
        .expect("invalidate output");
    let bytes = view
        .buffer()
        .read_mapped(view.offset(), view.size() as usize)
        .expect("read output");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect()
}

fn fill_weights(allocator: &Arc<GpuAllocator>) -> Arc<GpuBuffer> {
    let mut values = vec![0.0f32; GEMM_DIM * GEMM_DIM];
    for row in 0..GEMM_DIM {
        for col in 0..GEMM_DIM {
            values[row * GEMM_DIM + col] = ((row * 17 + col * 31) % 23) as f32 * 0.125 - 1.0;
        }
    }
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let buffer = host_buffer(allocator, bytes.len() as u64, "graph-test-weights");
    buffer.write_mapped(0, &bytes).expect("write weights");
    buffer
        .flush_mapped_range(0, bytes.len() as u64)
        .expect("flush weights");
    buffer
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

/// Records the add/mul/GEMM sequence shared by the graph and non-graph
/// paths. `param0`/`param1` are scalar views into the dynamic parameter
/// block (`GraphParams::scalar0`/`scalar1`).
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

/// Records a simpler `out = 7 + scalar0` sequence used for multi-slot and
/// lifetime tests.
fn record_add_scalar(
    recorder: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    tmp: &BufferView<f32>,
    out: &BufferView<f32>,
    param0: &BufferView<f32>,
    len: usize,
) -> Result<(), VulkanKernelError> {
    call_const_set_f32(
        recorder,
        kernels,
        tmp,
        &ConstSetParams {
            count: len as u64,
            value: 7.0,
        },
        len,
    )?;
    let binary = binary_scalar_params(len);
    call_binary_slang(
        recorder,
        kernels,
        Source::BinarySlang,
        KernelName::BinaryAddF32,
        tmp,
        param0,
        out,
        &binary,
        len,
    )
}

struct NonGraphBuffers {
    a: BufferView<f32>,
    b: BufferView<f32>,
    c: BufferView<f32>,
    out: BufferView<f32>,
    params: Arc<GpuBuffer>,
}

impl NonGraphBuffers {
    fn new(allocator: &Arc<GpuAllocator>) -> Self {
        Self {
            a: host_view(allocator, SEQ_LEN, "nongraph-a"),
            b: host_view(allocator, SEQ_LEN, "nongraph-b"),
            c: host_view(allocator, SEQ_LEN, "nongraph-c"),
            out: host_view(allocator, SEQ_LEN, "nongraph-out"),
            params: host_buffer(allocator, 256, "nongraph-params"),
        }
    }

    fn run(
        &self,
        resources: &Resources,
        weights: &BufferView<f32>,
        params: &GraphParams,
    ) -> Vec<f32> {
        self.params
            .write_mapped(0, params.as_bytes())
            .expect("write params");
        self.params
            .flush_mapped_range(0, GraphParams::SIZE_U64)
            .expect("flush params");
        let param0 = BufferView::<f32>::new(self.params.clone(), 0, 1);
        let param1 = BufferView::<f32>::new(self.params.clone(), 4, 1);
        resources
            .descriptors
            .prepare(0, 4096, 16384)
            .expect("prepare descriptors");
        let mut recorder = resources.command_pool.begin(0).expect("begin non-graph");
        record_sequence(
            &mut recorder,
            &resources.kernels,
            &self.a,
            &self.b,
            &self.c,
            &self.out,
            &param0,
            &param1,
            weights,
        )
        .expect("record non-graph sequence");
        let queue = *resources.context.queue.lock().expect("queue lock");
        recorder
            .submit(queue, resources.fences.fence(0).expect("fence"))
            .expect("submit non-graph sequence");
        assert!(
            resources
                .fences
                .wait(0, 60_000_000_000)
                .expect("wait non-graph"),
            "non-graph fence timed out"
        );
        resources.fences.reset(0).expect("reset non-graph fence");
        read_f32(&self.out)
    }
}

fn cpu_reference(params: &GraphParams, weights: &[f32]) -> Vec<f32> {
    let cval = (1.5 + params.scalar0) * params.scalar1;
    let mut out = vec![0.0f32; SEQ_LEN];
    for row in 0..GEMM_DIM {
        for col in 0..GEMM_DIM {
            let mut acc = 0.0f32;
            for k in 0..GEMM_DIM {
                acc += cval * weights[k * GEMM_DIM + col];
            }
            out[row * GEMM_DIM + col] = acc;
        }
    }
    out
}

#[test]
fn graph_replay_add_mul_gemm_matches_non_graph() {
    for descriptor_buffer in [Some(true), Some(false)] {
        let resources = Resources::new(descriptor_buffer, None);
        let weights_buffer = fill_weights(&resources.allocator);
        let weights_view = BufferView::<f32>::new(weights_buffer.clone(), 0, SEQ_LEN);
        let mut weights_values = vec![0.0f32; SEQ_LEN];
        {
            let bytes = weights_buffer.read_mapped(0, SEQ_LEN * 4).expect("weights");
            for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                weights_values[index] = f32::from_ne_bytes(*chunk);
            }
        }
        let non_graph = NonGraphBuffers::new(&resources.allocator);
        let outputs: Arc<Mutex<Vec<Option<BufferView<f32>>>>> =
            Arc::new(Mutex::new(vec![None, None]));
        let kernels = resources.kernels.clone();
        let weights_for_capture = weights_buffer.clone();
        let outputs_for_capture = outputs.clone();
        let config = GraphConfig {
            slots: 2,
            slot_region_bytes: SLOT_REGION_BYTES,
            param_block_bytes: 256,
            arena_chunk_bytes: ARENA_CHUNK_BYTES,
            arena_location: GraphArenaLocation::Host,
            sync_mode: GraphSyncMode::Auto,
        };
        let graph = Graph::capture(
            resources.context.clone(),
            resources.allocator.clone(),
            config,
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
                    &kernels,
                    &a,
                    &b,
                    &c,
                    &out,
                    &param0,
                    &param1,
                    &weights,
                )?;
                outputs_for_capture.lock().expect("outputs lock")[capture.slot()] = Some(out);
                Ok(())
            },
        )
        .expect("capture graph");
        assert_eq!(graph.slot_count(), 2);
        let expected_sync = if resources.context.capabilities.timeline_semaphore {
            GraphSyncMode::Timeline
        } else {
            GraphSyncMode::Fences
        };
        assert_eq!(graph.sync_mode(), expected_sync);
        assert_eq!(
            graph.uses_descriptor_buffer(),
            resources.context.capabilities.descriptor_buffer
        );
        assert_eq!(graph.arena_chunk_count(), 1);
        let initial_desc: Vec<_> = (0..2)
            .map(|slot| graph.descriptor_stats(slot).expect("descriptor stats"))
            .collect();
        for (slot, stats) in initial_desc.iter().enumerate() {
            assert_eq!(
                stats.descriptor_buffer, resources.context.capabilities.descriptor_buffer,
                "slot {slot} descriptor mode"
            );
            assert!(stats.sets_allocated > 0, "slot {slot} captured descriptors");
            assert!(stats.chunks > 0, "slot {slot} descriptor chunks");
        }
        let mut previous_output: Option<Vec<f32>> = None;
        for iter in 0..8u32 {
            let params = GraphParams {
                scalar0: 0.25 + iter as f32 * 0.5,
                scalar1: 1.0 + iter as f32 * 0.125,
                token_id: 100 + iter,
                kv_offset: iter * 4,
                kv_seqlen: 1 + iter,
                rope_offset: iter,
                flags: 0x5,
                reserved: 0,
            };
            graph.replay_sync(&params).expect("graph replay");
            assert_eq!(graph.replay_count(), iter as u64 + 1);
            let slot = (iter as usize) % 2;
            let output_view = outputs.lock().expect("outputs lock")[slot]
                .clone()
                .expect("captured output");
            let graph_values = read_f32(&output_view);
            let non_graph_values = non_graph.run(&resources, &weights_view, &params);
            assert_eq!(
                graph_values, non_graph_values,
                "graph vs non-graph mismatch at iter {iter} (slot {slot})"
            );
            let reference = cpu_reference(&params, &weights_values);
            for (index, (actual, expected)) in graph_values.iter().zip(reference.iter()).enumerate()
            {
                let tolerance = 1e-4 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "cpu mismatch iter {iter} element {index}: {actual} vs {expected}"
                );
            }
            if let Some(previous) = &previous_output {
                assert_ne!(
                    previous, &graph_values,
                    "changing GraphParams must change the replay result"
                );
            }
            previous_output = Some(graph_values);
            assert_eq!(
                graph.arena_chunk_count(),
                1,
                "replay must not allocate arena chunks"
            );
            for (slot, initial) in initial_desc.iter().enumerate() {
                let current = graph.descriptor_stats(slot).expect("descriptor stats");
                assert_eq!(
                    current.sets_allocated, initial.sets_allocated,
                    "replay must not allocate descriptor sets"
                );
                assert_eq!(
                    current.chunks, initial.chunks,
                    "replay must not allocate descriptor chunks"
                );
            }
        }
        graph.wait_all().expect("wait all");
        drop(graph);
    }
}

#[test]
fn graph_multi_slot_in_flight_and_drop_lifetime() {
    let resources = Resources::new(None, None);
    let outputs: Arc<Mutex<Vec<Option<BufferView<f32>>>>> =
        Arc::new(Mutex::new(vec![None, None, None]));
    let kernels = resources.kernels.clone();
    let outputs_for_capture = outputs.clone();
    let config = GraphConfig {
        slots: 3,
        slot_region_bytes: SLOT_REGION_BYTES,
        param_block_bytes: 256,
        arena_chunk_bytes: ARENA_CHUNK_BYTES,
        arena_location: GraphArenaLocation::Host,
        sync_mode: GraphSyncMode::Auto,
    };
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        config,
        move |capture| {
            let tmp = capture.alloc::<f32>(16)?;
            let out = capture.alloc::<f32>(16)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            record_add_scalar(capture.recorder(), &kernels, &tmp, &out, &param0, 16)?;
            outputs_for_capture.lock().expect("outputs lock")[capture.slot()] = Some(out);
            Ok(())
        },
    )
    .expect("capture graph");
    assert_eq!(graph.slot_count(), 3);

    let mut handles = Vec::new();
    for iter in 0..3u32 {
        let params = GraphParams {
            scalar0: 100.0 + iter as f32,
            ..GraphParams::default()
        };
        let handle = graph.replay(&params).expect("submit replay");
        assert_eq!(handle.slot(), iter as usize);
        handles.push(handle);
    }
    // Fourth submission wraps to slot 0, which must wait for its earlier
    // in-flight submission before overwriting the slot parameters.
    let params4 = GraphParams {
        scalar0: 200.0,
        ..GraphParams::default()
    };
    let handle4 = graph.replay(&params4).expect("submit wrapped replay");
    assert_eq!(handle4.slot(), 0);
    // Waiting the superseded handle is harmless and must not wait for the
    // newer submission or fail.
    handles.remove(0).wait().expect("wait superseded slot 0");
    handles.remove(0).wait().expect("wait slot 1");
    handles.remove(0).wait().expect("wait slot 2");
    handle4.wait().expect("wait slot 0 replay");

    let read_slot = |slot: usize| -> Vec<f32> {
        let view = outputs.lock().expect("outputs lock")[slot]
            .clone()
            .expect("captured output");
        read_f32(&view)
    };
    assert!(read_slot(0).iter().all(|value| *value == 207.0));
    assert!(read_slot(1).iter().all(|value| *value == 108.0));
    assert!(read_slot(2).iter().all(|value| *value == 109.0));

    // Dropping the graph while a replay is still in flight must wait for
    // the submission before destroying its command buffer/descriptor memory.
    let params_drop = GraphParams {
        scalar0: 300.0,
        ..GraphParams::default()
    };
    let handle = graph
        .replay(&params_drop)
        .expect("submit drop-lifetime replay");
    let output_view = outputs.lock().expect("outputs lock")[handle.slot()]
        .clone()
        .expect("captured output");
    drop(handle);
    drop(graph);
    let values = read_f32(&output_view);
    assert!(
        values.iter().all(|value| *value == 307.0),
        "graph drop must wait for in-flight replay: {values:?}"
    );
}

#[test]
fn graph_sync_modes_and_timeline_fallback() {
    let resources = Resources::new(Some(false), Some(false));
    assert!(!resources.context.capabilities.timeline_semaphore);
    let outputs: Arc<Mutex<Vec<Option<BufferView<f32>>>>> = Arc::new(Mutex::new(vec![None, None]));
    let kernels = resources.kernels.clone();
    let outputs_for_capture = outputs.clone();
    let config = GraphConfig {
        slots: 2,
        slot_region_bytes: SLOT_REGION_BYTES,
        param_block_bytes: 256,
        arena_chunk_bytes: ARENA_CHUNK_BYTES,
        arena_location: GraphArenaLocation::Host,
        sync_mode: GraphSyncMode::Auto,
    };
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        config,
        move |capture| {
            let tmp = capture.alloc::<f32>(16)?;
            let out = capture.alloc::<f32>(16)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            record_add_scalar(capture.recorder(), &kernels, &tmp, &out, &param0, 16)?;
            outputs_for_capture.lock().expect("outputs lock")[capture.slot()] = Some(out);
            Ok(())
        },
    )
    .expect("capture fence fallback graph");
    assert_eq!(graph.sync_mode(), GraphSyncMode::Fences);
    graph
        .replay_sync(&GraphParams {
            scalar0: 11.0,
            ..GraphParams::default()
        })
        .expect("fence replay");
    let out = outputs.lock().expect("outputs lock")[0]
        .clone()
        .expect("output");
    assert!(read_f32(&out).iter().all(|value| *value == 18.0));
    graph.wait_all().expect("wait all");
    drop(graph);

    // Explicit timeline request on a context with the feature disabled must
    // fail clearly rather than silently creating a timeline semaphore.
    let err = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        GraphConfig {
            slots: 2,
            sync_mode: GraphSyncMode::Timeline,
            ..GraphConfig::default()
        },
        |_capture| Ok(()),
    )
    .expect_err("timeline unsupported must error");
    assert!(
        err.to_string().contains("timeline"),
        "unexpected error: {err}"
    );

    // Explicit fence mode works even when timeline semaphores are available.
    let timeline_context = test_context(Some(false), Some(true));
    if timeline_context.capabilities.timeline_semaphore {
        let allocator = Arc::new(GpuAllocator::new(&timeline_context).expect("allocator"));
        let kernels = Arc::new(
            AshKernels::new(
                timeline_context.clone(),
                allocator.clone(),
                Arc::new(
                    DescriptorResources::new(&timeline_context, allocator.clone(), 2, 1024, 4096)
                        .expect("descriptors"),
                ),
            )
            .expect("kernels"),
        );
        for (requested, expected) in [
            (GraphSyncMode::Auto, GraphSyncMode::Timeline),
            (GraphSyncMode::Timeline, GraphSyncMode::Timeline),
            (GraphSyncMode::Fences, GraphSyncMode::Fences),
        ] {
            let kernels = kernels.clone();
            let graph = Graph::capture(
                timeline_context.clone(),
                allocator.clone(),
                GraphConfig {
                    slots: 2,
                    slot_region_bytes: SLOT_REGION_BYTES,
                    arena_chunk_bytes: ARENA_CHUNK_BYTES,
                    arena_location: GraphArenaLocation::Host,
                    sync_mode: requested,
                    ..GraphConfig::default()
                },
                move |capture| {
                    let tmp = capture.alloc::<f32>(8)?;
                    let out = capture.alloc::<f32>(8)?;
                    let param0 = capture.params_view::<f32>(0, 1)?;
                    record_add_scalar(capture.recorder(), &kernels, &tmp, &out, &param0, 8)
                },
            )
            .expect("capture graph");
            assert_eq!(graph.sync_mode(), expected, "requested {requested:?}");
            graph
                .replay_sync(&GraphParams {
                    scalar0: 5.0,
                    ..GraphParams::default()
                })
                .expect("replay");
            graph.wait_all().expect("wait all");
        }
    }
}

#[test]
fn graph_arena_stable_offsets_growth_and_region_lifetime() {
    let context = test_context(Some(false), None);
    let allocator = Arc::new(GpuAllocator::new(&context).expect("allocator"));
    let arena = GraphArena::new(allocator.clone(), 4096, GraphArenaLocation::Host).expect("arena");
    assert_eq!(arena.chunk_count(), 0);
    let first = arena.allocate(1024, 256).expect("first allocation");
    assert_eq!(first.offset() % 256, 0);
    let second = arena.allocate(512, 64).expect("second allocation");
    assert_eq!(second.offset() % 64, 0);
    assert_eq!(first.buffer().buffer(), second.buffer().buffer());
    assert!(second.offset() >= first.offset() + first.size());
    assert_eq!(arena.chunk_count(), 1);
    // Exhausts the remainder of the first chunk and grows a second chunk;
    // earlier slices are unchanged.
    let third = arena.allocate(3000, 16).expect("third allocation");
    assert_eq!(arena.chunk_count(), 2);
    assert_ne!(first.buffer().buffer(), third.buffer().buffer());
    assert_eq!(first.offset(), 0);
    assert_eq!(arena.allocation_count(), 3);
    assert_eq!(arena.used_bytes(), 1024 + 512 + 3000);
    assert_eq!(arena.capacity_bytes(), 4096 + 4096);

    // Same allocation sequence yields deterministic offsets on a fresh arena.
    let arena2 =
        GraphArena::new(allocator.clone(), 4096, GraphArenaLocation::Host).expect("arena2");
    let first2 = arena2.allocate(1024, 256).expect("first2");
    let second2 = arena2.allocate(512, 64).expect("second2");
    let third2 = arena2.allocate(3000, 16).expect("third2");
    assert_eq!(
        (first.offset(), second.offset(), third.offset()),
        (first2.offset(), second2.offset(), third2.offset())
    );
    assert_eq!(
        (first.size(), second.size(), third.size()),
        (first2.size(), second2.size(), third2.size())
    );

    // Typed view and host visibility survive dropping the arena handle
    // because the slice owns a reference to the backing buffer.
    let typed: BufferView<f32> = first.view::<f32>().expect("f32 view");
    assert_eq!(typed.len(), 256);
    drop(arena);
    typed
        .buffer()
        .write_mapped(typed.offset(), &[1.5f32; 1].map(f32::to_ne_bytes).concat())
        .expect("write after arena drop");
    let bytes = typed
        .buffer()
        .read_mapped(typed.offset(), 4)
        .expect("read after arena drop");
    assert_eq!(f32::from_ne_bytes(bytes.as_chunks::<4>().0[0]), 1.5);
    drop(typed);

    // Region suballocation rejects allocations past its bound.
    let region_arena =
        GraphArena::new(allocator.clone(), 256, GraphArenaLocation::Host).expect("region arena");
    let region_slice = region_arena.allocate(256, 256).expect("region slice");
    let mut region = GraphArenaRegion::new(region_slice);
    assert_eq!(region.capacity_bytes(), 256);
    let a = region.allocate(128, 64).expect("region alloc a");
    let b = region.allocate(64, 32).expect("region alloc b");
    assert_eq!(b.offset() % 32, 0);
    assert!(b.offset() >= a.offset() + a.size());
    let err = region
        .allocate(65, 1)
        .expect_err("region must be exhaustible");
    assert!(err.to_string().contains("exhausted"), "unexpected: {err}");
    assert_eq!(region.allocation_count(), 2);
    assert_eq!(region.used_bytes(), 192);
}

#[test]
fn graph_capture_errors_invalidation_and_cleanup() {
    let resources = Resources::new(None, None);
    // Invalid configurations are rejected before touching the device.
    for config in [
        GraphConfig {
            slots: 1,
            ..GraphConfig::default()
        },
        GraphConfig {
            slots: 5,
            ..GraphConfig::default()
        },
        GraphConfig {
            slot_region_bytes: 0,
            ..GraphConfig::default()
        },
        GraphConfig {
            param_block_bytes: 16,
            ..GraphConfig::default()
        },
        GraphConfig {
            arena_chunk_bytes: 0,
            ..GraphConfig::default()
        },
    ] {
        let err = Graph::capture(
            resources.context.clone(),
            resources.allocator.clone(),
            config,
            |_| Ok(()),
        )
        .expect_err("invalid config must fail");
        assert!(
            err.to_string().contains("graph"),
            "unexpected config error: {err}"
        );
    }

    // Unsupported host-data upload in capture mode is rejected.
    let err = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: SLOT_REGION_BYTES,
            arena_chunk_bytes: ARENA_CHUNK_BYTES,
            arena_location: GraphArenaLocation::Host,
            ..GraphConfig::default()
        },
        move |capture| {
            let dst = capture.alloc::<u32>(4)?;
            capture.recorder().update_buffer(&dst, &[1u32, 2, 3, 4])?;
            Ok(())
        },
    )
    .expect_err("update_buffer in capture must fail");
    assert!(
        err.to_string().contains("update_buffer"),
        "unexpected capture error: {err}"
    );

    // Slot region exhaustion surfaces as a capture error.
    let err = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: 256,
            arena_chunk_bytes: 1024,
            arena_location: GraphArenaLocation::Host,
            ..GraphConfig::default()
        },
        move |capture| {
            let _ = capture.alloc::<f32>(128)?;
            Ok(())
        },
    )
    .expect_err("region exhaustion must fail");
    assert!(
        err.to_string().contains("exhausted"),
        "unexpected region error: {err}"
    );

    // Failure while recording a later slot drops the earlier slot cleanly.
    let kernels = resources.kernels.clone();
    let err = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: SLOT_REGION_BYTES,
            arena_chunk_bytes: ARENA_CHUNK_BYTES,
            arena_location: GraphArenaLocation::Host,
            ..GraphConfig::default()
        },
        move |capture| {
            let tmp = capture.alloc::<f32>(8)?;
            let out = capture.alloc::<f32>(8)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            record_add_scalar(capture.recorder(), &kernels, &tmp, &out, &param0, 8)?;
            if capture.slot() == 1 {
                return Err(VulkanKernelError::Message("slot failure".into()));
            }
            Ok(())
        },
    )
    .expect_err("slot failure must fail capture");
    assert!(
        err.to_string().contains("slot failure"),
        "unexpected: {err}"
    );

    // A valid graph still captures after those failures, and invalidation
    // rejects later replays while wait_all remains safe.
    let kernels = resources.kernels.clone();
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        GraphConfig {
            slots: 2,
            slot_region_bytes: SLOT_REGION_BYTES,
            arena_chunk_bytes: ARENA_CHUNK_BYTES,
            arena_location: GraphArenaLocation::Host,
            ..GraphConfig::default()
        },
        move |capture| {
            let tmp = capture.alloc::<f32>(8)?;
            let out = capture.alloc::<f32>(8)?;
            let param0 = capture.params_view::<f32>(0, 1)?;
            record_add_scalar(capture.recorder(), &kernels, &tmp, &out, &param0, 8)
        },
    )
    .expect("capture after errors");
    graph
        .replay_sync(&GraphParams {
            scalar0: 1.0,
            ..GraphParams::default()
        })
        .expect("replay before invalidation");
    graph.invalidate();
    assert!(graph.is_invalidated());
    let err = graph
        .replay(&GraphParams::default())
        .expect_err("invalidated graph must reject replay");
    assert!(err.to_string().contains("invalidated"), "unexpected: {err}");
    graph.wait_all().expect("wait all after invalidation");
    drop(graph);
}

fn read_raw<T>(view: &BufferView<T>) -> Vec<u8> {
    view.buffer()
        .invalidate_mapped_range(view.offset(), view.size())
        .expect("invalidate");
    view.buffer()
        .read_mapped(view.offset(), view.size() as usize)
        .expect("read mapped")
        .to_vec()
}

fn read_u32(view: &BufferView<u32>) -> u32 {
    let raw = read_raw(view);
    u32::from_ne_bytes(raw[..4].try_into().expect("u32 bytes"))
}

fn read_f16(view: &BufferView<half::f16>) -> Vec<f32> {
    let raw = read_raw(view);
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| half::f16::from_bits(u16::from_ne_bytes(*chunk)).to_f32())
        .collect()
}

fn write_f32(view: &BufferView<f32>, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    view.buffer()
        .write_mapped(view.offset(), &bytes)
        .expect("write f32");
    view.buffer()
        .flush_mapped_range(view.offset(), view.size())
        .expect("flush f32");
}

fn filled_f32(
    allocator: &Arc<GpuAllocator>,
    len: usize,
    name: &str,
    f: impl Fn(usize) -> f32,
) -> BufferView<f32> {
    let view = host_view::<f32>(allocator, len, name);
    let values: Vec<f32> = (0..len).map(f).collect();
    write_f32(&view, &values);
    view
}

fn filled_zero_f16(allocator: &Arc<GpuAllocator>, len: usize, name: &str) -> BufferView<half::f16> {
    let view = host_view::<half::f16>(allocator, len, name);
    let bytes = vec![0u8; view.size() as usize];
    view.buffer()
        .write_mapped(view.offset(), &bytes)
        .expect("zero f16");
    view.buffer()
        .flush_mapped_range(view.offset(), view.size())
        .expect("flush zero f16");
    view
}

fn non_graph_submit<F>(resources: &Resources, record: F)
where
    F: FnOnce(&mut CommandRecorder<'_>) -> Result<(), VulkanKernelError>,
{
    resources
        .descriptors
        .prepare(0, 4096, 65536)
        .expect("prepare descriptors");
    let mut recorder = resources.command_pool.begin(0).expect("begin command");
    record(&mut recorder).expect("record non-graph");
    let queue = *resources.context.queue.lock().expect("queue lock");
    recorder
        .submit(queue, resources.fences.fence(0).expect("fence"))
        .expect("submit non-graph");
    assert!(
        resources
            .fences
            .wait(0, 60_000_000_000)
            .expect("wait non-graph"),
        "non-graph fence timed out"
    );
    resources.fences.reset(0).expect("reset fence");
}

fn graph_params_with(kv_offset: u32, kv_seqlen: u32, rope_offset: u32, flags: u32) -> GraphParams {
    GraphParams {
        kv_offset,
        kv_seqlen,
        rope_offset,
        flags,
        ..GraphParams::default()
    }
}

#[test]
fn decode_token_select_graph_uses_params_or_previous_buffer() {
    use candle_vulkan_kernels::kernels::decode_token_select_slang::call_decode_token_select_slang;
    use candle_vulkan_kernels::runtime::GraphArenaLocation;

    let resources = Resources::new(Some(true), None);
    let src = host_view::<u32>(&resources.allocator, 1, "token-src");
    let mut outputs = Vec::new();
    let config = GraphConfig {
        slots: 2,
        slot_region_bytes: 64 * 1024,
        param_block_bytes: candle_vulkan_kernels::runtime::GRAPH_PARAM_BLOCK_BYTES,
        arena_chunk_bytes: 256 * 1024,
        arena_location: GraphArenaLocation::Host,
        sync_mode: GraphSyncMode::Auto,
    };
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        config,
        |capture| {
            let dst = capture.alloc::<u32>(1)?;
            let ctrl = capture.params_view::<u32>(0, 8)?;
            let src_view = BufferView::<u32>::new(src.buffer().clone(), 0, 1);
            call_decode_token_select_slang(
                capture.recorder(),
                &resources.kernels,
                &ctrl,
                &src_view,
                &dst,
            )?;
            outputs.push(dst);
            Ok(())
        },
    )
    .expect("capture token select graph");

    let replay = |params: &GraphParams| {
        let replay = graph.replay(params).expect("replay token select");
        let slot = replay.slot();
        replay.wait().expect("wait token select");
        slot
    };
    let slot = replay(&GraphParams {
        token_id: 42,
        flags: 1,
        ..GraphParams::default()
    });
    assert_eq!(read_u32(&outputs[slot]), 42);

    src.buffer()
        .write_mapped(0, &7u32.to_ne_bytes())
        .expect("write src token");
    src.buffer()
        .flush_mapped_range(0, 4)
        .expect("flush src token");
    let slot = replay(&GraphParams::default());
    assert_eq!(read_u32(&outputs[slot]), 7);

    let slot = replay(&GraphParams {
        token_id: 123,
        flags: 1,
        ..GraphParams::default()
    });
    assert_eq!(read_u32(&outputs[slot]), 123);
}

#[test]
fn qk_norm_rope_kv_graph_matches_non_graph_across_offsets() {
    use candle_vulkan_kernels::kernels::qk_norm_rope_kv_slang::{
        call_qk_norm_rope_kv_graph_slang, call_qk_norm_rope_kv_slang,
    };
    use candle_vulkan_kernels::push_constants::QkNormRopeKvParams;
    use candle_vulkan_kernels::runtime::GraphArenaLocation;
    use half::f16;

    let resources = Resources::new(Some(true), None);
    let (q_heads, kv_heads, d, max_len, max_pos, eps) =
        (2usize, 1usize, 8usize, 16usize, 8usize, 0.1f32);
    let half_d = d / 2;
    let q = filled_f32(&resources.allocator, q_heads * d, "qk-q", |i| {
        ((i * 7) % 13) as f32 * 0.1 - 0.6
    });
    let k = filled_f32(&resources.allocator, kv_heads * d, "qk-k", |i| {
        ((i * 5) % 11) as f32 * 0.1 - 0.5
    });
    let v = filled_f32(&resources.allocator, kv_heads * d, "qk-v", |i| {
        ((i * 3) % 9) as f32 * 0.2 - 0.7
    });
    let q_alpha = filled_f32(&resources.allocator, d, "qk-qa", |i| 1.0 + i as f32 * 0.05);
    let k_alpha = filled_f32(&resources.allocator, d, "qk-ka", |i| 0.9 + i as f32 * 0.04);
    let cos = filled_f32(&resources.allocator, max_pos * half_d, "qk-cos", |i| {
        ((i * 3) % 17) as f32 * 0.02 - 0.1
    });
    let sin = filled_f32(&resources.allocator, max_pos * half_d, "qk-sin", |i| {
        ((i * 5) % 19) as f32 * 0.02 - 0.15
    });
    let graph_k_cache = filled_zero_f16(&resources.allocator, kv_heads * max_len * d, "qk-kc");
    let graph_v_cache = filled_zero_f16(&resources.allocator, kv_heads * max_len * d, "qk-vc");

    let mut graph_outputs = Vec::new();
    let config = GraphConfig {
        slots: 2,
        slot_region_bytes: 64 * 1024,
        param_block_bytes: candle_vulkan_kernels::runtime::GRAPH_PARAM_BLOCK_BYTES,
        arena_chunk_bytes: 256 * 1024,
        arena_location: GraphArenaLocation::Host,
        sync_mode: GraphSyncMode::Auto,
    };
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        config,
        |capture| {
            let q_out = capture.alloc::<f32>(q_heads * d)?;
            let k_out = capture.alloc::<f32>(kv_heads * d)?;
            let ctrl = capture.params_view::<u32>(0, 8)?;
            let params = QkNormRopeKvParams {
                head_dim: d as u64,
                q_heads: q_heads as u64,
                kv_heads: kv_heads as u64,
                cache_stride: (max_len * d) as u64,
                cache_row: 0,
                eps,
            };
            call_qk_norm_rope_kv_graph_slang(
                capture.recorder(),
                &resources.kernels,
                Source::QkNormRopeKvGraph,
                KernelName::QkNormRopeKvGraph,
                &q,
                &k,
                &v,
                &q_alpha,
                &k_alpha,
                &cos,
                &sin,
                &q_out,
                &k_out,
                &graph_k_cache,
                &graph_v_cache,
                &ctrl,
                &params,
                q_heads + 2 * kv_heads,
            )?;
            graph_outputs.push((q_out, k_out));
            Ok(())
        },
    )
    .expect("capture qk graph");

    let run_reference = |offset: usize| {
        let q_out = host_view::<f32>(&resources.allocator, q_heads * d, "qk-ref-qout");
        let k_out = host_view::<f32>(&resources.allocator, kv_heads * d, "qk-ref-kout");
        let k_cache = filled_zero_f16(&resources.allocator, kv_heads * max_len * d, "qk-ref-kc");
        let v_cache = filled_zero_f16(&resources.allocator, kv_heads * max_len * d, "qk-ref-vc");
        let cos_row = BufferView::<f32>::new(
            cos.buffer().clone(),
            cos.offset() + (offset * half_d * std::mem::size_of::<f32>()) as u64,
            half_d,
        );
        let sin_row = BufferView::<f32>::new(
            sin.buffer().clone(),
            sin.offset() + (offset * half_d * std::mem::size_of::<f32>()) as u64,
            half_d,
        );
        let params = QkNormRopeKvParams {
            head_dim: d as u64,
            q_heads: q_heads as u64,
            kv_heads: kv_heads as u64,
            cache_stride: (max_len * d) as u64,
            cache_row: offset as u64,
            eps,
        };
        non_graph_submit(&resources, |cbb| {
            call_qk_norm_rope_kv_slang::<f16>(
                cbb,
                &resources.kernels,
                Source::QkNormRopeKv,
                KernelName::QkNormRopeKv,
                &q,
                &k,
                &v,
                &q_alpha,
                &k_alpha,
                &cos_row,
                &sin_row,
                &q_out,
                &k_out,
                &k_cache,
                &v_cache,
                &params,
                q_heads + 2 * kv_heads,
            )
        });
        (
            read_f32(&q_out),
            read_f32(&k_out),
            read_f16(&k_cache),
            read_f16(&v_cache),
        )
    };

    let mut expected_k = vec![0.0f32; kv_heads * max_len * d];
    let mut expected_v = vec![0.0f32; kv_heads * max_len * d];
    for offset in [0usize, 1, 5, 7, 2, 3] {
        let (ref_q, ref_k, ref_kc, ref_vc) = run_reference(offset);
        for r in 0..kv_heads {
            let base = (r * max_len + offset) * d;
            expected_k[base..base + d].copy_from_slice(&ref_kc[base..base + d]);
            expected_v[base..base + d].copy_from_slice(&ref_vc[base..base + d]);
        }
        let replay = graph
            .replay(&graph_params_with(offset as u32, 0, offset as u32, 0))
            .expect("replay qk graph");
        let slot = replay.slot();
        replay.wait().expect("wait qk graph");
        let (got_q, got_k) = &graph_outputs[slot];
        let got_q = read_f32(got_q);
        let got_k = read_f32(got_k);
        for (a, b) in got_q.iter().zip(ref_q.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "q mismatch at offset {offset}: {a} vs {b}"
            );
        }
        for (a, b) in got_k.iter().zip(ref_k.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "k mismatch at offset {offset}: {a} vs {b}"
            );
        }
        let got_kc = read_f16(&graph_k_cache);
        let got_vc = read_f16(&graph_v_cache);
        for (i, (a, b)) in got_kc.iter().zip(expected_k.iter()).enumerate() {
            assert!(
                (a - b).abs() < 3e-3,
                "kcache[{i}] at offset {offset}: {a} vs {b}"
            );
        }
        for (i, (a, b)) in got_vc.iter().zip(expected_v.iter()).enumerate() {
            assert!(
                (a - b).abs() < 3e-3,
                "vcache[{i}] at offset {offset}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn decode_attention_graph_matches_non_graph_across_kv_lengths() {
    use candle_vulkan_kernels::kernels::decode_attention_slang::{
        call_decode_attention_graph_slang, call_decode_attention_slang, DECODE_ATTENTION_CHUNK,
    };
    use candle_vulkan_kernels::push_constants::{
        DecodeAttentionGraphParams, DecodeAttentionParams,
    };
    use candle_vulkan_kernels::runtime::GraphArenaLocation;
    use half::f16;

    let resources = Resources::new(Some(true), None);
    let (num_heads, num_kv_heads, head_dim, max_len) = (2usize, 1usize, 8usize, 300usize);
    let max_chunks = max_len.div_ceil(DECODE_ATTENTION_CHUNK);
    let q = filled_f32(&resources.allocator, num_heads * head_dim, "attn-q", |i| {
        ((i * 11) % 17) as f32 * 0.1 - 0.8
    });
    let k_host = host_view::<f16>(
        &resources.allocator,
        num_kv_heads * max_len * head_dim,
        "attn-k",
    );
    let v_host = host_view::<f16>(
        &resources.allocator,
        num_kv_heads * max_len * head_dim,
        "attn-v",
    );
    let k_vals: Vec<f16> = (0..num_kv_heads * max_len * head_dim)
        .map(|i| f16::from_f32(((i * 7) % 23) as f32 * 0.05 - 0.5))
        .collect();
    let v_vals: Vec<f16> = (0..num_kv_heads * max_len * head_dim)
        .map(|i| f16::from_f32(((i * 5) % 19) as f32 * 0.04 - 0.35))
        .collect();
    let write_f16 = |view: &BufferView<f16>, vals: &[f16]| {
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| v.to_bits().to_ne_bytes())
            .collect();
        view.buffer()
            .write_mapped(view.offset(), &bytes)
            .expect("write f16");
        view.buffer()
            .flush_mapped_range(view.offset(), view.size())
            .expect("flush f16");
    };
    write_f16(&k_host, &k_vals);
    write_f16(&v_host, &v_vals);
    let kv_stride = max_len * head_dim;
    let scratch_len = num_heads * max_chunks * (2 + head_dim);
    let scale = 0.25f32;

    let mut graph_outputs = Vec::new();
    let config = GraphConfig {
        slots: 2,
        slot_region_bytes: 256 * 1024,
        param_block_bytes: candle_vulkan_kernels::runtime::GRAPH_PARAM_BLOCK_BYTES,
        arena_chunk_bytes: 512 * 1024,
        arena_location: GraphArenaLocation::Host,
        sync_mode: GraphSyncMode::Auto,
    };
    let graph = Graph::capture(
        resources.context.clone(),
        resources.allocator.clone(),
        config,
        |capture| {
            let scratch = capture.alloc::<f32>(scratch_len)?;
            let out = capture.alloc::<f32>(num_heads * head_dim)?;
            let ctrl = capture.params_view::<u32>(0, 8)?;
            let params = DecodeAttentionGraphParams {
                num_heads: num_heads as u64,
                num_kv_heads: num_kv_heads as u64,
                head_dim: head_dim as u64,
                kv_len: 0,
                kv_stride: kv_stride as u64,
                scale,
                max_chunks: max_chunks as u64,
            };
            call_decode_attention_graph_slang(
                capture.recorder(),
                &resources.kernels,
                &q,
                &k_host,
                &v_host,
                &scratch,
                &out,
                &ctrl,
                &params,
                num_heads,
                max_chunks,
            )?;
            graph_outputs.push(out);
            Ok(())
        },
    )
    .expect("capture attention graph");

    for kv_len in [1usize, 5, 63, 127, 128, 129, 255, 300, 17] {
        let num_chunks = kv_len.div_ceil(DECODE_ATTENTION_CHUNK);
        let ref_scratch = host_view::<f32>(
            &resources.allocator,
            num_heads * num_chunks * (2 + head_dim),
            "attn-ref-scratch",
        );
        let ref_out = host_view::<f32>(&resources.allocator, num_heads * head_dim, "attn-ref-out");
        let params = DecodeAttentionParams {
            num_heads: num_heads as u64,
            num_kv_heads: num_kv_heads as u64,
            head_dim: head_dim as u64,
            kv_len: kv_len as u64,
            kv_stride: kv_stride as u64,
            scale,
        };
        non_graph_submit(&resources, |cbb| {
            call_decode_attention_slang(
                cbb,
                &resources.kernels,
                &q,
                &k_host,
                &v_host,
                &ref_scratch,
                &ref_out,
                &params,
                num_heads,
                num_chunks,
            )
        });
        let reference = read_f32(&ref_out);

        let replay = graph
            .replay(&graph_params_with(0, kv_len as u32, 0, 0))
            .expect("replay attention graph");
        let slot = replay.slot();
        replay.wait().expect("wait attention graph");
        let got = read_f32(&graph_outputs[slot]);
        for (i, (a, b)) in got.iter().zip(reference.iter()).enumerate() {
            assert!(
                (a - b).abs() < 2e-4,
                "attention mismatch at kv_len {kv_len} idx {i}: {a} vs {b}"
            );
        }
    }
}
