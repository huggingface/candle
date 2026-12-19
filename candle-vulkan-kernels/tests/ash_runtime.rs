//! End-to-end smoke test for the `ash`/`gpu-allocator` runtime.

use std::sync::Arc;

use candle_vulkan_kernels::kernel_ash::AshKernels;
use candle_vulkan_kernels::kernels::const_set::call_const_set_f32;
use candle_vulkan_kernels::push_constants::ConstSetParams;
use candle_vulkan_kernels::runtime::{
    buffer_usage, BufferView, CommandPoolRing, DescriptorPoolRing, FenceRing, GpuAllocator,
    GpuBuffer, VulkanContext, VulkanContextOptions,
};
use gpu_allocator::MemoryLocation;

#[test]
fn const_set_f32_roundtrip() {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let context = VulkanContext::new(VulkanContextOptions {
        gpu_id,
        validation: std::env::var("CANDLE_VULKAN_VALIDATION").is_ok(),
    })
    .expect("vulkan context");
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptor_pool =
        Arc::new(DescriptorPoolRing::new(&context.device, 2, 64, 256).expect("descriptor pool"));
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptor_pool).expect("kernels"),
    );
    let command_pool =
        CommandPoolRing::new(&context.device, context.queue_family_index, 2).expect("command pool");
    let fences = FenceRing::new(&context.device, 2).expect("fences");

    let buffer = GpuBuffer::new(
        allocator,
        256 * std::mem::size_of::<f32>() as u64,
        buffer_usage(),
        MemoryLocation::CpuToGpu,
        "const-set-f32",
    )
    .expect("output buffer");
    let output: BufferView<f32> = BufferView::new(Arc::new(buffer), 0, 256);
    let params = ConstSetParams {
        count: 256,
        value: 7.25,
    };

    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    call_const_set_f32(&mut recorder, &kernels, &output, &params, 256).expect("dispatch");
    let queue = *context.queue.lock().expect("queue lock");
    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");

    let bytes = output
        .buffer()
        .read_mapped(0, 256 * std::mem::size_of::<f32>())
        .expect("read output");
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_ne_bytes(*chunk);
        assert_eq!(value, 7.25, "element {index}");
    }
}

#[test]
fn record_bind_dedup_and_descriptor_cache_stats() {
    let gpu_id = std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let context = VulkanContext::new(VulkanContextOptions {
        gpu_id,
        validation: std::env::var("CANDLE_VULKAN_VALIDATION").is_ok(),
    })
    .expect("vulkan context");
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptor_pool =
        Arc::new(DescriptorPoolRing::new(&context.device, 2, 64, 256).expect("descriptor pool"));
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptor_pool.clone())
            .expect("kernels"),
    );
    let command_pool =
        CommandPoolRing::new(&context.device, context.queue_family_index, 2).expect("command pool");
    let fences = FenceRing::new(&context.device, 2).expect("fences");
    let queue = *context.queue.lock().expect("queue lock");

    let output0 = BufferView::<f32>::new(
        Arc::new(
            GpuBuffer::new(
                allocator.clone(),
                256 * std::mem::size_of::<f32>() as u64,
                buffer_usage(),
                MemoryLocation::CpuToGpu,
                "dedup-out-0",
            )
            .expect("output 0"),
        ),
        0,
        256,
    );
    let output1 = BufferView::<f32>::new(
        Arc::new(
            GpuBuffer::new(
                allocator,
                256 * std::mem::size_of::<f32>() as u64,
                buffer_usage(),
                MemoryLocation::CpuToGpu,
                "dedup-out-1",
            )
            .expect("output 1"),
        ),
        0,
        256,
    );
    let params0 = ConstSetParams {
        count: 256,
        value: 1.5,
    };
    let params1 = ConstSetParams {
        count: 256,
        value: 2.5,
    };

    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    call_const_set_f32(&mut recorder, &kernels, &output0, &params0, 256).expect("dispatch 1");
    let first = recorder.stats();
    assert_eq!(first.dispatches, 1);
    assert_eq!(first.pipeline_binds, 1);
    assert_eq!(first.pipeline_bind_skips, 0);
    assert_eq!(first.descriptor_binds, 1);
    assert_eq!(first.descriptor_bind_skips, 0);
    assert_eq!(first.push_constants, 1);
    assert_eq!(first.push_constant_skips, 0);
    assert_eq!(first.barriers, 0);
    assert_eq!(first.retained_buffers, 1);
    let cache1 = descriptor_pool.slot_stats(0).expect("slot stats");
    assert_eq!(cache1.hits, 0);
    assert_eq!(cache1.misses, 1);
    assert_eq!(cache1.sets_allocated, 1);

    // Identical dispatch: binds and push constants are skipped; the WAW
    // hazard still records a barrier, which must not invalidate bind state.
    call_const_set_f32(&mut recorder, &kernels, &output0, &params0, 256).expect("dispatch 2");
    let second = recorder.stats();
    assert_eq!(second.dispatches, 2);
    assert_eq!(second.pipeline_binds, 1);
    assert_eq!(second.pipeline_bind_skips, 1);
    assert_eq!(second.descriptor_binds, 1);
    assert_eq!(second.descriptor_bind_skips, 1);
    assert_eq!(second.push_constants, 1);
    assert_eq!(second.push_constant_skips, 1);
    assert_eq!(second.barriers, 1);
    assert_eq!(second.retained_buffers, 2);
    let cache2 = descriptor_pool.slot_stats(0).expect("slot stats");
    assert_eq!(cache2.hits, 1);
    assert_eq!(cache2.misses, 1);
    assert_eq!(cache2.sets_allocated, 1);

    // Changed push constants on the same buffer: only push constants and
    // the write-after-write barrier are recorded.
    call_const_set_f32(&mut recorder, &kernels, &output0, &params1, 256).expect("dispatch 3");
    let third = recorder.stats();
    assert_eq!(third.dispatches, 3);
    assert_eq!(third.pipeline_binds, 1);
    assert_eq!(third.pipeline_bind_skips, 2);
    assert_eq!(third.descriptor_binds, 1);
    assert_eq!(third.descriptor_bind_skips, 2);
    assert_eq!(third.push_constants, 2);
    assert_eq!(third.push_constant_skips, 1);
    assert_eq!(third.barriers, 2);
    let cache3 = descriptor_pool.slot_stats(0).expect("slot stats");
    assert_eq!(cache3.hits, 2);
    assert_eq!(cache3.misses, 1);

    // Changed output buffer: descriptor cache miss and descriptor bind;
    // pipeline and push constant state stay cached.
    call_const_set_f32(&mut recorder, &kernels, &output1, &params1, 256).expect("dispatch 4");
    let fourth = recorder.stats();
    assert_eq!(fourth.dispatches, 4);
    assert_eq!(fourth.pipeline_binds, 1);
    assert_eq!(fourth.pipeline_bind_skips, 3);
    assert_eq!(fourth.descriptor_binds, 2);
    assert_eq!(fourth.descriptor_bind_skips, 2);
    assert_eq!(fourth.push_constants, 2);
    assert_eq!(fourth.push_constant_skips, 2);
    assert_eq!(fourth.barriers, 2);
    assert_eq!(fourth.retained_buffers, 4);
    let cache4 = descriptor_pool.slot_stats(0).expect("slot stats");
    assert_eq!(cache4.hits, 2);
    assert_eq!(cache4.misses, 2);
    assert_eq!(cache4.sets_allocated, 2);

    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");
    for output in [&output0, &output1] {
        let bytes = output
            .buffer()
            .read_mapped(0, 256 * std::mem::size_of::<f32>())
            .expect("read output");
        for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(f32::from_ne_bytes(*chunk), 2.5, "element {index}");
        }
    }

    // A new command buffer starts with fresh bind state, even when reusing
    // the same kernel and parameters.
    let mut recorder1 = command_pool.begin(1).expect("begin command buffer 1");
    call_const_set_f32(&mut recorder1, &kernels, &output1, &params1, 256).expect("dispatch slot 1");
    let fresh = recorder1.stats();
    assert_eq!(fresh.dispatches, 1);
    assert_eq!(fresh.pipeline_binds, 1);
    assert_eq!(fresh.pipeline_bind_skips, 0);
    assert_eq!(fresh.descriptor_binds, 1);
    assert_eq!(fresh.descriptor_bind_skips, 0);
    assert_eq!(fresh.push_constants, 1);
    assert_eq!(fresh.push_constant_skips, 0);
    let fresh_cache = descriptor_pool.slot_stats(1).expect("slot 1 stats");
    assert_eq!(fresh_cache.hits, 0);
    assert_eq!(fresh_cache.misses, 1);
    recorder1
        .submit(queue, fences.fence(1).expect("fence"))
        .expect("submit command buffer 1");
    assert!(fences.wait(1, 10_000_000_000).expect("fence wait 1"));
    fences.reset(1).expect("fence reset 1");
}
