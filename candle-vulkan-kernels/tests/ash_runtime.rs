//! End-to-end smoke test for the `ash`/`gpu-allocator` runtime.

use std::sync::Arc;

use candle_vulkan_kernels::kernel_ash::AshKernels;
use candle_vulkan_kernels::kernels::const_set::call_const_set_f32;
use candle_vulkan_kernels::push_constants::ConstSetParams;
use candle_vulkan_kernels::runtime::{
    buffer_usage, BufferView, CommandPoolRing, DescriptorResources, DescriptorSetRef, FenceRing,
    GpuAllocator, GpuBuffer, VulkanContext, VulkanContextOptions,
};
use candle_vulkan_kernels::{KernelName, Source};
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
        descriptor_buffer: None,
        timeline_semaphore: None,
    })
    .expect("vulkan context");
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptors = Arc::new(
        DescriptorResources::new(&context, allocator.clone(), 2, 64, 256)
            .expect("descriptor resources"),
    );
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptors).expect("kernels"),
    );
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        2,
        context.descriptor_buffer_device().cloned(),
    )
    .expect("command pool");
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
        descriptor_buffer: None,
        timeline_semaphore: None,
    })
    .expect("vulkan context");
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptors = Arc::new(
        DescriptorResources::new(&context, allocator.clone(), 2, 64, 256)
            .expect("descriptor resources"),
    );
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptors.clone()).expect("kernels"),
    );
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        2,
        context.descriptor_buffer_device().cloned(),
    )
    .expect("command pool");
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

    descriptors.prepare(0, 64, 256).expect("prepare slot 0");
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
    let cache1 = descriptors.slot_stats(0).expect("slot stats");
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
    let cache2 = descriptors.slot_stats(0).expect("slot stats");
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
    let cache3 = descriptors.slot_stats(0).expect("slot stats");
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
    let cache4 = descriptors.slot_stats(0).expect("slot stats");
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
    descriptors.prepare(1, 64, 256).expect("prepare slot 1");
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
    let fresh_cache = descriptors.slot_stats(1).expect("slot 1 stats");
    assert_eq!(fresh_cache.hits, 0);
    assert_eq!(fresh_cache.misses, 1);
    recorder1
        .submit(queue, fences.fence(1).expect("fence"))
        .expect("submit command buffer 1");
    assert!(fences.wait(1, 10_000_000_000).expect("fence wait 1"));
    fences.reset(1).expect("fence reset 1");
}

fn test_gpu_id() -> usize {
    std::env::var("CANDLE_VULKAN_TEST_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

fn test_context(descriptor_buffer: Option<bool>) -> Arc<VulkanContext> {
    VulkanContext::new(VulkanContextOptions {
        gpu_id: test_gpu_id(),
        validation: std::env::var("CANDLE_VULKAN_VALIDATION").is_ok(),
        descriptor_buffer,
        timeline_semaphore: None,
    })
    .expect("vulkan context")
}

fn mapped_f32_view(allocator: Arc<GpuAllocator>, len: usize) -> BufferView<f32> {
    let buffer = GpuBuffer::new(
        allocator,
        (len * std::mem::size_of::<f32>()) as u64,
        buffer_usage(),
        MemoryLocation::CpuToGpu,
        "runtime-test-output",
    )
    .expect("output buffer");
    BufferView::new(Arc::new(buffer), 0, len)
}

fn assert_output_value(output: &BufferView<f32>, expected: f32) {
    let bytes = output
        .buffer()
        .read_mapped(0, output.size() as usize)
        .expect("read output");
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(f32::from_ne_bytes(*chunk), expected, "element {index}");
    }
}

#[test]
fn descriptor_buffer_roundtrip() {
    let context = test_context(Some(true));
    if !context.capabilities.descriptor_buffer {
        eprintln!("skipping descriptor_buffer_roundtrip: device does not support VK_EXT_descriptor_buffer");
        return;
    }
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptors = Arc::new(
        DescriptorResources::new(&context, allocator.clone(), 2, 64, 256)
            .expect("descriptor resources"),
    );
    assert!(descriptors.is_descriptor_buffer());
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptors.clone()).expect("kernels"),
    );
    assert!(kernels.uses_descriptor_buffer());
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        2,
        context.descriptor_buffer_device().cloned(),
    )
    .expect("command pool");
    let fences = FenceRing::new(&context.device, 2).expect("fences");
    let queue = *context.queue.lock().expect("queue lock");

    let output0 = mapped_f32_view(allocator.clone(), 256);
    let output1 = mapped_f32_view(allocator, 256);
    let params0 = ConstSetParams {
        count: 256,
        value: 3.25,
    };
    let params1 = ConstSetParams {
        count: 256,
        value: 4.5,
    };

    descriptors.prepare(0, 64, 256).expect("prepare slot 0");
    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    call_const_set_f32(&mut recorder, &kernels, &output0, &params0, 256).expect("dispatch 1");
    let first = recorder.stats();
    assert_eq!(first.descriptor_binds, 1);
    assert_eq!(first.descriptor_bind_skips, 0);
    call_const_set_f32(&mut recorder, &kernels, &output0, &params0, 256).expect("dispatch 2");
    let second = recorder.stats();
    assert_eq!(second.descriptor_binds, 1);
    assert_eq!(second.descriptor_bind_skips, 1);
    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");
    assert_output_value(&output0, 3.25);

    descriptors
        .prepare(0, 64, 256)
        .expect("prepare slot 0 again");
    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    call_const_set_f32(&mut recorder, &kernels, &output1, &params1, 256).expect("dispatch 3");
    let third = recorder.stats();
    assert_eq!(third.dispatches, 1);
    assert_eq!(third.pipeline_binds, 1);
    assert_eq!(third.descriptor_binds, 1);
    assert_eq!(third.descriptor_bind_skips, 0);
    let cache = descriptors.slot_stats(0).expect("slot stats");
    assert_eq!(cache.pool_resets, 2);
    assert_eq!(cache.misses, 2);
    assert_eq!(cache.hits, 1);
    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");
    assert_output_value(&output1, 4.5);
}

#[test]
fn classic_descriptor_fallback_roundtrip() {
    let context = test_context(Some(false));
    assert!(!context.capabilities.descriptor_buffer);
    assert!(context.descriptor_buffer_device().is_none());
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptors = Arc::new(
        DescriptorResources::new(&context, allocator.clone(), 2, 64, 256)
            .expect("descriptor resources"),
    );
    assert!(!descriptors.is_descriptor_buffer());
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptors.clone()).expect("kernels"),
    );
    assert!(!kernels.uses_descriptor_buffer());
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        2,
        context.descriptor_buffer_device().cloned(),
    )
    .expect("command pool");
    let fences = FenceRing::new(&context.device, 2).expect("fences");
    let queue = *context.queue.lock().expect("queue lock");
    let output = mapped_f32_view(allocator, 256);
    let params = ConstSetParams {
        count: 256,
        value: 6.5,
    };

    descriptors.prepare(0, 64, 256).expect("prepare slot 0");
    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    call_const_set_f32(&mut recorder, &kernels, &output, &params, 256).expect("dispatch");
    assert_eq!(recorder.stats().descriptor_binds, 1);
    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");
    assert_output_value(&output, 6.5);
}

#[test]
fn descriptor_buffer_slab_chunk_growth_and_alignment() {
    let context = test_context(Some(true));
    if !context.capabilities.descriptor_buffer {
        eprintln!("skipping descriptor_buffer_slab_chunk_growth_and_alignment: device does not support VK_EXT_descriptor_buffer");
        return;
    }
    let allocator = Arc::new(GpuAllocator::new(&context).expect("gpu allocator"));
    let descriptors = Arc::new(
        DescriptorResources::new(&context, allocator.clone(), 2, 64, 256)
            .expect("descriptor resources"),
    );
    let kernels = Arc::new(
        AshKernels::new(context.clone(), allocator.clone(), descriptors.clone()).expect("kernels"),
    );
    let entry = kernels
        .load_entry(Source::ConstSet, KernelName::ConstSetF32)
        .expect("const_set entry");
    let buffer = Arc::new(
        GpuBuffer::new(
            allocator,
            400 * 1024,
            buffer_usage(),
            MemoryLocation::CpuToGpu,
            "descriptor-buffer-stress",
        )
        .expect("stress buffer"),
    );
    let alignment = context
        .capabilities
        .descriptor_buffer_offset_alignment
        .max(1);
    let count = 5000u64;
    let mut seen = std::collections::HashSet::with_capacity(count as usize);
    let mut first = None;
    let mut last = None;
    for index in 0..count {
        let view_offset = index * 64;
        let set = kernels
            .descriptor_set(0, &entry.set_layout, &[(0, &buffer, view_offset, 64)])
            .expect("descriptor set");
        match set {
            DescriptorSetRef::Buffer { address, offset } => {
                assert_ne!(address, 0);
                assert_eq!(offset % alignment, 0, "set offset must be aligned");
                assert!(seen.insert((address, offset)));
                if index == 0 {
                    first = Some((address, offset));
                }
                if index == count - 1 {
                    last = Some((address, offset, view_offset));
                }
            }
            DescriptorSetRef::Classic(_) => panic!("expected descriptor buffer set"),
        }
    }
    let first = first.expect("first descriptor");
    let (last_address, last_offset, last_view_offset) = last.expect("last descriptor");
    assert_ne!(
        first.0, last_address,
        "stress batch should span more than one descriptor chunk"
    );
    let stats = descriptors.slot_stats(0).expect("slot stats");
    assert_eq!(stats.misses, count);
    assert_eq!(stats.sets_allocated, count);

    // Dispatches using descriptor sets from different chunks in the same
    // command buffer: rebinding buffer index 0 must not disturb the earlier
    // dispatch at execution time.
    let command_pool = CommandPoolRing::new(
        &context.device,
        context.queue_family_index,
        2,
        context.descriptor_buffer_device().cloned(),
    )
    .expect("command pool");
    let fences = FenceRing::new(&context.device, 2).expect("fences");
    let queue = *context.queue.lock().expect("queue lock");
    let params = ConstSetParams {
        count: 4,
        value: 7.25,
    };
    let mut recorder = command_pool.begin(0).expect("begin command buffer");
    recorder.bind_pipeline_compute(&entry);
    recorder.push_constants(entry.layout, &params);
    recorder.set_descriptor_buffers(&[(0, &buffer, 0, 64)]);
    recorder.bind_descriptor_sets(
        entry.layout,
        DescriptorSetRef::Buffer {
            address: first.0,
            offset: first.1,
        },
    );
    recorder.dispatch([1, 1, 1]);
    recorder.set_descriptor_buffers(&[(0, &buffer, last_view_offset, 64)]);
    recorder.bind_descriptor_sets(
        entry.layout,
        DescriptorSetRef::Buffer {
            address: last_address,
            offset: last_offset,
        },
    );
    recorder.dispatch([1, 1, 1]);
    let stats = recorder.stats();
    assert_eq!(stats.dispatches, 2);
    assert_eq!(stats.descriptor_binds, 2);
    assert_eq!(stats.descriptor_bind_skips, 0);
    recorder
        .submit(queue, fences.fence(0).expect("fence"))
        .expect("submit command buffer");
    assert!(fences.wait(0, 10_000_000_000).expect("fence wait"));
    fences.reset(0).expect("fence reset");
    for offset in [0u64, last_view_offset] {
        let bytes = buffer.read_mapped(offset, 16).expect("read output");
        for chunk in bytes.as_chunks::<4>().0 {
            assert_eq!(f32::from_ne_bytes(*chunk), 7.25);
        }
    }

    let cache_hit = kernels
        .descriptor_set(0, &entry.set_layout, &[(0, &buffer, 0, 64)])
        .expect("cached descriptor set");
    match cache_hit {
        DescriptorSetRef::Buffer { address, offset } => {
            assert_eq!((address, offset), first);
        }
        DescriptorSetRef::Classic(_) => panic!("expected descriptor buffer set"),
    }
    let stats = descriptors.slot_stats(0).expect("slot stats");
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, count);

    descriptors.prepare(0, 64, 256).expect("reset slab");
    let stats = descriptors.slot_stats(0).expect("slot stats");
    assert_eq!(stats.pool_resets, 1);
    let after_reset = kernels
        .descriptor_set(0, &entry.set_layout, &[(0, &buffer, 0, 64)])
        .expect("descriptor set after reset");
    match after_reset {
        DescriptorSetRef::Buffer { offset, .. } => {
            assert_eq!(offset % alignment, 0);
        }
        DescriptorSetRef::Classic(_) => panic!("expected descriptor buffer set"),
    }
    let stats = descriptors.slot_stats(0).expect("slot stats");
    assert_eq!(stats.misses, count + 1);
}
