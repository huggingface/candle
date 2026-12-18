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
        validation: false,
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
