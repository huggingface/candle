//! Minimal `ash` + `gpu-allocator` runtime for the Vulkan backend.
//!
//! This module owns the Vulkan instance/device, memory allocator, command
//! buffers, descriptor pools, and compute pipelines. It replaces the old
//! `vulkano` runtime while keeping the backend's batching and pooling
//! behavior.

pub mod allocator;
pub mod buffer;
pub mod command;
pub mod context;
pub mod descriptor;
pub mod descriptor_buffer;
#[doc(hidden)]
pub mod fx;
pub mod graph;
pub mod pipeline;

pub use allocator::GpuAllocator;
pub use buffer::{buffer_usage, BufferView, GpuBuffer};
pub use command::{CommandPoolRing, CommandRecorder, FenceRing, RecordStats};
pub use context::{VulkanContext, VulkanContextOptions};
pub use descriptor::{
    write_buffer_descriptors, DescriptorBinding, DescriptorCacheStats, DescriptorPoolRing,
    DescriptorResources, DescriptorSetLayout, DescriptorSetRef,
};
pub use descriptor_buffer::{DescriptorBufferDevice, DescriptorBufferRing};
pub use graph::{
    Graph, GraphArena, GraphArenaLocation, GraphArenaRegion, GraphBuffer, GraphCaptureContext,
    GraphConfig, GraphDescriptorStats, GraphParams, GraphReplay, GraphSyncMode,
    GRAPH_PARAM_BLOCK_BYTES,
};
pub use pipeline::{create_compute_pipeline, ComputePipeline, PipelineCache};

use ash::vk;

use crate::err::VulkanKernelError;

pub(crate) fn vk_ok<T>(result: Result<T, vk::Result>) -> Result<T, VulkanKernelError> {
    result.map_err(|e| VulkanKernelError::Runtime(format!("{e:?}")))
}
