//! Shared descriptor helpers and single-output-buffer dispatch.

use std::sync::Arc;

use ash::vk;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::runtime::{BufferView, CommandRecorder, DescriptorSetLayout, GpuBuffer};
use crate::source::Source;

#[derive(Clone)]
pub struct BufferInfo {
    pub buffer: Arc<GpuBuffer>,
    pub offset: u64,
    pub range: u64,
}

pub fn buf_info<T>(buf: &BufferView<T>) -> BufferInfo {
    BufferInfo {
        buffer: buf.buffer().clone(),
        offset: buf.offset(),
        range: buf.size(),
    }
}

pub fn descriptor_set(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    layout: &DescriptorSetLayout,
    writes: &[(u32, BufferInfo)],
) -> Result<vk::DescriptorSet, VulkanKernelError> {
    for (_, info) in writes {
        cbb.retain_buffer(info.buffer.clone());
    }
    let buffers: Vec<(u32, Arc<GpuBuffer>, u64, u64)> = writes
        .iter()
        .map(|(binding, info)| (*binding, info.buffer.clone(), info.offset, info.range))
        .collect();
    cbb.set_descriptor_buffers(&buffers);
    kernels.descriptor_set(cbb.descriptor_slot(), layout, &buffers)
}

/// Loads `source`/`name`, binds `out` at descriptor set binding 0, and
/// dispatches a single-output-buffer kernel using the given workgroup size.
pub fn dispatch_single_buffer<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    workgroup_size: usize,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let out_info = buf_info(out);
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &[(0, out_info)])?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    let workgroups = (total as u64).div_ceil(workgroup_size as u64) as u32;
    cbb.dispatch([workgroups, 1, 1]);
    Ok(())
}
