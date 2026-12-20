//! Shared descriptor helpers and single-output-buffer dispatch.

use std::sync::Arc;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::runtime::descriptor::MAX_DESCRIPTOR_BUFFERS;
use crate::runtime::{
    BufferView, CommandRecorder, DescriptorBinding, DescriptorSetLayout, DescriptorSetRef,
    GpuBuffer,
};
use crate::source::Source;

#[derive(Clone, Copy)]
pub struct BufferInfo<'a> {
    pub buffer: &'a Arc<GpuBuffer>,
    pub offset: u64,
    pub range: u64,
}

pub fn buf_info<T>(buf: &BufferView<T>) -> BufferInfo<'_> {
    BufferInfo {
        buffer: buf.buffer(),
        offset: buf.offset(),
        range: buf.size(),
    }
}

fn allocate_descriptor_set(
    cbb: &CommandRecorder<'_>,
    kernels: &AshKernels,
    layout: &DescriptorSetLayout,
    buffers: &[DescriptorBinding<'_>],
) -> Result<DescriptorSetRef, VulkanKernelError> {
    match cbb.capture_descriptor_region() {
        Some(region) => region.allocate(layout, buffers),
        None => kernels.descriptor_set(cbb.descriptor_slot(), layout, buffers),
    }
}

pub fn descriptor_set(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    layout: &DescriptorSetLayout,
    writes: &[(u32, BufferInfo<'_>)],
) -> Result<DescriptorSetRef, VulkanKernelError> {
    if writes.is_empty() {
        cbb.set_descriptor_buffers(&[]);
        return allocate_descriptor_set(cbb, kernels, layout, &[]);
    }
    for (_, info) in writes {
        cbb.retain_buffer(info.buffer.clone());
    }
    let len = writes.len();
    if len <= MAX_DESCRIPTOR_BUFFERS {
        let fallback = writes[0].1.buffer;
        let mut buffers = [(0u32, fallback, 0u64, 0u64); MAX_DESCRIPTOR_BUFFERS];
        for (slot, (binding, info)) in writes.iter().enumerate() {
            buffers[slot] = (*binding, info.buffer, info.offset, info.range);
        }
        let buffers = &buffers[..len];
        cbb.set_descriptor_buffers(buffers);
        return allocate_descriptor_set(cbb, kernels, layout, buffers);
    }
    // Rare >12-binding fallback keeps the allocation-based path.
    let buffers: Vec<DescriptorBinding<'_>> = writes
        .iter()
        .map(|(binding, info)| (*binding, info.buffer, info.offset, info.range))
        .collect();
    cbb.set_descriptor_buffers(&buffers);
    allocate_descriptor_set(cbb, kernels, layout, &buffers)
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
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    let workgroups = (total as u64).div_ceil(workgroup_size as u64) as u32;
    cbb.dispatch([workgroups, 1, 1]);
    Ok(())
}
