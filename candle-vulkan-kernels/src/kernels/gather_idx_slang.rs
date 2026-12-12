//! Slang indexed-copy dispatch (u32 index buffer).
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::GatherIdxParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Records an indexed copy onto `cbb`:
/// `out[i] = src[idx[i / blen] + (i % blen)]`.
/// `params` is pushed through the pipeline's push constant block.
pub fn call_gather_idx_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<T>,
    dst: &BufferView<T>,
    idx: &BufferView<u32>,
    params: &GatherIdxParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let dst_info = buf_info(dst);
    let idx_info = buf_info(idx);

    let writes = [(0, src_info), (1, dst_info), (2, idx_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
