//! Slang rotary embedding (interleaved) dispatch.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::RotaryEmbIntParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a `rotary_emb_int` dispatch onto `cbb`.
/// `params` is pushed through the pipeline's push constant block.
pub fn call_rotary_emb_int_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<T>,
    dst: &BufferView<T>,
    cos: &BufferView<T>,
    sin: &BufferView<T>,
    params: &RotaryEmbIntParams,
    el_count: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let dst_info = buf_info(dst);
    let cos_info = buf_info(cos);
    let sin_info = buf_info(sin);

    let writes = [(0, src_info), (1, dst_info), (2, cos_info), (3, sin_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (el_count as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
