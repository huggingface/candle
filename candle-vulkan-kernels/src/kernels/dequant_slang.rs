//! Slang dequantize dispatch: one work item per quantized block, reads the raw
//! quantized bytes from `g_Src` and writes the f32 values to `g_Dst`.
//! `params` is pushed through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::DequantParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a Slang dequantize dispatch onto `cbb`: dequantizes `elem_count`
/// f32 elements from `src` (raw bytes) into `dst` (f32). The shader is
/// selected by `source`/`name` (one per `GgmlDType`); each thread writes one
/// output element (coalesced). `params` holds `[num_blocks]`.
pub fn call_dequantize_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<u8>,
    dst: &BufferView<f32>,
    params: &DequantParams,
    elem_count: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let dst_info = buf_info(dst);

    let writes = [(0, src_info), (1, dst_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (elem_count as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
