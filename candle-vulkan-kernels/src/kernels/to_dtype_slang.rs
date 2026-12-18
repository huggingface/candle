//! Slang `to_dtype` dispatch: `g_Out[i] = convert(g_In[i])` for `i < g_Count`.
//! `input` and `output` may have different element types (the source and
//! destination dtype GPU storage types). The count travels through the
//! pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ToDtypeParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a Slang `to_dtype` dispatch onto `cbb`: `output[i] = convert(input[i])`
/// for `i < total`. `input` has element type `S` and `output` has element type `D`
/// (the source and destination dtype GPU storage types).
pub fn call_to_dtype_slang<S, D>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<S>,
    output: &BufferView<D>,
    params: &ToDtypeParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let input_info = buf_info(input);
    let output_info = buf_info(output);
    let writes = [(0, input_info), (1, output_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
