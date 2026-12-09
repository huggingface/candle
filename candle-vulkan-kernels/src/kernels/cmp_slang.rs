//! Slang comparison-op dispatch (Eq/Ne/Lt/Le/Gt/Ge -> u8 output).
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::CmpParams;
use crate::source::Source;

/// Records a Slang comparison dispatch onto `cbb`:
/// `output[i] = (pred(input[i], rhs[rhs_offset(i)])) ? 1 : 0`. `input` and
/// `rhs` share the element type `T` (the dtype's GPU storage type); `output`
/// is always `u8`. `params` is pushed through the pipeline's push constant block.
pub fn call_cmp_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<T>,
    rhs: &BufferView<T>,
    output: &BufferView<u8>,
    params: &CmpParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let input_info = buf_info(input);
    let rhs_info = buf_info(rhs);
    let output_info = buf_info(output);
    let writes = [(0, input_info), (1, rhs_info), (2, output_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
