//! Slang broadcast binary-op dispatch.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::BinaryParams;
use crate::source::Source;

/// Records a Slang broadcast binary-op dispatch onto `cbb`:
/// `output[i] = f(input[i], rhs[rhs_offset(i)])`. `input`, `rhs` and `output`
/// all share the element type `T` (the dtype's GPU storage type). `params` must
/// hold `[total, lhs_ndim, rhs_ndim, l0..l3, r0..r3]`.
pub fn call_binary_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<T>,
    rhs: &BufferView<T>,
    output: &BufferView<T>,
    params: &BinaryParams,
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
