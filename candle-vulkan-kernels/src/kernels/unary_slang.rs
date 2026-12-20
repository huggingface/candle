//! Slang unary-op dispatch (ops not covered by the elementwise WGSL).
//! Parameters (`count`, `extra`) travel through the pipeline's push
//! constant block.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::source::Source;

/// Records a Slang unary-op dispatch onto `cbb`: `output[i] = f(input[i])`
/// for `i < total`. `input` and `output` share the element type `T` (the
/// dtype's GPU storage type). `params` (`count`, `extra`) is pushed
/// through the pipeline's push constant block (`UnaryParams` for non-f64
/// kernels, `UnaryParamsF64` for `unary_f64`).
pub fn call_unary_slang<T, P: Copy>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<T>,
    output: &BufferView<T>,
    params: &P,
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
