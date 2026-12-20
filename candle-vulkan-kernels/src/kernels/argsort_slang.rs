//! Slang last-axis argsort (float input; u32 index output).
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ArgsortParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a last-axis argsort onto `cbb`: `out[row * cols + j]` is the
/// index of the j-th element of `input[row]` in ascending (asc) or
/// descending order. `params` is pushed through the pipeline's push
/// constant block.
pub fn call_argsort_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<f32>,
    out: &BufferView<u32>,
    params: &ArgsortParams,
    rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let in_info = buf_info(input);
    let out_info = buf_info(out);
    let writes = [(0, in_info), (1, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([rows as u32, 1, 1]);
    Ok(())
}
