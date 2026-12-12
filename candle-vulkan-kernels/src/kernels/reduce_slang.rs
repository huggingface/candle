//! Slang last-axis min/argmin/argmax dispatch (float input; float or u32 out).
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ReduceParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Records a last-axis reduction onto `cbb` for element type `T`. Provide
/// exactly one of `out_f` (min/sum/max) or `out_i` (argmin/argmax). `params` is pushed
/// through the pipeline's push constant block.
pub fn call_reduce_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<T>,
    out_f: Option<&BufferView<T>>,
    out_i: Option<&BufferView<u32>>,
    params: &ReduceParams,
    rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let in_info = buf_info(input);

    let out_f_info = out_f.map(buf_info);
    let out_i_info = out_i.map(buf_info);
    // Always bind all three layout slots. The unused output path (min/sum/max
    // has no u32 output; argmin/argmax has no float output) is bound to the
    // input buffer so no descriptor is left null. The unused global is
    // eliminated by Slang DCE and never dereferenced.
    let mut writes = vec![(0, in_info.clone())];
    writes.push((1, out_f_info.as_ref().unwrap_or(&in_info).clone()));
    writes.push((2, out_i_info.as_ref().unwrap_or(&in_info).clone()));
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([rows as u32, 1, 1]);
    Ok(())
}
