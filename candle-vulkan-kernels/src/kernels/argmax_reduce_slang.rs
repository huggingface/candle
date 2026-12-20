//! Slang argmax-pair reduction dispatch (final stage of the fused
//! quantized lm_head + greedy argmax path).
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ArgmaxReduceParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records the one-workgroup reduction of per-workgroup `(value, index)`
/// partials into the winning index (`out_idx`, one u32).
pub fn call_argmax_reduce_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    partial_val: &BufferView<f32>,
    partial_idx: &BufferView<u32>,
    out_idx: &BufferView<u32>,
    params: &ArgmaxReduceParams,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ArgmaxReduce, KernelName::ArgmaxReducePairs)?;
    let writes = [
        (0, buf_info(partial_val)),
        (1, buf_info(partial_idx)),
        (2, buf_info(out_idx)),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, 1, 1]);
    Ok(())
}
