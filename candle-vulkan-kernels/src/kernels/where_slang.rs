//! Slang where_cond dispatch (u8 pred, dtype values -> dtype output).
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::WhereParams;
use crate::source::Source;

/// Records a where_cond dispatch onto `cbb`:
/// `output[i] = pred[i] != 0 ? true[t_off(i)] : false[f_off(i)]`. `pred` is
/// `u8`; `on_true`, `on_false` and `output` share the element type `T`.
/// `params` is pushed through the pipeline's push constant block.
pub fn call_where_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    pred: &BufferView<u8>,
    on_true: &BufferView<T>,
    on_false: &BufferView<T>,
    output: &BufferView<T>,
    params: &WhereParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let pred_info = buf_info(pred);
    let true_info = buf_info(on_true);
    let false_info = buf_info(on_false);
    let output_info = buf_info(output);
    let writes = [
        (0, pred_info),
        (1, true_info),
        (2, false_info),
        (3, output_info),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
