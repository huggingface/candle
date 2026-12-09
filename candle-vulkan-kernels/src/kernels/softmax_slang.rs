//! Slang last-dim softmax dispatch: one 256-thread workgroup per row.
//! `params` is pushed through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::SoftmaxParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Records a softmax dispatch: `src`/`dst` are `(n_rows, n)` f32. `params`
/// is pushed through the pipeline's push constant block.
pub fn call_softmax_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<f32>,
    dst: &BufferView<f32>,
    params: &SoftmaxParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let dst_info = buf_info(dst);

    let writes = [(0, src_info), (1, dst_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([n_rows as u32, 1, 1]);
    Ok(())
}
