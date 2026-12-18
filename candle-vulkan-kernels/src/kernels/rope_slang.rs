//! Slang rotary-embedding dispatch: one thread per (bh_i, i_t, i_d) pair.
//! `params` is pushed through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::RopeParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Records a rotary-embedding dispatch: `src` is `(b, h, t, d)` f32,
/// `cos`/`sin` are `(t, d/2)` f32, `dst` is `(b, h, t, d)` f32. `params`
/// is pushed through the pipeline's push constant block.
pub fn call_rope_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<f32>,
    cos: &BufferView<f32>,
    sin: &BufferView<f32>,
    dst: &BufferView<f32>,
    params: &RopeParams,
    n_threads: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let cos_info = buf_info(cos);
    let sin_info = buf_info(sin);
    let dst_info = buf_info(dst);

    let writes = [(0, src_info), (1, cos_info), (2, sin_info), (3, dst_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([n_threads as u32, 1, 1]);
    Ok(())
}
