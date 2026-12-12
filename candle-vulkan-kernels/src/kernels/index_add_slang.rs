//! Slang atomic `index_add` dispatch:
//! `g_Dst[(pre_i * max_idx + ids[src_idx]) * post + r] += g_Src[i]` where
//! `i = (pre_i * nsrc + src_idx) * post + r`, executed with the
//! `SPV_EXT_shader_atomic_float_add` capability (duplicate index positions
//! are safe). `params` is pushed through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::IndexAddParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a Slang atomic `index_add` dispatch onto `cbb`:
/// `dst[(pre_i * max_idx + ids[src_idx]) * post + r] += src[i]`.
/// `dst`/`src` have element type `D` (a float), `ids` has element type `I`
/// (u32/i64/u8). `params` is pushed through the pipeline's push constant block.
pub fn call_index_add_slang<D, I>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    dst: &BufferView<D>,
    src: &BufferView<D>,
    ids: &BufferView<I>,
    params: &IndexAddParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let dst_info = buf_info(dst);
    let src_info = buf_info(src);
    let ids_info = buf_info(ids);

    let writes = [(0, dst_info), (1, src_info), (2, ids_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
