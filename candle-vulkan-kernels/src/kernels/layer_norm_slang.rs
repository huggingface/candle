//! Slang LayerNorm dispatch: one thread per row (last-dim reduction).
//! Parameters (`n_rows`, `n`, `eps`) travel through the pipeline's push
//! constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::NormParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a LayerNorm dispatch: `src` is `(n_rows, n)` f32, `alpha` is `(n,)`
/// f32, `beta` is `(n,)` f32, `dst` is `(n_rows, n)` f32. `params`
/// (`n_rows`, `n`, `eps`) is pushed through the pipeline's push constant
/// block.
pub fn call_layer_norm_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src: &BufferView<f32>,
    alpha: &BufferView<f32>,
    beta: &BufferView<f32>,
    dst: &BufferView<f32>,
    params: &NormParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_info = buf_info(src);
    let alpha_info = buf_info(alpha);
    let beta_info = buf_info(beta);
    let dst_info = buf_info(dst);
    let writes = [
        (0, src_info),
        (1, alpha_info),
        (2, beta_info),
        (3, dst_info),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([n_rows as u32, 1, 1]);
    Ok(())
}
