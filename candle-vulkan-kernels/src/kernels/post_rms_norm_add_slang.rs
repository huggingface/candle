//! Slang fused RMSNorm + residual-add dispatch: one thread per row
//! (last-dim reduction). Parameters (`n_rows`, `n`, `eps`) travel
//! through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::NormParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a fused RMSNorm + residual-add dispatch: `x` (the residual) and
/// `h` (the sublayer output) are `(n_rows, n)` f32, `alpha` is `(n,)` f32,
/// and `out` is `(n_rows, n)` f32 with
/// `out[i][j] = x[i][j] + h[i][j] / m[i] * alpha[j]`,
/// `m[i] = sqrt(sum_j(h[i][j]^2) / n + eps)`. `params` (`n_rows`, `n`,
/// `eps`) is pushed through the pipeline's push constant block.
pub fn call_post_rms_norm_add_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    x: &BufferView<f32>,
    h: &BufferView<f32>,
    alpha: &BufferView<f32>,
    out: &BufferView<f32>,
    params: &NormParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let x_info = buf_info(x);
    let h_info = buf_info(h);
    let alpha_info = buf_info(alpha);
    let out_info = buf_info(out);
    let writes = [(0, x_info), (1, h_info), (2, alpha_info), (3, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([n_rows as u32, 1, 1]);
    Ok(())
}
