//! Slang fused add + RMSNorm dispatch: one thread per row (last-dim
//! reduction). Parameters (`n_rows`, `n`, `eps`) travel through the
//! pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::NormParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a fused add + RMSNorm dispatch: `x` and `h` are `(n_rows, n)` f32
/// (the residual and the add operand), `alpha` is `(n,)` f32, and the
/// outputs are `residual` (`x + h`) and `norm` (RMSNorm of `x + h` times
/// `alpha`), both `(n_rows, n)` f32. `params` (`n_rows`, `n`, `eps`) is
/// pushed through the pipeline's push constant block.
pub fn call_add_rms_norm_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    x: &BufferView<f32>,
    h: &BufferView<f32>,
    alpha: &BufferView<f32>,
    residual: &BufferView<f32>,
    norm: &BufferView<f32>,
    params: &NormParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let x_info = buf_info(x);
    let h_info = buf_info(h);
    let alpha_info = buf_info(alpha);
    let residual_info = buf_info(residual);
    let norm_info = buf_info(norm);
    let writes = [
        (0, x_info),
        (1, h_info),
        (2, alpha_info),
        (3, residual_info),
        (4, norm_info),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([n_rows as u32, 1, 1]);
    Ok(())
}
