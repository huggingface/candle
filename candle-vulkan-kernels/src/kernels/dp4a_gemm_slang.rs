//! DP4A (integer dot product) Q8_0 GEMM dispatch.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::FusedQuantGemmParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records the DP4A Q8_0 decode GEMM `out[n] = lhsq[k] . W[n, k]` for a
/// single-row (m == 1) quantized activation. `w` holds raw Q8_0 bytes,
/// `scale` the activation's dequant scale, `out` the f32 result. Dispatch is
/// (1, ceil(n/32), 1) workgroups of 32 threads.
pub fn call_fused_q8_0_gemm_dp4a(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    lhsq: &BufferView<u8>,
    w: &BufferView<u8>,
    scale: &BufferView<f32>,
    out: &BufferView<f32>,
    params: &FusedQuantGemmParams,
    n: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::FusedQ80GemmDp4a, KernelName::FusedQ80GemmDp4aF32)?;
    let i0 = buf_info(lhsq);
    let i1 = buf_info(w);
    let i2 = buf_info(scale);
    let i3 = buf_info(out);
    let writes = [(0, i0), (1, i1), (2, i2), (3, i3)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, n.div_ceil(32) as u32, 1]);
    Ok(())
}

/// Records the DP4A Q8_0 decode GEMM + greedy-argmax partial dispatch for a
/// single-row quantized activation: the same integer dot products as
/// [`call_fused_q8_0_gemm_dp4a`], reduced per 32-column workgroup into
/// `partial_val`/`partial_idx` (`n.div_ceil(32)` elements each).
#[allow(clippy::too_many_arguments)]
pub fn call_fused_q8_0_gemm_dp4a_argmax(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    lhsq: &BufferView<u8>,
    w: &BufferView<u8>,
    scale: &BufferView<f32>,
    partial_val: &BufferView<f32>,
    partial_idx: &BufferView<u32>,
    params: &FusedQuantGemmParams,
    n: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(
        Source::FusedQ80GemmDp4aArgmax,
        KernelName::FusedQ80GemmDp4aArgmaxF32,
    )?;
    let i0 = buf_info(lhsq);
    let i1 = buf_info(w);
    let i2 = buf_info(scale);
    let i4 = buf_info(partial_val);
    let i5 = buf_info(partial_idx);
    // Bindings 0..5: lhsq, weight, scale, unused g_Out placeholder (weight),
    // partial values, partial indices.
    let writes = [(0, i0), (1, i1), (2, i2), (3, i1), (4, i4), (5, i5)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, n.div_ceil(32) as u32, 1]);
    Ok(())
}
