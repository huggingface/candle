//! DP4A (integer dot product) Q8_0 GEMM dispatch + activation quantization.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::{FusedQuantGemmParams, UnaryParams};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Quantizes a single-row (k,) f32 activation to i8 (see `quantize_lhs_i8`),
/// writing the i8 bytes to `lhsq` and the per-row dequant scale to `scale`.
pub fn call_quantize_lhs_i8(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    lhs: &BufferView<f32>,
    lhsq: &BufferView<u8>,
    scale: &BufferView<f32>,
    params: &UnaryParams,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::QuantizeLhsI8, KernelName::QuantizeLhsI8F32)?;
    let i0 = buf_info(lhs);
    let i1 = buf_info(lhsq);
    let i2 = buf_info(scale);
    let writes = [(0, i0), (1, i1), (2, i2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, 1, 1]);
    Ok(())
}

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
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, n.div_ceil(32) as u32, 1]);
    Ok(())
}
