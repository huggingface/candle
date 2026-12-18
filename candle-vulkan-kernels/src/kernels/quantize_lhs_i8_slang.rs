//! Slang `quantize_lhs_i8` dispatch: single-row f32 activation to i8 with a
//! per-row dequant scale.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::UnaryParams;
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
