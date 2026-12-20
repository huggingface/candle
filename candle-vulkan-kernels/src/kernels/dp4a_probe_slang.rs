//! Slang DP4A probe dispatch: verifies the hardware integer-dot-product
//! instruction (`dot4add_u8packed` -> `OpUDot ... PackedVectorFormat4x8Bit`)
//! is reachable, by computing `out[i] = dot4add_u8packed(a[i], b[i], 0)` for
//! a single 256-thread workgroup.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records the DP4A probe dispatch onto `cbb`. `a` and `b` hold 256 packed
/// u32 (4 u8 each); `out` receives the 256 unsigned u32 dot products.
pub fn call_dp4a_probe_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    a: &BufferView<u32>,
    b: &BufferView<u32>,
    out: &BufferView<u32>,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::Dp4aProbe, KernelName::Dp4aProbe)?;
    let a_info = buf_info(a);
    let b_info = buf_info(b);
    let out_info = buf_info(out);
    let writes = [(0, a_info), (1, b_info), (2, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    // No push constants; the shader hardcodes one 256-thread workgroup.
    cbb.dispatch([1, 1, 1]);
    Ok(())
}
