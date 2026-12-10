//! Test kernel: fills an f16 storage buffer with all 65,536 possible
//! 16-bit bit patterns. Thread `i` writes `bit_cast<half>(i as u16)` to
//! element `i`. Used to validate f16 VRAM round-trips end to end.

use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::source::Source;

/// Threads per workgroup in `test_fill_f16.slang` (its `numthreads` is 64).
const WORKGROUP_SIZE: usize = 64;

/// Fills the first `min(total, 65536)` elements of `out` with their index
/// reinterpreted as an f16 bit pattern. `out` must be an f16 storage buffer.
pub fn call_test_fill_f16<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::TestFillF16, KernelName::TestFillF16)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;

    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    let workgroups = (total as u64).div_ceil(WORKGROUP_SIZE as u64) as u32;
    cbb.dispatch([workgroups, 1, 1]);
    Ok(())
}
