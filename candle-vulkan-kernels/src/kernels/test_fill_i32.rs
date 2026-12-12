//! fills an i32 storage buffer with 256 distinct signed values straddling the 16-bit range. Used to validate i32 VRAM round-trips.
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::dispatch_single_buffer;
use crate::source::Source;
/// Threads per workgroup in `fill_i32.slang` (its `numthreads` is 256).
const WORKGROUP_SIZE: usize = 256;
/// Fills the first `total` elements of `out` with distinct i32 values. `out` must be a i32 storage buffer.
pub fn call_test_fill_i32<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    dispatch_single_buffer(
        cbb,
        kernels,
        Source::TestFillI32,
        KernelName::TestFillI32,
        WORKGROUP_SIZE,
        out,
        total,
    )
}
