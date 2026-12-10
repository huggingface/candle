//! fills an f64 storage buffer with 256 distinct values not exactly representable in f32. Used to validate f64 VRAM round-trips.
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::dispatch_single_buffer;
use crate::source::Source;
/// Threads per workgroup in `fill_f64.slang` (its `numthreads` is 256).
const WORKGROUP_SIZE: usize = 256;
/// Fills the first `total` elements of `out` with distinct f64 values. `out` must be a f64 storage buffer.
pub fn call_test_fill_f64<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    dispatch_single_buffer(
        cbb,
        kernels,
        Source::TestFillF64,
        KernelName::TestFillF64,
        WORKGROUP_SIZE,
        out,
        total,
    )
}
