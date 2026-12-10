//! Fills a 6-bit E2M3 storage buffer with all 64 possible values. Thread
//! `i` writes byte `i` (for `i` in 0..64). Used to validate F6E2M3
//! VRAM round-trips end to end.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::dispatch_single_buffer;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Threads per workgroup in `fill_f6e2m3.slang` (its `numthreads` is 256).
const WORKGROUP_SIZE: usize = 256;
/// Fills the first `total` elements of `out` with distinct f6e2m3 values. `out`
/// must be a one-byte-per-element storage buffer (e.g. microfloat::f6e2m3).
pub fn call_test_fill_f6e2m3<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    dispatch_single_buffer(
        cbb,
        kernels,
        Source::TestFillF6e2m3,
        KernelName::TestFillF6e2m3,
        WORKGROUP_SIZE,
        out,
        total,
    )
}
