//! Fills a 6-bit E3M2 storage buffer with all 64 possible values. Thread
//! `i` writes byte `i` (for `i` in 0..64). Used to validate F6E3M2
//! VRAM round-trips end to end.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::dispatch_single_buffer;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
/// Threads per workgroup in `fill_f6e3m2.slang` (its `numthreads` is 256).
const WORKGROUP_SIZE: usize = 256;
/// Fills the first `total` elements of `out` with distinct f6e3m2 values. `out`
/// must be a one-byte-per-element storage buffer (e.g. microfloat::f6e3m2).
pub fn call_test_fill_f6e3m2<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    total: usize,
) -> Result<(), VulkanKernelError> {
    dispatch_single_buffer(
        cbb,
        kernels,
        Source::TestFillF6e3m2,
        KernelName::TestFillF6e3m2,
        WORKGROUP_SIZE,
        out,
        total,
    )
}
