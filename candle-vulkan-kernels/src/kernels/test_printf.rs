//! Test kernel: validates slang `printf()` debug statements for every data
//! type supported by the backend. See `shaders/test/test_printf.slang` for
//! the buffer layout.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::source::Source;

/// Runs the `test_printf` kernel: copies the 18 64-bit words from `in_` to
/// `out_` and prints one "Expected ..., actual ..." line per word via
/// slang `printf`. `in_` and `out_` must be 64-bit storage buffers.
pub fn call_test_printf<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    in_: &BufferView<T>,
    out_: &BufferView<T>,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::TestPrintf, KernelName::TestPrintf)?;
    let in_info = buf_info(in_);
    let out_info = buf_info(out_);
    let writes = [(0, in_info), (1, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;

    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.dispatch([1, 1, 1]);
    Ok(())
}
