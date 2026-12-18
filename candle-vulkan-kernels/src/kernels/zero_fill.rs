//! GPU zero-fill dispatch: writes zero to every byte of a device buffer.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ZeroFillParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a zero-fill dispatch onto `cbb`: every byte of `dst` is set to 0.
/// `params` is pushed through the pipeline's push constant block; the dispatch is
/// `(ceil(byte_len/256), 1, 1)` workgroups of 256 threads.
pub fn call_zero_fill(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    dst: &BufferView<u8>,
    params: &ZeroFillParams,
    byte_len: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ZeroFill, KernelName::ZeroFill)?;
    let info0 = buf_info(dst);

    let writes = [(0, info0)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (byte_len as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
