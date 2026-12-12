//! Byte-granular constant fill: stamps a 4-byte pattern over a byte region.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::ConstFillBytesParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records a byte-granular constant fill onto `cbb`: every byte of `dst`
/// gets the corresponding byte of the 4-byte `pattern` (repeated). `params`
/// is pushed through the pipeline's push constant block; the dispatch is
/// `(ceil(byte_len/256), 1, 1)` workgroups of 256 threads.
pub fn call_const_fill_bytes(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    dst: &BufferView<u8>,
    params: &ConstFillBytesParams,
    byte_len: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstFillBytes, KernelName::ConstFillBytes)?;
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
