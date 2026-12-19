//! Graph-decode token selection/copy dispatches (one thread each).
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records `dst[0] = (ctrl[6] & 1) ? ctrl[2] : src[0]` (host token vs
/// previous slot's sampled token, both from the slot GraphParams buffer).
pub fn call_decode_token_select_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    ctrl: &BufferView<u32>,
    src: &BufferView<u32>,
    dst: &BufferView<u32>,
) -> Result<(), VulkanKernelError> {
    record(cbb, kernels, KernelName::DecodeTokenSelect, ctrl, src, dst)
}

/// Records a one-element compute copy `dst[0] = src[0]` (no transfer
/// command, keeping captured graphs free of transfers).
pub fn call_copy_token_u32_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    ctrl: &BufferView<u32>,
    src: &BufferView<u32>,
    dst: &BufferView<u32>,
) -> Result<(), VulkanKernelError> {
    record(cbb, kernels, KernelName::CopyTokenU32, ctrl, src, dst)
}

fn record(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    name: KernelName,
    ctrl: &BufferView<u32>,
    src: &BufferView<u32>,
    dst: &BufferView<u32>,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::DecodeTokenSelect, name)?;
    let writes = [(0, buf_info(ctrl)), (1, buf_info(src)), (2, buf_info(dst))];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.dispatch([1, 1, 1]);
    Ok(())
}
