//! Constant fill dispatch. Parameters (`count`, `value`) travel through
//! the pipeline's push constant block.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::{
    ConstSetF64Params, ConstSetI64Params, ConstSetParams, ConstSetU32Params,
};
use crate::source::Source;
/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block.
pub fn call_const_set_f32(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<f32>,
    params: &ConstSetParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSet, KernelName::ConstSetF32)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a f16 storage buffer.
pub fn call_const_set_f16<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    params: &ConstSetParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetF16, KernelName::ConstSetF16)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a bf16 storage buffer.
pub fn call_const_set_bf16<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    params: &ConstSetParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetBf16, KernelName::ConstSetBf16)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a u32 storage buffer.
pub fn call_const_set_u32(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<u32>,
    params: &ConstSetU32Params,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetU32, KernelName::ConstSetU32)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a i64 storage buffer.
pub fn call_const_set_i64(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<i64>,
    params: &ConstSetI64Params,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetI64, KernelName::ConstSetI64)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a u8 storage buffer.
pub fn call_const_set_u8(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<u8>,
    params: &ConstSetParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetU8, KernelName::ConstSetU8)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a f64 storage buffer.
pub fn call_const_set_f64(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<f64>,
    params: &ConstSetF64Params,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetF64, KernelName::ConstSetF64)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}

/// Records a constant-fill dispatch (`main`) onto `cbb`: the first `total`
/// elements of `out` get `value` written to them. `params` (`count`,
/// `value`) is pushed through the pipeline's push constant block. `out`
/// must be a f8e4m3 storage buffer.
pub fn call_const_set_f8e4m3<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    out: &BufferView<T>,
    params: &ConstSetParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::ConstSetF8E4M3, KernelName::ConstSetF8E4M3)?;
    let out_info = buf_info(out);
    let writes = [(0, out_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = (total as u64).div_ceil(256);
    cbb.dispatch([workgroups as u32, 1, 1]);
    Ok(())
}
