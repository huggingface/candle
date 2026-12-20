//! Slang `dst[i] = src[i] * mul + add` dispatch over dtype storage buffers.
//! Parameters travel through the pipeline's push constant block.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::GemmParams;
use crate::source::Source;

const WORKGROUP_SIZE: usize = 256;

/// Records an affine dispatch onto `cbb`. `input` and `output` share the
/// element type `T` (the dtype's GPU storage type). `params` (`total`,
/// `mul`, `add`) is pushed through the pipeline's push constant block
/// (`AffineParams` for non-f64 kernels, `AffineParamsF64` for `affine_f64`).
pub fn call_affine_slang<T, P: Copy>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    input: &BufferView<T>,
    output: &BufferView<T>,
    params: &P,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let input_info = buf_info(input);
    let output_info = buf_info(output);
    let writes = [(0, input_info), (1, output_info)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let workgroups = total.div_ceil(WORKGROUP_SIZE) as u32;
    cbb.dispatch([workgroups, 1, 1]);
    Ok(())
}

/// Cooperative-matrix affine (GEMM + bias) dispatch:
/// `out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n] + bias[n]` for element
/// type `T` (the dtype's GPU storage type). `params` is pushed through the
/// pipeline's push constant block; the dispatch is
/// `(ceil(m/32), ceil(n/32), batch)` workgroups of 64.
pub fn call_affine_wg_coopmat_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<T>,
    rhs: &BufferView<T>,
    bias: &BufferView<T>,
    output: &BufferView<T>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
) -> Result<(), VulkanKernelError> {
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = crate::kernels::dispatch::buf_info(lhs);
    let info1 = crate::kernels::dispatch::buf_info(rhs);
    let info2 = crate::kernels::dispatch::buf_info(bias);
    let info3 = crate::kernels::dispatch::buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2), (3, info3)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([m.div_ceil(32) as u32, n.div_ceil(32) as u32, batch as u32]);
    Ok(())
}

/// Subgroup-scope cooperative-matrix affine dispatch.
pub fn call_affine_coopmat_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<T>,
    rhs: &BufferView<T>,
    bias: &BufferView<T>,
    output: &BufferView<T>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
    tile_cols_per_workgroup: usize,
) -> Result<(), VulkanKernelError> {
    // RADV workaround: prime the output buffer so a readback recorded
    // after this dispatch in the same command buffer sees the kernel's
    // store (see `Kernels::prime_coopmat_output`).
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = crate::kernels::dispatch::buf_info(lhs);
    let info1 = crate::kernels::dispatch::buf_info(rhs);
    let info2 = crate::kernels::dispatch::buf_info(bias);
    let info3 = crate::kernels::dispatch::buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2), (3, info3)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([
        m.div_ceil(16) as u32,
        n.div_ceil(16).div_ceil(tile_cols_per_workgroup) as u32,
        batch as u32,
    ]);
    Ok(())
}
