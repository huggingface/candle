//! Slang tiled GEMM dispatch: `out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n]`.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::{Fp8GemmParams, GemmParams};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;
const TILE: usize = 16;
/// Records a tiled GEMM dispatch onto `cbb` for element type `T`. `params` is pushed
/// through the pipeline's push constant block; the dispatch is
/// `(ceil(m/16), ceil(n/16/tile_cols_per_workgroup), batch)` workgroups of
/// 16x16. Coopmat shaders pass the number of 16-column tiles each workgroup
/// computes (one per subgroup); classic shaders pass 1.
pub fn call_gemm_slang<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<T>,
    rhs: &BufferView<T>,
    output: &BufferView<T>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
    tile_cols_per_workgroup: usize,
) -> Result<(), VulkanKernelError> {
    // RADV workaround: prime the output buffer so a readback recorded
    // after this dispatch in the same command buffer sees the GEMM's
    // store (see `Kernels::prime_coopmat_output`).
    if matches!(
        source,
        Source::GemmCoopMatF16
            | Source::GemmCoopMatBf16
            | Source::GemmCoopMatF16Conv
            | Source::GemmCoopMatBf16Conv
    ) {
        kernels.prime_coopmat_output(cbb, output)?;
    }
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(rhs);
    let info2 = buf_info(output);

    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([
        m.div_ceil(TILE) as u32,
        n.div_ceil(TILE).div_ceil(tile_cols_per_workgroup) as u32,
        batch as u32,
    ]);
    Ok(())
}

/// Records a Quantized weight cooperative-matrix GEMM. `lhs` is f16 activations,
/// `rhs` is the raw GGUF quantized bytes, and `output`
/// is f16. The decode happens in the kernel via a block-load decode
/// function, so the weights are never materialized as f16/f32.
#[allow(clippy::too_many_arguments)]
pub fn call_gemm_quant_coopmat(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<half::f16>,
    rhs: &BufferView<u8>,
    output: &BufferView<half::f16>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
    tile_cols_per_workgroup: usize,
) -> Result<(), VulkanKernelError> {
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(rhs);
    let info2 = buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([
        m.div_ceil(TILE) as u32,
        n.div_ceil(TILE).div_ceil(tile_cols_per_workgroup) as u32,
        batch as u32,
    ]);
    Ok(())
}

/// Records an FP8 (E4M3) cooperative-matrix GEMM: `lhs` is `[m,k]` and
/// `rhs` is `[n,k]` row-major, `output` is f32 `[m,n]`. The per-tensor
/// scales are applied to the f32 accumulator in the kernel.
#[allow(clippy::too_many_arguments)]
pub fn call_gemm_fp8_coopmat(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<u8>,
    rhs: &BufferView<u8>,
    output: &BufferView<f32>,
    params: &Fp8GemmParams,
    m: usize,
    n: usize,
    tile_cols_per_workgroup: usize,
) -> Result<(), VulkanKernelError> {
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(rhs);
    let info2 = buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([
        m.div_ceil(TILE) as u32,
        n.div_ceil(TILE).div_ceil(tile_cols_per_workgroup) as u32,
        1,
    ]);
    Ok(())
}

/// Records a workgroup-scope cooperative-matrix GEMM with 32x32 output
/// tiles. One 64-thread workgroup computes each tile.
pub fn call_gemm_wg_coopmat<T>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<T>,
    rhs: &BufferView<T>,
    output: &BufferView<T>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
) -> Result<(), VulkanKernelError> {
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(rhs);
    let info2 = buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([m.div_ceil(32) as u32, n.div_ceil(32) as u32, batch as u32]);
    Ok(())
}

/// Records a cooperative-matrix GEMM whose accumulator (and output) is f32
/// while the inputs stay `In` (f16 or bf16). The f32 accumulation avoids the
/// precision loss of the narrow f16/bf16 accumulator over long K reductions;
/// the caller converts the f32 output back to the tensor's dtype afterwards.
pub fn call_gemm_coopmat_f32_out<In>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<In>,
    rhs: &BufferView<In>,
    output: &BufferView<f32>,
    params: &GemmParams,
    batch: usize,
    m: usize,
    n: usize,
    tile_cols_per_workgroup: usize,
) -> Result<(), VulkanKernelError> {
    kernels.prime_coopmat_output(cbb, output)?;
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(rhs);
    let info2 = buf_info(output);
    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([
        m.div_ceil(TILE) as u32,
        n.div_ceil(TILE).div_ceil(tile_cols_per_workgroup) as u32,
        batch as u32,
    ]);
    Ok(())
}
