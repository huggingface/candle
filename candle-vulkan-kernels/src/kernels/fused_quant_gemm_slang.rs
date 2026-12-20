//! Fused quantized GEMM dispatches:
//! `out[row, col] = lhs[row, k] @ dequant(W[col, k])`.
//!
//! The weight stays quantized in VRAM (no f32 materialization); the kernel
//! dequantizes on the fly. `source`/`name` select the quantization format
//! and the lhs row count: the decode variants (`*Gemm`, `m == 1`) use the
//! single-row kernels, the prefill variants (`*GemmM`, `m > 1`) the
//! multi-row kernels.
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::FusedQuantGemmParams;
use crate::source::Source;

const TILE: usize = 32;

/// Records a fused dequant+GEMM dispatch onto `cbb` for an `m`-row lhs.
/// `w` holds the raw quantized bytes of the `(n, k)` weight, `lhs` is the
/// `(m, k)` f32 matrix, `output` is the `(m, n)` f32 result. `params`
/// is pushed through the pipeline's push constant block. Each 32-thread workgroup handles 32 output columns
/// (one thread per column for decode, one thread per output element for
/// prefill; in-register dequantization, no shared memory); `k` must be a
/// multiple of the quantized block size (32 for Q4_0/Q5_0/Q5_1/Q8_0/Q8_1,
/// 256 for Q4_K/Q5_K/Q8_K).
pub fn call_fused_quant_gemm_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<f32>,
    w: &BufferView<u8>,
    output: &BufferView<f32>,
    params: &FusedQuantGemmParams,
    m: usize,
    n: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(output);
    let info2 = buf_info(w);

    let writes = [(0, info0), (1, info1), (2, info2)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    // The prefill (*GemmM) kernels are tiled 8 rows per workgroup (dequant-once
    // per 8-row block); the decode kernels map one workgroup per row (m == 1).
    let z = match source {
        Source::FusedQ40GemmM
        | Source::FusedQ4kGemmM
        | Source::FusedQ5kGemmM
        | Source::FusedQ6kGemmM
        | Source::FusedQ8kGemmM => m.div_ceil(8),
        _ => m,
    };
    // The gate/up variants use a 32-thread workgroup with two threads per
    // output column (16 columns per workgroup).
    let cols_per_group = match name {
        KernelName::FusedQ40GemmGateUpF32
        | KernelName::FusedQ4kGemmGateUpF32
        | KernelName::FusedQ50GemmGateUpF32
        | KernelName::FusedQ51GemmGateUpF32
        | KernelName::FusedQ80GemmGateUpF32
        | KernelName::FusedQ81GemmGateUpF32
        | KernelName::FusedQ5kGemmGateUpF32
        | KernelName::FusedQ6kGemmGateUpF32
        | KernelName::FusedQ8kGemmGateUpF32 => 16,
        _ => TILE,
    };
    cbb.dispatch([1, (n.div_ceil(cols_per_group)) as u32, z as u32]);
    Ok(())
}

/// Records a fused dequant+GEMM + greedy-argmax partial dispatch onto `cbb`
/// for a single-row lhs: the same per-column dot product as
/// [`call_fused_quant_gemm_slang`], but each 32-thread workgroup reduces its
/// 32 columns to one `(partial_val, partial_idx)` entry instead of writing
/// the full logits vector. `partial_val`/`partial_idx` must hold
/// `n.div_ceil(32)` elements; `argmax_reduce_slang` reduces them to the
/// winning index.
#[allow(clippy::too_many_arguments)]
pub fn call_fused_quant_gemm_argmax_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<f32>,
    w: &BufferView<u8>,
    partial_val: &BufferView<f32>,
    partial_idx: &BufferView<u32>,
    params: &FusedQuantGemmParams,
    n: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let info_lhs = buf_info(lhs);
    let info_w = buf_info(w);
    let info_val = buf_info(partial_val);
    let info_idx = buf_info(partial_idx);
    // Bindings 0..4: lhs, unused g_Out placeholder (weight buffer is a valid
    // storage buffer), weight, partial values, partial indices.
    let writes = [
        (0, info_lhs),
        (1, info_w),
        (2, info_w),
        (3, info_val),
        (4, info_idx),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, n.div_ceil(32) as u32, 1]);
    Ok(())
}
