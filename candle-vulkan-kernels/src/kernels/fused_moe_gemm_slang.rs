//! Fused routed-MoE quantized GEMM dispatch:
//! `out[route, n] = lhs[route, k] @ dequant(W[ids[route], n, k])`.
//!
//! The weight stays quantized in VRAM (no f32 materialization); each
//! thread dequantizes its (route, column) weight in registers while
//! accumulating the dot product. `lhs` is the `(num_routes, k)` f32
//! matrix (the per-route activations), `ids` the `(num_routes,)` u32
//! expert ids, `w` the raw quantized bytes of the `(experts, n, k)`
//! weight, and `output` the `(num_routes, n)` f32 result. `params` holds
//! `(n, k, weight_expert_bytes)`. Each 32-thread workgroup handles 32
//! output columns for one route; `k` must be a multiple of the quantized
//! block size (32 for Q8_0, 256 for the K-quants).
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;

use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::push_constants::FusedMoeGemmParams;
use crate::source::Source;

const TILE: usize = 32;

/// Records a fused routed-MoE dequant+GEMM dispatch onto `cbb`. `lhs` is
/// the `(num_routes, k)` f32 matrix, `w` the raw quantized bytes of the
/// `(experts, n, k)` weight, `ids` the `(num_routes,)` u32 expert ids,
/// and `output` the `(num_routes, n)` f32 result. `params` is pushed
/// through the pipeline's push constant block. Each 32-thread workgroup
/// handles 32 output columns for one route; `k` must be a multiple of the
/// quantized block size (32 for Q8_0, 256 for the K-quants).
pub fn call_fused_moe_gemm_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    lhs: &BufferView<f32>,
    output: &BufferView<f32>,
    w: &BufferView<u8>,
    ids: &BufferView<u32>,
    params: &FusedMoeGemmParams,
    n: usize,
    num_routes: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let info0 = buf_info(lhs);
    let info1 = buf_info(output);
    let info2 = buf_info(w);
    let info3 = buf_info(ids);

    let writes = [(0, info0), (1, info1), (2, info2), (3, info3)];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(entry.pipeline);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, (n.div_ceil(TILE)) as u32, num_routes as u32]);
    Ok(())
}
