//! Slang fused decode Q/K RMSNorm + RoPE + F16 KV-cache row write dispatch.
//!
//! One 256-thread workgroup per row (dispatched along Y to avoid RADV's
//! multi-workgroup X-axis issue): q_heads rows for Q, kv_heads rows for K and
//! kv_heads rows for V.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::QkNormRopeKvParams;
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records the fused Q/K norm+RoPE+KV-row-write dispatch.
///
/// `q` is `(q_heads, d)` f32, `k`/`v` are `(kv_heads, d)` f32, `q_alpha`/
/// `k_alpha` are `(d,)` f32, `cos`/`sin` are `(d/2,)` f32 for the current
/// position, `q_out`/`k_out` are the f32 outputs, and `k_cache`/`v_cache` are
/// f16 `(kv_heads, max_len, d)` caches whose `cache_row` row is written.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_norm_rope_kv_slang<C>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    q: &BufferView<f32>,
    k: &BufferView<f32>,
    v: &BufferView<f32>,
    q_alpha: &BufferView<f32>,
    k_alpha: &BufferView<f32>,
    cos: &BufferView<f32>,
    sin: &BufferView<f32>,
    q_out: &BufferView<f32>,
    k_out: &BufferView<f32>,
    k_cache: &BufferView<C>,
    v_cache: &BufferView<C>,
    params: &QkNormRopeKvParams,
    total_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let writes = [
        (0, buf_info(q)),
        (1, buf_info(k)),
        (2, buf_info(v)),
        (3, buf_info(q_alpha)),
        (4, buf_info(k_alpha)),
        (5, buf_info(cos)),
        (6, buf_info(sin)),
        (7, buf_info(q_out)),
        (8, buf_info(k_out)),
        (9, buf_info(k_cache)),
        (10, buf_info(v_cache)),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, total_rows as u32, 1]);
    Ok(())
}

/// Graph-parameter variant: `cos`/`sin` are the full `(max_pos, d/2)` tables
/// and `ctrl` is the slot's GraphParams buffer viewed as `u32` words
/// (`ctrl[3]` = cache row, `ctrl[5]` = RoPE row). Binding 11 is the control
/// buffer.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_norm_rope_kv_graph_slang<C>(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    q: &BufferView<f32>,
    k: &BufferView<f32>,
    v: &BufferView<f32>,
    q_alpha: &BufferView<f32>,
    k_alpha: &BufferView<f32>,
    cos: &BufferView<f32>,
    sin: &BufferView<f32>,
    q_out: &BufferView<f32>,
    k_out: &BufferView<f32>,
    k_cache: &BufferView<C>,
    v_cache: &BufferView<C>,
    ctrl: &BufferView<u32>,
    params: &QkNormRopeKvParams,
    total_rows: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let writes = [
        (0, buf_info(q)),
        (1, buf_info(k)),
        (2, buf_info(v)),
        (3, buf_info(q_alpha)),
        (4, buf_info(k_alpha)),
        (5, buf_info(cos)),
        (6, buf_info(sin)),
        (7, buf_info(q_out)),
        (8, buf_info(k_out)),
        (9, buf_info(k_cache)),
        (10, buf_info(v_cache)),
        (11, buf_info(ctrl)),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, total_rows as u32, 1]);
    Ok(())
}
