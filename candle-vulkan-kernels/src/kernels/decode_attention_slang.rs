//! Slang two-pass flash-decode single-query decode attention dispatch.
//! Parameters travel through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::{DecodeAttentionGraphParams, DecodeAttentionParams};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Number of KV positions handled by one (head, chunk) workgroup of the
/// first `decode_attention` pass; must match the shader's `CHUNK`
/// constant.
pub const DECODE_ATTENTION_CHUNK: usize = 128;

/// Records the two-pass flash-decode dispatch. `q` is `(num_heads,
/// head_dim)` f32, `k` and `v` are `(num_kv_heads, kv_len, head_dim)`
/// f16, `scratch` is `(num_heads * num_chunks * (2 + head_dim))` f32
/// (partials written by pass 1, read by pass 2), and `dst` is
/// `(num_heads, head_dim)` f32. `params` travels through the push
/// constant block. Both entry points of the module share the five
/// buffer bindings (q=0, k=1, v=2, scratch=3, out=4), so every call
/// writes all five. Pass 1 dispatches `[1, num_heads, num_chunks]`
/// workgroups of 32 threads (heads along Y, chunks along Z); pass 2
/// dispatches `[1, num_heads, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn call_decode_attention_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    q: &BufferView<f32>,
    k: &BufferView<half::f16>,
    v: &BufferView<half::f16>,
    scratch: &BufferView<f32>,
    dst: &BufferView<f32>,
    params: &DecodeAttentionParams,
    num_heads: usize,
    num_chunks: usize,
) -> Result<(), VulkanKernelError> {
    let q_info = buf_info(q);
    let k_info = buf_info(k);
    let v_info = buf_info(v);
    let scratch_info = buf_info(scratch);
    let dst_info = buf_info(dst);
    let writes = [
        (0, q_info),
        (1, k_info),
        (2, v_info),
        (3, scratch_info),
        (4, dst_info),
    ];

    // Pass 1: (head, chunk) online-softmax partials into `scratch`.
    let entry = kernels.load_entry(Source::DecodeAttention, KernelName::DecodeAttention)?;
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, num_heads as u32, num_chunks as u32]);

    // Pass 2: merge the per-head partials into `dst`.
    let entry = kernels.load_entry(Source::DecodeAttention, KernelName::DecodeAttentionCombine)?;
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, num_heads as u32, 1]);
    Ok(())
}

/// Graph-parameter variant of the two-pass flash-decode dispatch: `k`/`v`
/// are the full `(num_kv_heads, max_len, head_dim)` f16 caches, `scratch`
/// has layout `[num_heads][max_chunks][2 + head_dim]` f32, and `ctrl` is the
/// slot's GraphParams buffer viewed as `u32` words (`ctrl[4]` = active
/// kv_len). Both passes read the active length from `ctrl`; pass 1
/// dispatches the fixed `max_chunks` workgroups and chunks past the active
/// length return immediately.
#[allow(clippy::too_many_arguments)]
pub fn call_decode_attention_graph_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    q: &BufferView<f32>,
    k: &BufferView<half::f16>,
    v: &BufferView<half::f16>,
    scratch: &BufferView<f32>,
    dst: &BufferView<f32>,
    ctrl: &BufferView<u32>,
    params: &DecodeAttentionGraphParams,
    num_heads: usize,
    max_chunks: usize,
) -> Result<(), VulkanKernelError> {
    let writes = [
        (0, buf_info(q)),
        (1, buf_info(k)),
        (2, buf_info(v)),
        (3, buf_info(scratch)),
        (4, buf_info(dst)),
        (5, buf_info(ctrl)),
    ];

    let entry = kernels.load_entry(
        Source::DecodeAttentionGraph,
        KernelName::DecodeAttentionGraph,
    )?;
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, num_heads as u32, max_chunks as u32]);

    let entry = kernels.load_entry(
        Source::DecodeAttentionGraph,
        KernelName::DecodeAttentionCombineGraph,
    )?;
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    cbb.dispatch([1, num_heads as u32, 1]);
    Ok(())
}
