//! Slang fused KV cache row-append dispatch: copies one new key row and
//! one new value row into pre-allocated caches in a single dispatch.
//! Parameters travel through the pipeline's push constant block.
use crate::err::VulkanKernelError;
use crate::kernel::KernelName;
use crate::kernel_ash::AshKernels;
use crate::kernels::dispatch::{buf_info, descriptor_set};
use crate::push_constants::{KvRowCopyParams, KvRowsCopyParams};
use crate::runtime::BufferView;
use crate::runtime::CommandRecorder;
use crate::source::Source;

/// Records the fused KV row-append dispatch: `src_k`/`src_v` each hold
/// `(heads * head_dim)` f32 values (head-major), and the row is written to
/// `dst[head * stride + row * head_dim + col]` of `dst_k`/`dst_v`.
/// `params` (`heads`, `head_dim`, `row`, `stride`) is pushed through the
/// pipeline's push constant block.
pub fn call_kv_row_copy_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    source: Source,
    name: KernelName,
    src_k: &BufferView<f32>,
    src_v: &BufferView<f32>,
    dst_k: &BufferView<half::f16>,
    dst_v: &BufferView<half::f16>,
    params: &KvRowCopyParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let src_k_info = buf_info(src_k);
    let src_v_info = buf_info(src_v);
    let dst_k_info = buf_info(dst_k);
    let dst_v_info = buf_info(dst_v);
    let writes = [
        (0, src_k_info),
        (1, src_v_info),
        (2, dst_k_info),
        (3, dst_v_info),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let groups = total.div_ceil(256);
    cbb.dispatch([groups as u32, 1, 1]);
    Ok(())
}

/// Records the fused multi-row KV cache append: `src_k`/`src_v` are
/// contiguous f32 `(heads, rows, head_dim)` tensors and `rows` rows are
/// written starting at `dst_row` into the f16 `(heads, max_len, head_dim)`
/// caches with a uniform `dst_stride` between heads.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_rows_copy_slang(
    cbb: &mut CommandRecorder<'_>,
    kernels: &AshKernels,
    src_k: &BufferView<f32>,
    src_v: &BufferView<f32>,
    dst_k: &BufferView<half::f16>,
    dst_v: &BufferView<half::f16>,
    params: &KvRowsCopyParams,
    total: usize,
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(Source::KvRowsCopy, KernelName::KvRowsCopy)?;
    let writes = [
        (0, buf_info(src_k)),
        (1, buf_info(src_v)),
        (2, buf_info(dst_k)),
        (3, buf_info(dst_v)),
    ];
    let set = descriptor_set(cbb, kernels, &entry.set_layout, &writes)?;
    cbb.bind_pipeline_compute(&entry);
    cbb.bind_descriptor_sets(entry.layout, set);
    cbb.push_constants(entry.layout, params);
    let groups = total.div_ceil(256);
    cbb.dispatch([groups as u32, 1, 1]);
    Ok(())
}
