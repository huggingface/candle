//! `copy2d` in wax.
//!
//! Copying is dtype agnostic in the sense that we only care about type width.

use super::dispatch::{bind_scalars, build, View, WaxPipeline};
use crate::metal::{Buffer, ComputeCommandEncoder, Device};
use crate::utils::{set_param, Input, Output};
use crate::{BufferOffset, EncoderProvider, MetalKernelError};
use std::sync::{Arc, OnceLock};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    elem: &'static str,
    block: usize,
    entry: &'static str,
}

fn memo() -> &'static wax_cache::Memo<Key, Arc<WaxPipeline>> {
    static P: OnceLock<wax_cache::Memo<Key, Arc<WaxPipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

/// Elements processed per threadgroup.
/// Snap to a fixed grid of [32, 64, 128, 256] to cap module cache growth.
fn block(length: usize) -> usize {
    length.clamp(32, 256).next_power_of_two()
}

fn pipeline(device: &Device, key: &Key) -> Result<Arc<WaxPipeline>, MetalKernelError> {
    memo().get_or_build(key, || {
        let disk = format!(
            "C2|{}|{}|{}|{}|{:?}",
            wax_kernels::copy2d::SOURCE_HASH,
            key.entry,
            key.elem,
            key.block,
            wax_metal::TargetProfile::host()
        )
        .into_bytes();
        let (elem, bk, entry) = (key.elem, key.block, key.entry);
        build(device, &disk, entry, move || {
            wax_frontend::KernelCompiler::new(
                wax_kernels::copy2d::module_ast,
                wax_kernels::copy2d::MODULE_NAME,
                entry,
            )
            .generics(vec![elem.to_string(), bk.to_string()])
            // Dynamic row stride, contiguous inner axis.
            .strides(&[("src", &[-1, 1]), ("out", &[-1, 1])])
            .compile()
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("copy2d compile: {e:?}")))?
            .to_wax_module(entry)
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("copy2d module: {e}")))
        })
    })
}

/// `out[i*dst_s + j] = src[i*src_s + j]` for `i < d1`, `j < d2`.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_copy2d(
    device: &Device,
    ep: impl EncoderProvider,
    elem_bytes: usize,
    d1: usize,
    d2: usize,
    src_s: usize,
    dst_s: usize,
    src: BufferOffset,
    out: &Buffer,
    dst_offset: usize,
) -> Result<(), MetalKernelError> {
    let elem = wax_kernels::copy2d::dtype_for_width(elem_bytes).ok_or_else(|| {
        MetalKernelError::LoadLibraryError(format!("wax copy2d: no dtype of {elem_bytes} bytes"))
    })?;
    let block = block(d2);
    let entry = wax_kernels::copy2d::entry_for(d2, block);
    let pipeline = pipeline(device, &Key { elem, block, entry })?;

    let views = [
        View {
            shape: &[d1, d2],
            stride: &[src_s, 1],
        },
        View {
            shape: &[d1, d2],
            stride: &[dst_s, 1],
        },
    ];

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline.pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&src));
    set_param(encoder, 1, Output::with_offset(out, dst_offset));
    bind_scalars(encoder, 2, &pipeline.scalars, &views)?;
    encoder.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: d2.div_ceil(block),
            height: d1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: block,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
