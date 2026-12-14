//! Half-split rotary embedding through wax.

use super::dispatch::{bind_scalars, build, View, WaxPipeline};
use crate::metal::{Buffer, ComputeCommandEncoder, Device};
use crate::utils::{set_param, Input, Output};
use crate::{BufferOffset, EncoderProvider, MetalKernelError};
use std::sync::{Arc, OnceLock};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    dtype: &'static str,
    d: usize,
    t: usize,
    ht: usize,
    /// Batch stride. 0 when cos/sin shared for the entire batch, `t*d/2` when per-batch.
    cos_batch: usize,
    entry: &'static str,
}

fn memo() -> &'static wax_cache::Memo<Key, Arc<WaxPipeline>> {
    static P: OnceLock<wax_cache::Memo<Key, Arc<WaxPipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

fn pipeline(device: &Device, key: &Key) -> Result<Arc<WaxPipeline>, MetalKernelError> {
    memo().get_or_build(key, || {
        let disk = format!(
            "RP|{}|{}|{}|{}|{}|{}|{}|{:?}",
            wax_kernels::rope::SOURCE_HASH,
            key.entry,
            key.dtype,
            key.d,
            key.t,
            key.ht,
            key.cos_batch,
            wax_metal::TargetProfile::host()
        )
        .into_bytes();
        let (d, half) = (key.d as i32, (key.d / 2) as i32);
        let (dtype, t, entry) = (key.dtype, key.t, key.entry);
        let (ht, cos_batch) = (key.ht as i32, key.cos_batch as i32);
        build(device, &disk, entry, move || {
            wax_frontend::KernelCompiler::new(
                wax_kernels::rope::module_ast,
                wax_kernels::rope::MODULE_NAME,
                entry,
            )
            .generics(vec![
                dtype.to_string(),
                half.to_string(),
                t.to_string(),
                ht.to_string(),
            ])
            .strides(&[
                ("x", &[d, half, 1]),
                ("cos", &[cos_batch, half, 1]),
                ("sin", &[cos_batch, half, 1]),
                ("out", &[d, half, 1]),
            ])
            .compile()
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("rope compile: {e:?}")))?
            .to_wax_module(entry)
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("rope module: {e}")))
        })
    })
}

#[allow(clippy::too_many_arguments)]
pub fn call_wax_rope(
    device: &Device,
    ep: impl EncoderProvider,
    dtype: &'static str,
    rows: usize,
    t: usize,
    d: usize,
    heads_times_t: usize,
    cos_batch: usize,
    src: BufferOffset,
    cos: BufferOffset,
    sin: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let half = d / 2;
    let pipeline = pipeline(
        device,
        &Key {
            dtype,
            d,
            t,
            ht: heads_times_t,
            cos_batch,
            entry: wax_kernels::rope::entry_for(half),
        },
    )?;
    // Shapes/strides as the kernel views them.
    let batches = if cos_batch == 0 {
        1
    } else {
        rows / heads_times_t
    };
    let cs = [batches, t, half];
    let cst = [cos_batch, half, 1];
    let views = [
        View {
            shape: &[rows, 2, half],
            stride: &[d, half, 1],
        },
        View {
            shape: &cs,
            stride: &cst,
        },
        View {
            shape: &cs,
            stride: &cst,
        },
        View {
            shape: &[rows, 2, half],
            stride: &[d, half, 1],
        },
    ];

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline.pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&src));
    set_param(encoder, 1, Input::from_buffer_offset(&cos));
    set_param(encoder, 2, Input::from_buffer_offset(&sin));
    set_param(encoder, 3, Output::new(output));
    bind_scalars(encoder, 4, &pipeline.scalars, &views)?;
    encoder.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
