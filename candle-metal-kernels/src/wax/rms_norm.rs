//! `rms_norm` through wax

use crate::metal::{Buffer, ComputeCommandEncoder, Device};
use crate::utils::{set_param, Input, Output};
use crate::{BufferOffset, MetalKernelError};
use std::sync::{Arc, OnceLock};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    dtype: &'static str,
    n: usize,
    block: usize,
    entry: &'static str,
}

fn memo() -> &'static wax_cache::Memo<Key, Arc<super::dispatch::WaxPipeline>> {
    static P: OnceLock<wax_cache::Memo<Key, Arc<super::dispatch::WaxPipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

/// Threadgroup width for a row of `n`.
///
/// Row is reduced per threadgroup, so width must span entire reduction.
/// Multiple of 32 for cross-SIMD reduce, and at most 1024 (threadgroup max).
fn block(n: usize) -> usize {
    if n <= 1024 {
        return n.div_ceil(32) * 32;
    }

    (1..=32)
        .rev()
        .map(|d| d * 32)
        .find(|bs| n % bs == 0)
        .unwrap_or(1024)
}

fn pipeline(
    device: &Device,
    key: &Key,
) -> Result<Arc<super::dispatch::WaxPipeline>, MetalKernelError> {
    memo().get_or_build(key, || {
        let disk = format!(
            "RN|{}|{}|{}|{}|{}|{:?}",
            wax_kernels::rms_norm::SOURCE_HASH,
            key.entry,
            key.dtype,
            key.n,
            key.block,
            wax_metal::TargetProfile::host()
        )
        .into_bytes();
        let n = key.n as i32;
        let (dtype, block, entry) = (key.dtype, key.block, key.entry);
        super::dispatch::build(device, &disk, entry, move || {
            wax_frontend::KernelCompiler::new(
                wax_kernels::rms_norm::module_ast,
                wax_kernels::rms_norm::MODULE_NAME,
                entry,
            )
            .generics(vec![dtype.to_string(), n.to_string(), block.to_string()])
            // Using inner stride 0 means all lanes read eps_meta[0].
            .strides(&[
                ("x", &[n, 1]),
                ("w", &[1]),
                ("eps_meta", &[0]),
                ("out", &[n, 1]),
            ])
            .compile()
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("rms_norm compile: {e:?}")))?
            .to_wax_module(entry)
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("rms_norm module: {e}")))
        })
    })
}

/// `out[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * w`, `rows` rows of width `n`.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_rms_norm(
    device: &Device,
    ep: impl crate::EncoderProvider,
    dtype: &'static str,
    rows: usize,
    n: usize,
    eps: f32,
    input: BufferOffset,
    alpha: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let block = block(n);
    let pipeline = pipeline(
        device,
        &Key {
            dtype,
            n,
            block,
            entry: wax_kernels::rms_norm::entry_for(n, block),
        },
    )?;
    let xs = [rows, n];
    let xst = [n, 1];
    let ws = [n];
    let wst = [1usize];
    let es = [1usize];
    let est = [0usize];
    let views = [
        super::dispatch::View {
            shape: &xs,
            stride: &xst,
        },
        super::dispatch::View {
            shape: &ws,
            stride: &wst,
        },
        super::dispatch::View {
            shape: &es,
            stride: &est,
        },
        super::dispatch::View {
            shape: &xs,
            stride: &xst,
        },
    ];
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline.pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&input));
    set_param(encoder, 1, Input::from_buffer_offset(&alpha));
    encoder.set_bytes(2, &eps);
    set_param(encoder, 3, Output::new(output));
    super::dispatch::bind_scalars(encoder, 4, &pipeline.scalars, &views)?;
    encoder.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: rows,
            height: 1,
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
