//! Unary/binary ops in wax.

use super::cache::persistent_cache;
use crate::utils::{set_param, Input, Output};
use crate::{
    Buffer, BufferOffset, ComputeCommandEncoder, ComputePipeline, Device, EncoderProvider, MTLSize,
    MetalKernelError,
};
use std::sync::{Arc, OnceLock};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    entry: &'static str,
    dtype: &'static str,
    out_dtype: &'static str,
    block: usize,
    arity: usize,
    strided: bool,
}

fn memo() -> &'static wax_cache::Memo<Key, Arc<ComputePipeline>> {
    static P: OnceLock<wax_cache::Memo<Key, Arc<ComputePipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

fn build_metallib(key: &Key) -> Result<Vec<u8>, MetalKernelError> {
    let cache_key = format!(
        "E|{}|{}|{}|{}|{}|{}|{}|{:?}",
        wax_kernels::elementwise::SOURCE_HASH,
        key.entry,
        key.dtype,
        key.out_dtype,
        key.block,
        key.arity,
        key.strided,
        wax_metal::TargetProfile::host()
    )
    .into_bytes();
    if let Some(bytes) = persistent_cache().and_then(|c| c.load(&cache_key)) {
        return Ok(bytes);
    }
    let one = [1i32];
    // Strided/gather kernel addresses its sources through `addr`. `inp` / `lhs/rhs` are kept
    // for consistency / residency.
    let strides: Vec<(&str, &[i32])> = match (key.arity, key.strided) {
        (1, false) => vec![("inp", &one), ("out", &one)],
        (2, false) => vec![("lhs", &one), ("rhs", &one), ("out", &one)],
        (2, true) => vec![
            ("lhs", &one),
            ("rhs", &one),
            ("addr", &one),
            ("meta", &[1, 0]),
            ("out", &one),
        ],
        _ => vec![
            ("inp", &one),
            ("addr", &one),
            ("meta", &[1, 0]),
            ("out", &one),
        ],
    };
    let module = wax_frontend::KernelCompiler::new(
        wax_kernels::elementwise::module_ast,
        wax_kernels::elementwise::MODULE_NAME,
        key.entry,
    )
    .generics(vec![key.dtype.to_string(), key.block.to_string()])
    .strides(&strides)
    .compile()
    .map_err(|e| MetalKernelError::LoadLibraryError(format!("{} compile: {e:?}", key.entry)))?
    .to_wax_module(key.entry)
    .map_err(|e| MetalKernelError::LoadLibraryError(format!("{} module: {e}", key.entry)))?;
    let mut module = module;
    let lowered = wax_metal::lower_to_metallib(&mut module)
        .map_err(|e| MetalKernelError::LoadLibraryError(format!("{} lower: {e:?}", key.entry)))?;
    if let Some(c) = persistent_cache() {
        c.store(&cache_key, &lowered.metallib);
    }
    Ok(lowered.metallib)
}

fn pipeline(device: &Device, key: &Key) -> Result<Arc<ComputePipeline>, MetalKernelError> {
    memo().get_or_build(key, || {
        let metallib = build_metallib(key)?;
        crate::kernel::load_pipeline_from_metallib_with_constants(device, &metallib, key.entry, &[])
            .map(Arc::new)
    })
}

/// Elements processed per threadgroup.
/// Snap to predetermined grid [32, 64, ..., 1024] to cap module cache growth.
fn block(length: usize) -> usize {
    length.clamp(32, 1024).next_power_of_two()
}

/// Encode `out[i] = op(inp[i])` for `length` contiguous elements.
pub fn call_wax_unary(
    device: &Device,
    ep: impl EncoderProvider,
    entry: &'static str,
    dtype: &'static str,
    length: usize,
    input: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let block = block(length);
    let pipeline = pipeline(
        device,
        &Key {
            entry,
            dtype,
            out_dtype: dtype,
            block,
            arity: 1,
            strided: false,
        },
    )?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&input));
    set_param(encoder, 1, Output::new(output));
    encoder.dispatch_threads(
        MTLSize {
            width: length,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: block,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Encode `out[i] = op(lhs[i], rhs[i])` for `length` contiguous elements.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_binary(
    device: &Device,
    ep: impl EncoderProvider,
    entry: &'static str,
    dtype: &'static str,
    out_dtype: &'static str,
    length: usize,
    lhs: BufferOffset,
    rhs: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let block = block(length);
    let pipeline = pipeline(
        device,
        &Key {
            entry,
            dtype,
            out_dtype,
            block,
            arity: 2,
            strided: false,
        },
    )?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&lhs));
    set_param(encoder, 1, Input::from_buffer_offset(&rhs));
    set_param(encoder, 2, Output::new(output));
    encoder.dispatch_threads(
        objc2_metal::MTLSize {
            width: length,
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

/// How to adress a single operand.
pub struct Operand<'a> {
    pub buffer: &'a Buffer,
    pub offset_in_bytes: usize,
    pub stride: &'a [usize],
}

/// Dims and per-operand strides.
///
/// Rank is runtime meta, not part of [`Key`], so costs no extra pipeline computation.
fn meta_for(dims: &[usize], ops: &[&Operand]) -> Vec<i32> {
    let n = ops.len();
    let mut d: Vec<usize> = Vec::with_capacity(dims.len());
    // Dim-major while building, since a merge rewrites one dim across every operand.
    let mut st: Vec<usize> = Vec::with_capacity(dims.len() * n);
    for (i, &e) in dims.iter().enumerate() {
        if e == 1 {
            continue;
        }
        let j = d.len();
        // Dims `j-1` and `i` are one dimension if outer strides equal inner stride times extent.
        if j > 0 && (0..n).all(|k| st[(j - 1) * n + k] == ops[k].stride[i] * e) {
            d[j - 1] *= e;
            for k in 0..n {
                st[(j - 1) * n + k] = ops[k].stride[i];
            }
        } else {
            d.push(e);
            st.extend((0..n).map(|k| ops[k].stride[i]));
        }
    }
    if d.is_empty() {
        d.push(1);
        st.extend(std::iter::repeat_n(0usize, n));
    }
    let mut m = Vec::with_capacity(1 + d.len() * (1 + n));
    m.push(d.len() as i32);
    m.extend(d.iter().map(|&e| e as i32));
    for k in 0..n {
        m.extend((0..d.len()).map(|j| st[j * n + k] as i32));
    }
    m
}

/// Encode strided elementwise op over `dims`, writing contiguous output.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_elementwise_strided(
    device: &Device,
    ep: impl EncoderProvider,
    entry: &'static str,
    dtype: &'static str,
    out_dtype: &'static str,
    dims: &[usize],
    inputs: &[&Operand],
    output: &Buffer,
    output_offset_in_bytes: usize,
) -> Result<(), MetalKernelError> {
    let length: usize = dims.iter().product();
    let block = block(length);
    let pipeline = pipeline(
        device,
        &Key {
            entry,
            dtype,
            out_dtype,
            block,
            arity: inputs.len(),
            strided: true,
        },
    )?;
    let meta = meta_for(dims, inputs);
    let addrs: Vec<u64> = inputs
        .iter()
        .map(|o| o.buffer.gpu_address() + o.offset_in_bytes as u64)
        .collect();

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    for (i, o) in inputs.iter().enumerate() {
        set_param(encoder, i, Input::with_offset(o.buffer, o.offset_in_bytes));
    }
    let n = inputs.len();
    encoder.set_bytes_directly(n, addrs.len() * 8, addrs.as_ptr() as *const _);
    encoder.set_bytes_directly(n + 1, meta.len() * 4, meta.as_ptr() as *const _);
    set_param(
        encoder,
        n + 2,
        Output::with_offset(output, output_offset_in_bytes),
    );
    encoder.dispatch_threads(
        objc2_metal::MTLSize {
            width: length,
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

/// The strided twin of `entry`, if present.
pub fn strided_name(entry: &str) -> Option<&'static str> {
    STRIDED.iter().find(|(c, _)| *c == entry).map(|(_, s)| *s)
}

macro_rules! strided_of {
    ($e:ident) => {
        concat!(stringify!($e), "_s")
    };
}

macro_rules! strided {
    ($($e:ident),+ $(,)?) => {
        const STRIDED: &[(&str, &str)] = &[$((stringify!($e), strided_of!($e))),+];
    };
}

strided!(
    uabs, uceil, ucopy, ucos, uerf, uexp, ufloor, ugelu, ugelu_erf, ulog, uneg, urecip, urelu,
    uround, usign, usilu, usin, usqr, usqrt, utanh, badd, bdiv, bmax, bmin, bmul, bsub, eq, ge, gt,
    le, lt, ne,
);

pub const COPY_STRIDED_ENTRY: &str = strided_of!(ucopy);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_name_works_as_expected() {
        for (base, twin) in STRIDED {
            assert_eq!(*twin, format!("{base}_s"), "{base}");
        }
        for (base, twin) in STRIDED {
            assert_eq!(strided_name(base), Some(*twin));
        }
    }
}
