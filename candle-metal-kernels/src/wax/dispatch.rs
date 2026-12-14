//! Shared build/cache/dispatch for wax kernels on metal.

use super::cache::persistent_cache;
use crate::metal::{ComputeCommandEncoder, ComputePipeline, Device};
use crate::MetalKernelError;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use wax_metal::lower::{PromotedScalar, ScalarRole};

/// Bumped whenever the blob layout below changes.
const FORMAT: u32 = 0x7761_7866;

pub struct WaxPipeline {
    pub pipeline: ComputePipeline,
    pub scalars: Vec<PromotedScalar>,
    /// Threads the lowering chose for one threadgroup.
    pub threads: Option<usize>,
}

// TODO: Should encoding/decoding (threads, promoted scalars, metallib) be moved to `wax-metal`?
fn encode(threads: Option<usize>, scalars: &[PromotedScalar], metallib: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(metallib.len() + 20 + scalars.len() * 9);
    v.extend_from_slice(&FORMAT.to_le_bytes());
    v.extend_from_slice(&(threads.unwrap_or(0) as u32).to_le_bytes());
    v.extend_from_slice(&(scalars.len() as u32).to_le_bytes());
    for s in scalars {
        v.extend_from_slice(&(s.param as u32).to_le_bytes());
        v.extend_from_slice(&(s.dim as u32).to_le_bytes());
        v.push(match s.role {
            ScalarRole::Extent => 0,
            ScalarRole::Stride => 1,
            ScalarRole::ViewExtent => 2,
        });
        let sym = s.symbol.as_deref().unwrap_or("");
        v.extend_from_slice(&(sym.len() as u32).to_le_bytes());
        v.extend_from_slice(sym.as_bytes());
    }
    v.extend_from_slice(metallib);
    v
}

fn decode(bytes: &[u8]) -> Option<(Option<usize>, Vec<PromotedScalar>, &[u8])> {
    let fmt = u32::from_le_bytes(bytes.get(0..4)?.try_into().ok()?);
    if fmt != FORMAT {
        return None;
    }
    let threads = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let n = u32::from_le_bytes(bytes.get(8..12)?.try_into().ok()?) as usize;
    let mut scalars = Vec::with_capacity(n);
    let mut at = 12;
    for _ in 0..n {
        let param = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
        let dim = u32::from_le_bytes(bytes.get(at + 4..at + 8)?.try_into().ok()?) as usize;
        let role = match bytes.get(at + 8)? {
            0 => ScalarRole::Extent,
            1 => ScalarRole::Stride,
            2 => ScalarRole::ViewExtent,
            _ => return None,
        };
        let n_sym = u32::from_le_bytes(bytes.get(at + 9..at + 13)?.try_into().ok()?) as usize;
        let sym = std::str::from_utf8(bytes.get(at + 13..at + 13 + n_sym)?).ok()?;
        scalars.push(PromotedScalar {
            param,
            dim,
            role,
            symbol: (!sym.is_empty()).then(|| sym.to_string()),
        });
        at += 13 + n_sym;
    }
    Some(((threads > 0).then_some(threads), scalars, bytes.get(at..)?))
}

/// Build (or load) a kernel, caching the metallib and the promoted scalar ABI.
pub fn build<F>(
    device: &Device,
    disk_key: &[u8],
    entry: &str,
    make_module: F,
) -> Result<Arc<WaxPipeline>, MetalKernelError>
where
    F: FnOnce() -> Result<wax_ir::Module, MetalKernelError>,
{
    let cached = persistent_cache()
        .and_then(|c| c.load(disk_key))
        .and_then(|b| decode(&b).map(|(t, s, m)| (t, s, m.to_vec())));
    let (threads, scalars, metallib) = match cached {
        Some(hit) => hit,
        None => {
            let mut module = make_module()?;
            let scalars = wax_metal::lower::promoted_scalars(&module);
            let lowered = wax_metal::lower_to_metallib(&mut module)
                .map_err(|e| MetalKernelError::LoadLibraryError(format!("{entry} lower: {e:?}")))?;
            let threads = lowered.entry_threads(0);
            if let Some(c) = persistent_cache() {
                c.store(disk_key, &encode(threads, &scalars, &lowered.metallib));
            }
            (threads, scalars, lowered.metallib)
        }
    };
    let pipeline =
        crate::kernel::load_pipeline_from_metallib_with_constants(device, &metallib, entry, &[])?;
    Ok(Arc::new(WaxPipeline {
        pipeline,
        scalars,
        threads,
    }))
}

/// A tensor shape as wax kernels see it, which is not always how candle stores it.
pub struct View<'a> {
    pub shape: &'a [usize],
    pub stride: &'a [usize],
}

/// Bind promoted scalars after `buffer_offset`.
pub fn bind_scalars(
    encoder: &ComputeCommandEncoder,
    buffer_offset: usize,
    scalars: &[PromotedScalar],
    views: &[View],
) -> Result<(), MetalKernelError> {
    for (i, s) in scalars.iter().enumerate() {
        let v = views.get(s.param).ok_or_else(|| {
            MetalKernelError::LoadLibraryError(format!("promoted scalar names param {}", s.param))
        })?;
        let value = match s.role {
            ScalarRole::Extent => v.shape.get(s.dim).copied(),
            ScalarRole::Stride => v.stride.get(s.dim).copied(),
            // Only a realisation that builds its own views emit `ViewExtent`.
            // Fail loudly rather than bind incorrectly.
            other => {
                return Err(MetalKernelError::LoadLibraryError(format!(
                    "promoted scalar role {other:?} has no meaning here"
                )))
            }
        };
        let value = value.ok_or_else(|| {
            MetalKernelError::LoadLibraryError(format!(
                "promoted scalar names dim {} of a rank-{} view",
                s.dim,
                v.shape.len()
            ))
        })? as i32;
        encoder.set_bytes(buffer_offset + i, &value);
    }
    Ok(())
}

/// Get skip mask bit for the provided name, if any.
// TODO: Use bitflags to make this properly structured.
pub fn skip_bit(name: &str) -> usize {
    match name {
        "unary" => 1,
        "binary" => 1 << 1,
        "copy2d" => 1 << 2,
        "gemm" => 1 << 3,
        "rms_norm" => 1 << 4,
        "rope" => 1 << 5,
        "sdpa" => 1 << 6,
        _ => 0,
    }
}

/// 0 means no override.
static SKIP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// In process override of skip mask. Useful for A/B testing.
pub fn set_skip(mask: Option<usize>) {
    SKIP_OVERRIDE.store(
        match mask {
            None => 0,
            Some(m) => m,
        },
        Ordering::Relaxed,
    );
}

const WAX_SKIP: &'static str = "WAX_SKIP";

fn get_wax_skip_list() -> Vec<String> {
    std::env::var(WAX_SKIP)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Wether wax kernel with provided name be skipped. `WAX_SKIP=unary,rms_norm`.
// TODO: Move all this to `wax-kernels`?
pub fn wax_on(name: &str) -> bool {
    static SKIP: OnceLock<Vec<String>> = OnceLock::new();
    let over = SKIP_OVERRIDE.load(Ordering::Relaxed);
    if over > 0 {
        return skip_bit(name) & over == 0;
    }
    let skip = SKIP.get_or_init(get_wax_skip_list);
    !skip.iter().any(|s| s == name)
}
