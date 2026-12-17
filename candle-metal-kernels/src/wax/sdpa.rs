//! Scaled dot product attention through wax.

use super::dispatch::{bind_scalars, build, View, WaxPipeline};
use crate::metal::{Buffer, ComputeCommandEncoder, Device};
use crate::utils::{set_param, Input, Output};
use crate::{BufferOffset, EncoderProvider, MetalKernelError};
use std::sync::{Arc, OnceLock};

pub fn supported(head_dim: usize) -> bool {
    wax_kernels::sdpa::chunks_for(head_dim).is_some()
}

/// KV length threshold for when to switch to split-KV.
pub fn two_pass_threshold(b: usize, n_head: usize) -> usize {
    match (b * n_head).max(1) {
        0..=15 => 768,
        16..=23 => 1024,
        24..=31 => 4096,
        _ => 16384,
    }
}

/// Splits for split-KV sdpa.
fn splits(grid: usize, blocks: usize, cap: usize) -> usize {
    wax_kernels::sdpa::SPLITS
        .div_ceil(grid.max(1))
        .clamp(1, cap.min(blocks.max(1)))
}

/// Amount of rows to use during merge.
fn merge_rows(splits: usize, c: usize) -> usize {
    let cap = wax_kernels::sdpa::SPLITS;
    let mut r = splits.max(c).max(1).next_power_of_two();
    while r * c <= 32 && r < cap {
        r *= 2;
    }
    r.clamp(1, cap)
}

/// Wether or not to use split-KV sdpa, or `None` if shape is unsupported.
pub fn prefers_two_pass(head_dim: usize, b: usize, n_head: usize, k_seq: usize) -> Option<bool> {
    if !super::dispatch::wax_on("sdpa") || !supported(head_dim) || !two_pass_supported(head_dim) {
        return None;
    }
    Some(k_seq >= two_pass_threshold(b, n_head))
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    dtype: &'static str,
    d: usize,
    c: i32,
    cap: bool,
    ent: &'static str,
}

fn memo() -> &'static wax_cache::Memo<Key, Arc<WaxPipeline>> {
    static P: OnceLock<wax_cache::Memo<Key, Arc<WaxPipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

fn pipeline(device: &Device, key: &Key) -> Result<Arc<WaxPipeline>, MetalKernelError> {
    memo().get_or_build(key, || {
        let entry = key.ent;
        let disk = format!(
            "SD|{}|{}|{}|{}|{}|{}|{:?}",
            wax_kernels::sdpa::SOURCE_HASH,
            key.dtype,
            key.d,
            key.c,
            key.cap,
            key.ent,
            wax_metal::TargetProfile::host()
        )
        .into_bytes();
        let d = key.d as i32;
        let c = key.c;
        let dtype = key.dtype;
        let cap = i32::from(key.cap);
        build(device, &disk, entry, move || {
            wax_frontend::KernelCompiler::new(
                wax_kernels::sdpa::module_ast,
                wax_kernels::sdpa::MODULE_NAME,
                entry,
            )
            .generics(vec![dtype.to_string(), c.to_string(), cap.to_string()])
            .strides(&[
                ("q", &[d, 0, 32, 1]),
                ("k", &[-1, d, 32, 1]),
                ("v", &[-1, d, 32, 1]),
                ("meta", &[1, 0]),
                ("scale", &[1, 0]),
                ("out", &[d, 32, 1]),
            ])
            .compile()
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("sdpa compile: {e:?}")))?
            .to_wax_module(entry)
            .map_err(|e| MetalKernelError::LoadLibraryError(format!("sdpa module: {e}")))
        })
    })
}

/// `q` is `[b, d]` (b = batch * q_heads). `k`/`v` is `[kv_heads, n, d]`. Writes `[b, d]`.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_sdpa_vector(
    device: &Device,
    ep: impl EncoderProvider,
    dtype: &'static str,
    d: usize,
    b: usize,
    n: usize,
    gqa_factor: usize,
    k_head_stride: usize,
    v_head_stride: usize,
    q: BufferOffset,
    k: BufferOffset,
    v: BufferOffset,
    output: &Buffer,
    scale: f32,
    softcapping: f32,
) -> Result<(), MetalKernelError> {
    // `softcapping == 1` -> no softcap.
    // Candle has already included `1/cap` in `scale`.
    let cap = softcapping != 1.0;
    let c = wax_kernels::sdpa::chunks_for(d)
        .ok_or_else(|| MetalKernelError::LoadLibraryError(format!("wax sdpa: head dim {d}")))?;
    let ent = wax_kernels::sdpa::ENTRY;
    let built = pipeline(
        device,
        &Key {
            dtype,
            d,
            c,
            cap,
            ent,
        },
    )?;
    let meta: [i32; 2] = [n as i32, gqa_factor as i32];
    let sc: [f32; 2] = [scale, softcapping];

    let kv_heads = if gqa_factor == 0 { b } else { b / gqa_factor };
    let chunks = c as usize;
    let qs = [b, 32, chunks, 32];
    let qst = [d, 0, 32, 1];
    let os = [b, chunks, 32];
    let ost = [d, 32, 1];
    let ks = [kv_heads, n, chunks, 32];
    let kst = [k_head_stride, d, 32, 1];
    let vst = [v_head_stride, d, 32, 1];
    let ms = [2, 32];
    let mst = [1, 0];
    let ss = [2, 32];
    let sst = [1, 0];
    let views = [
        View {
            shape: &qs,
            stride: &qst,
        },
        View {
            shape: &ks,
            stride: &kst,
        },
        View {
            shape: &ks,
            stride: &vst,
        },
        View {
            shape: &ms,
            stride: &mst,
        },
        View {
            shape: &ss,
            stride: &sst,
        },
        View {
            shape: &os,
            stride: &ost,
        },
    ];

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&built.pipeline);
    set_param(encoder, 0, Input::from_buffer_offset(&q));
    set_param(encoder, 1, Input::from_buffer_offset(&k));
    set_param(encoder, 2, Input::from_buffer_offset(&v));
    encoder.set_bytes(3, &meta);
    encoder.set_bytes(4, &sc);
    set_param(encoder, 5, Output::new(output));
    bind_scalars(encoder, 6, &built.scalars, &views)?;
    encoder.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: b,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 1024,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key2 {
    dtype: &'static str,
    d: usize,
    cap: bool,
    pass2: bool,
    r: usize,
}

fn memo2() -> &'static wax_cache::Memo<Key2, Arc<WaxPipeline>> {
    static P: OnceLock<wax_cache::Memo<Key2, Arc<WaxPipeline>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

/// Whether the split-KV path serves this head dim.
pub fn two_pass_supported(head_dim: usize) -> bool {
    wax_kernels::sdpa::two_pass_supported(head_dim)
}

fn built2(device: &Device, key: &Key2) -> Result<Arc<WaxPipeline>, MetalKernelError> {
    memo2().get_or_build(key, || {
        if !wax_kernels::sdpa::two_pass_supported(key.d) {
            return Err(MetalKernelError::LoadLibraryError(format!(
                "wax sdpa 2pass: head dim {}",
                key.d
            )));
        }
        let entry = if key.pass2 {
            wax_kernels::sdpa::ENTRY_2PASS_2
        } else {
            wax_kernels::sdpa::ENTRY_2PASS_1
        };
        let disk = format!(
            "S2|{}|{}|{}|{}|{}|{}|{:?}",
            wax_kernels::sdpa::SOURCE_HASH,
            entry,
            key.dtype,
            key.d,
            key.r,
            key.cap,
            wax_metal::TargetProfile::host()
        )
        .into_bytes();
        let d = key.d as i32;
        let c = d / 32;
        let r = key.r as i32;
        let dtype = key.dtype;
        let pass2 = key.pass2;
        let cap = i32::from(key.cap);
        build(device, &disk, entry, move || {
            let kc = wax_frontend::KernelCompiler::new(
                wax_kernels::sdpa::module_ast,
                wax_kernels::sdpa::MODULE_NAME,
                entry,
            )
            .generics(if pass2 {
                vec![dtype.to_string(), c.to_string(), r.to_string()]
            } else {
                vec![
                    dtype.to_string(),
                    c.to_string(),
                    r.to_string(),
                    cap.to_string(),
                ]
            });
            let kc = if pass2 {
                kc.strides(&[
                    ("meta", &[1, 0]),
                    ("partials", &[d, 32, 1]),
                    ("sums", &[1, 0]),
                    ("maxs", &[1, 0]),
                    ("out", &[d, 32, 1]),
                ])
            } else {
                kc.strides(&[
                    ("q", &[d, 0, 32, 1]),
                    ("k", &[-1, d, 32, 1]),
                    ("v", &[-1, d, 32, 1]),
                    ("meta", &[1, 0]),
                    ("scale", &[1, 0]),
                    ("partials", &[d, 32, 1]),
                    ("sums", &[r, 1]),
                    ("maxs", &[r, 1]),
                ])
            };
            kc.compile()
                .map_err(|e| MetalKernelError::LoadLibraryError(format!("sdpa2 compile: {e:?}")))?
                .to_wax_module(entry)
                .map_err(|e| MetalKernelError::LoadLibraryError(format!("sdpa2 module: {e}")))
        })
    })
}

/// Split-KV sdpa. Each threadgroup reduces its part of the kv range, then one threadgroup per query
/// merges the results.
#[allow(clippy::too_many_arguments)]
pub fn call_wax_sdpa_2pass(
    device: &Device,
    ep: impl EncoderProvider,
    dtype: &'static str,
    d: usize,
    b: usize,
    n: usize,
    gqa_factor: usize,
    k_head_stride: usize,
    v_head_stride: usize,
    q: BufferOffset,
    k: BufferOffset,
    v: BufferOffset,
    partials: &Buffer,
    sums: &Buffer,
    maxs: &Buffer,
    output: &Buffer,
    scale: f32,
    softcapping: f32,
) -> Result<(), MetalKernelError> {
    let cap = softcapping != 1.0;
    let blocks = n.div_ceil(32);
    let splits = splits(b, blocks, wax_kernels::sdpa::SPLITS);
    let meta: [i32; 3] = [n as i32, gqa_factor as i32, splits as i32];
    let sc: [f32; 2] = [scale, softcapping];
    let kv_heads = if gqa_factor == 0 { b } else { b / gqa_factor };
    let c = d / 32;
    let r = merge_rows(splits, c);
    let qs = [b, 32, c, 32];
    let qst = [d, 0, 32, 1];
    let os = [b, c, 32];
    let ost = [d, 32, 1];
    let ks = [kv_heads, n, c, 32];
    let kst = [k_head_stride, d, 32, 1];
    let vst = [v_head_stride, d, 32, 1];
    let ms = [3usize, 32];
    let mst = [1usize, 0];
    let p2s = [b * r, c, 32];
    let p2st = [d, 32, 1];
    let ss = [b, r];
    let sst = [r, 1];
    let ss2 = [b * r, 32];
    let sst2 = [1usize, 0];

    {
        let built = built2(
            device,
            &Key2 {
                dtype,
                d,
                cap,
                pass2: false,
                r,
            },
        )?;
        let p1s = [b * r, c, 32];
        let p1st = [d, 32, 1];
        let views = [
            View {
                shape: &qs,
                stride: &qst,
            },
            View {
                shape: &ks,
                stride: &kst,
            },
            View {
                shape: &ks,
                stride: &vst,
            },
            View {
                shape: &ms,
                stride: &mst,
            },
            View {
                shape: &ms,
                stride: &mst,
            },
            View {
                shape: &p1s,
                stride: &p1st,
            },
            View {
                shape: &ss,
                stride: &sst,
            },
            View {
                shape: &ss,
                stride: &sst,
            },
        ];
        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&built.pipeline);
        set_param(encoder, 0, Input::from_buffer_offset(&q));
        set_param(encoder, 1, Input::from_buffer_offset(&k));
        set_param(encoder, 2, Input::from_buffer_offset(&v));
        encoder.set_bytes(3, &meta);
        encoder.set_bytes(4, &sc);
        set_param(encoder, 5, Output::new(partials));
        set_param(encoder, 6, Output::new(sums));
        set_param(encoder, 7, Output::new(maxs));
        bind_scalars(encoder, 8, &built.scalars, &views)?;
        encoder.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: b,
                height: splits,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 1024,
                height: 1,
                depth: 1,
            },
        );
    }
    {
        let built = built2(
            device,
            &Key2 {
                dtype,
                d,
                cap,
                pass2: true,
                r,
            },
        )?;
        let views = [
            View {
                shape: &ms,
                stride: &mst,
            },
            View {
                shape: &p2s,
                stride: &p2st,
            },
            View {
                shape: &ss2,
                stride: &sst2,
            },
            View {
                shape: &ss2,
                stride: &sst2,
            },
            View {
                shape: &os,
                stride: &ost,
            },
        ];
        let encoder = ep.encoder();
        let encoder: &ComputeCommandEncoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&built.pipeline);
        encoder.set_bytes(0, &meta);
        set_param(encoder, 1, Input::new(partials));
        set_param(encoder, 2, Input::new(sums));
        set_param(encoder, 3, Input::new(maxs));
        set_param(encoder, 4, Output::new(output));
        bind_scalars(encoder, 5, &built.scalars, &views)?;
        encoder.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: b,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: built.threads.unwrap_or(1024),
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}
