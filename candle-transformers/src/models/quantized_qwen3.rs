//! Qwen3 implementation with quantization support.
//!
//! Based on the Qwen3 architecture and implemented with quantized weights
//! for reduced memory usage and faster inference on compatible hardware.
//!
//! References:
//! - [Qwen3 Models](https://huggingface.co/Qwen/Qwen3-0.6B) (architecture based on official implementations)
//!
use super::with_tracing::QMatMul;
use crate::{
    quantized_nn::{cat_quantized_weights, RmsNorm},
    utils::repeat_kv,
};
use candle::quantized::{gguf_file, QTensor};
use candle::{DType, Device, Result, Storage, Tensor};
use candle_nn::attention::cpu_flash::causal::causal_decode_f32_interleaved;
use candle_nn::attention::{flash_attn, AttnMask};
use candle_nn::kv_cache::{InterleavedKvCache, PreallocKvCache, RawInterleavedKvCache};
use candle_nn::{Activation, Embedding, Module};
use std::io::{Read, Seek};
use std::sync::Arc;

/// Maximum number of cached positions in the GPU (pre-allocated) KV
/// cache; decode fails with a clear error past this limit.
pub const MAX_KV_CACHE_LEN: usize = 8192;
pub struct Gguf<R: Read + Seek> {
    ct: gguf_file::Content,
    reader: R,
    device: Device,
}

impl<R: Read + Seek> Gguf<R> {
    pub fn new(ct: gguf_file::Content, reader: R, device: Device) -> Self {
        Self { ct, reader, device }
    }

    pub fn qmatmul(&mut self, name: &str) -> Result<QMatMul> {
        let ws = self.ct.tensor(&mut self.reader, name, &self.device)?;
        QMatMul::from_weights(ws.into())
    }

    pub fn rms_norm(&mut self, name: &str, eps: f64) -> Result<RmsNorm> {
        let ws = self.ct.tensor(&mut self.reader, name, &self.device)?;
        RmsNorm::from_qtensor(ws, eps)
    }

    pub fn metadata(&self) -> &std::collections::HashMap<String, gguf_file::Value> {
        &self.ct.metadata
    }

    pub fn tensor(&mut self, name: &str) -> Result<QTensor> {
        self.ct.tensor(&mut self.reader, name, &self.device)
    }
}

/// The Q/K/V projections: either one fused matmul over the concatenated
/// weight rows (one dispatch per token instead of three) or three
/// separate matmuls when the weights cannot be fused at load time.
#[derive(Debug, Clone)]
enum QkvProj {
    Fused(QMatMul),
    Separate(QMatMul, QMatMul, QMatMul),
}

impl QkvProj {
    fn forward(&self, x: &Tensor, q_dim: usize, kv_dim: usize) -> Result<(Tensor, Tensor, Tensor)> {
        match self {
            Self::Fused(w) => {
                let out = w.forward(x)?;
                // The fused output's rows are strided (stride q+2kv); make
                // each projection's view contiguous so downstream
                // elementwise kernels see dense layouts (no-op at decode,
                // one small copy at prefill).
                Ok((
                    out.narrow(2, 0, q_dim)?.contiguous()?,
                    out.narrow(2, q_dim, kv_dim)?.contiguous()?,
                    out.narrow(2, q_dim + kv_dim, kv_dim)?.contiguous()?,
                ))
            }
            Self::Separate(q, k, v) => Ok((q.forward(x)?, k.forward(x)?, v.forward(x)?)),
        }
    }
}

/// The MLP gate/up projections: either one fused matmul over the
/// concatenated weight rows (one dispatch per token instead of two) or
/// two separate matmuls.
#[derive(Debug, Clone)]
enum GateUpProj {
    Fused(QMatMul, usize),
    Separate(QMatMul, QMatMul),
}

impl GateUpProj {
    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Fused(w, inter) => {
                let out = w.forward(x)?;
                // Make the strided narrow views contiguous so elementwise
                // kernels see dense layouts.
                Ok((
                    out.narrow(2, 0, *inter)?.contiguous()?,
                    out.narrow(2, *inter, *inter)?.contiguous()?,
                ))
            }
            Self::Separate(gate, up) => Ok((gate.forward(x)?, up.forward(x)?)),
        }
    }

    /// Gate/up projection with the SiLU activation and elementwise product
    /// fused into the projection where supported: `silu(gate) * up`.
    fn forward_silu_mul(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Fused(w, inter) => w.forward_gate_up_silu(x, *inter),
            Self::Separate(gate, up) => {
                let gate = gate.forward(x)?.apply(&Activation::Silu)?;
                gate.mul(&up.forward(x)?)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct MlpWeights {
    gate_up_proj: GateUpProj,
    down_proj: QMatMul,
    act_fn: Activation,
    span: tracing::Span,
}

impl MlpWeights {
    fn new<R: Read + Seek>(gg: &mut Gguf<R>, prefix: &str) -> Result<Self> {
        let gate_up_proj = match cat_quantized_weights(
            &gg.ct,
            &mut gg.reader,
            &[
                format!("{prefix}.ffn_gate.weight"),
                format!("{prefix}.ffn_up.weight"),
            ],
            &gg.device,
        )? {
            Some((w, ns)) => {
                if ns.len() != 2 || ns[0] != ns[1] {
                    candle::bail!("ffn gate/up weights {:?} have mismatched dims", ns);
                }
                GateUpProj::Fused(QMatMul::from_weights(w.into())?, ns[0])
            }
            None => GateUpProj::Separate(
                gg.qmatmul(&format!("{prefix}.ffn_gate.weight"))?,
                gg.qmatmul(&format!("{prefix}.ffn_up.weight"))?,
            ),
        };
        let down_proj = gg.qmatmul(&format!("{prefix}.ffn_down.weight"))?;
        let act_fn = Activation::Silu;
        let span = tracing::span!(tracing::Level::TRACE, "mlp");
        Ok(Self {
            gate_up_proj,
            down_proj,
            act_fn,
            span,
        })
    }
}

impl Module for MlpWeights {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        let gated = if matches!(self.act_fn, Activation::Silu) {
            self.gate_up_proj.forward_silu_mul(x)?
        } else {
            let (gate, up) = self.gate_up_proj.forward(x)?;
            let gate = gate.apply(&self.act_fn)?;
            (gate * up)?
        };
        self.down_proj.forward(&gated)
    }
}

#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
    /// Pre-extracted flat f32 cos/sin for fused decode (zero allocation)
    cos_f32: Vec<f32>,
    sin_f32: Vec<f32>,
    /// Device-resident f32 cos/sin tables used by the fused decode kernel
    /// (Vulkan only; avoids per-token dtype conversions when the model tables
    /// are f16).
    cos_f32_dev: Option<Tensor>,
    sin_f32_dev: Option<Tensor>,
    half_d: usize,
}

impl RotaryEmbedding {
    pub fn new(
        dtype: DType,
        head_dim: usize,
        max_position_embeddings: usize,
        rope_theta: f64,
        dev: &Device,
    ) -> Result<Self> {
        let dim = head_dim;
        let max_seq_len = max_position_embeddings;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let sin_t = freqs.sin()?;
        let cos_t = freqs.cos()?;
        let cos_f32 = cos_t
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let sin_f32 = sin_t
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let half_d = dim / 2;
        let (cos_f32_dev, sin_f32_dev) = if dev.is_vulkan() {
            (
                Some(Tensor::from_vec(
                    cos_f32.clone(),
                    (max_seq_len, half_d),
                    dev,
                )?),
                Some(Tensor::from_vec(
                    sin_f32.clone(),
                    (max_seq_len, half_d),
                    dev,
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            sin: sin_t,
            cos: cos_t,
            cos_f32,
            sin_f32,
            cos_f32_dev,
            sin_f32_dev,
            half_d,
        })
    }

    /// Apply RoPE (q, k shape: B x H x L x D)
    pub fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, _, seq_len, _) = q.dims4()?;
        let cos = self.cos.narrow(0, offset, seq_len)?.to_dtype(q.dtype())?;
        let sin = self.sin.narrow(0, offset, seq_len)?.to_dtype(q.dtype())?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }

    /// Zero-allocation cos/sin slices for a single position.
    #[inline]
    pub fn cos_sin_at(&self, pos: usize) -> (&[f32], &[f32]) {
        let start = pos * self.half_d;
        let end = start + self.half_d;
        (&self.cos_f32[start..end], &self.sin_f32[start..end])
    }
}

#[derive(Debug, Clone)]
struct AttentionWeights {
    qkv_proj: QkvProj,
    o_proj: QMatMul,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    kv_cache: Option<PreallocKvCache>,
    interleaved_cache: Option<InterleavedKvCache>,
    raw_cache: Option<RawInterleavedKvCache>,
    span_attn: tracing::Span,
}

impl AttentionWeights {
    #[allow(clippy::too_many_arguments)]
    fn new<R: Read + Seek>(
        gg: &mut Gguf<R>,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
        rotary_emb: Arc<RotaryEmbedding>,
        device: &Device,
        prefix: &str,
    ) -> Result<Self> {
        let num_kv_groups = num_heads / num_kv_heads;
        let hidden_size = num_heads * head_dim;

        // Fused qkv: one weight matrix -> one matmul per token (fewer
        // dispatches); falls back to three separate matmuls when the
        // weights cannot be concatenated.
        let qkv_proj = match cat_quantized_weights(
            &gg.ct,
            &mut gg.reader,
            &[
                format!("{prefix}.attn_q.weight"),
                format!("{prefix}.attn_k.weight"),
                format!("{prefix}.attn_v.weight"),
            ],
            &gg.device,
        )? {
            Some((w, ns)) => {
                let kv_dim = num_kv_heads * head_dim;
                if ns != vec![hidden_size, kv_dim, kv_dim] {
                    candle::bail!(
                        "attn qkv weights {:?} do not match the expected dims ({}, {}, {})",
                        ns,
                        hidden_size,
                        kv_dim,
                        kv_dim
                    );
                }
                QkvProj::Fused(QMatMul::from_weights(w.into())?)
            }
            None => QkvProj::Separate(
                gg.qmatmul(&format!("{prefix}.attn_q.weight"))?,
                gg.qmatmul(&format!("{prefix}.attn_k.weight"))?,
                gg.qmatmul(&format!("{prefix}.attn_v.weight"))?,
            ),
        };
        let o_proj = gg.qmatmul(&format!("{prefix}.attn_output.weight"))?;

        let q_norm = gg.rms_norm(&format!("{prefix}.attn_q_norm.weight"), rms_norm_eps)?;
        let k_norm = gg.rms_norm(&format!("{prefix}.attn_k_norm.weight"), rms_norm_eps)?;

        // CPU: interleaved + raw caches for the fused decode kernel.
        // GPU: KV cache pre-allocated for up to MAX_KV_CACHE_LEN rows;
        // decode appends one row per token in place (no per-token cat or
        // reallocation).
        let on_cpu = device.is_cpu();
        let kv_cache = if on_cpu {
            None
        } else {
            Some(PreallocKvCache::new(
                1,
                num_kv_heads,
                MAX_KV_CACHE_LEN,
                head_dim,
                // f16 on Vulkan: halves the per-token KV read bandwidth of
                // the fused decode (the kernel loads f16, accumulates in f32).
                if device.is_vulkan() {
                    DType::F16
                } else {
                    DType::F32
                },
                device,
            )?)
        };
        let interleaved_cache = if on_cpu {
            Some(InterleavedKvCache::new(head_dim))
        } else {
            None
        };
        let raw_cache = if on_cpu {
            Some(RawInterleavedKvCache::new(num_kv_heads, head_dim, 4096))
        } else {
            None
        };

        let span_attn = tracing::span!(tracing::Level::TRACE, "attn");

        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size,
            rotary_emb,
            kv_cache,
            interleaved_cache,
            raw_cache,
            span_attn,
        })
    }

    /// Captured-graph variant of the fused decode attention path: full
    /// cos/sin tables and a shared preallocated attention scratch buffer; the
    /// KV row and RoPE offset come from the graph slot's GraphParams.
    #[cfg(feature = "vulkan")]
    fn forward_graph(
        &self,
        x: &Tensor,
        scratch: &Tensor,
        cos_table: &Tensor,
        sin_table: &Tensor,
    ) -> Result<Tensor> {
        let span_attn = self.span_attn.clone();
        let _enter = span_attn.enter();
        let (b, l, _) = x.dims3()?;
        let (q, k, v) =
            self.qkv_proj
                .forward(x, self.hidden_size, self.num_kv_heads * self.head_dim)?;
        if b != 1
            || l != 1
            || q.dtype() != DType::F32
            || k.dtype() != DType::F32
            || v.dtype() != DType::F32
        {
            candle::bail!("decode graph capture requires batch=1 seq=1 f32 q/k/v");
        }
        let cache = self.kv_cache.as_ref().ok_or_else(|| {
            candle::Error::Msg("decode graph capture requires a GPU KV cache".into())
        })?;
        if cache.k_tensor().dtype() != DType::F16 || cache.v_tensor().dtype() != DType::F16 {
            candle::bail!("decode graph capture requires f16 KV caches");
        }
        let q_weight = self.q_norm.weight().clone();
        let k_weight = self.k_norm.weight().clone();
        let eps = self.q_norm.eps() as f32;
        let q2 = q.reshape((self.num_heads, self.head_dim))?;
        let k2 = k.reshape((self.num_kv_heads, self.head_dim))?;
        let v2 = v.reshape((self.num_kv_heads, self.head_dim))?;
        let k_dst = cache.k_tensor().squeeze(0)?;
        let v_dst = cache.v_tensor().squeeze(0)?;
        let (q_out, _k_out) = q2.fused_qk_norm_rope_decode_graph(
            &k2, &v2, &q_weight, &k_weight, eps, cos_table, sin_table, &k_dst, &v_dst,
        )?;
        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let ctx = q_out.fused_decode_attention_graph(
            &k_dst,
            &v_dst,
            scratch,
            scale,
            self.num_kv_heads,
        )?;
        let reshaped_ctx = ctx.reshape((b, l, self.hidden_size))?;
        self.o_proj.forward(&reshaped_ctx)
    }

    /// Fused Vulkan decode path: Q/K per-head RMSNorm + RoPE and the f16 KV
    /// cache row write in one dispatch, then fused decode attention.
    /// Returns `None` when the shapes/dtypes/layouts do not match so the
    /// caller runs the unfused path.
    fn fused_decode_forward(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        offset: usize,
        b: usize,
        l: usize,
    ) -> Result<Option<Tensor>> {
        if !q.device().is_vulkan()
            || b != 1
            || l != 1
            || q.dtype() != DType::F32
            || k.dtype() != DType::F32
            || v.dtype() != DType::F32
        {
            return Ok(None);
        }
        let (cos, sin) = {
            let Some(cos_t) = self.rotary_emb.cos_f32_dev.as_ref() else {
                return Ok(None);
            };
            let Some(sin_t) = self.rotary_emb.sin_f32_dev.as_ref() else {
                return Ok(None);
            };
            if offset >= cos_t.dim(0)? {
                return Ok(None);
            }
            (cos_t.narrow(0, offset, 1)?, sin_t.narrow(0, offset, 1)?)
        };
        let q_weight = self.q_norm.weight().clone();
        let k_weight = self.k_norm.weight().clone();
        let eps = self.q_norm.eps() as f32;
        let q2 = q.reshape((self.num_heads, self.head_dim))?;
        let k2 = k.reshape((self.num_kv_heads, self.head_dim))?;
        let v2 = v.reshape((self.num_kv_heads, self.head_dim))?;
        let (q_out, k_view, v_view) = {
            let Some(cache) = self.kv_cache.as_mut() else {
                return Ok(None);
            };
            if cache.k_tensor().dtype() != DType::F16 || cache.v_tensor().dtype() != DType::F16 {
                return Ok(None);
            }
            let k_dst = cache.k_tensor().squeeze(0)?;
            let v_dst = cache.v_tensor().squeeze(0)?;
            let (q_out, _k_out) = q2.fused_qk_norm_rope_decode(
                &k2,
                &v2,
                &q_weight,
                &k_weight,
                eps,
                &cos,
                &sin,
                &k_dst,
                &v_dst,
                cache.seq_len(),
            )?;
            let (k_view, v_view) = cache.advance_prewritten(1)?;
            (q_out, k_view, v_view)
        };
        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let ctx = q_out.fused_decode_attention(
            &k_view.squeeze(0)?,
            &v_view.squeeze(0)?,
            scale,
            self.num_kv_heads,
        )?;
        let reshaped_ctx = ctx.reshape((b, l, self.hidden_size))?;
        Ok(Some(self.o_proj.forward(&reshaped_ctx)?))
    }

    fn forward(&mut self, x: &Tensor, attn_mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        let span_attn = self.span_attn.clone();
        let _enter = span_attn.enter();
        let (b, l, _) = x.dims3()?;

        // QKV projections (fused into one matmul when the weights were
        // concatenated at load time).
        let (q, k, v) =
            self.qkv_proj
                .forward(x, self.hidden_size, self.num_kv_heads * self.head_dim)?;

        if attn_mask.is_none() {
            if let Some(out) = self.fused_decode_forward(&q, &k, &v, offset, b, l)? {
                return Ok(out);
            }
        }

        let q = q
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // Per-head Q/K norms (must stay as tensor ops)
        let q_flat = q.flatten(0, 2)?;
        let k_flat = k.flatten(0, 2)?;
        let q_flat = self.q_norm.forward(&q_flat)?;
        let k_flat = self.k_norm.forward(&k_flat)?;
        let q = q_flat.reshape((b, self.num_heads, l, self.head_dim))?;
        let k = k_flat.reshape((b, self.num_kv_heads, l, self.head_dim))?;

        // RoPE
        let (q, k) = self.rotary_emb.apply(&q, &k, offset)?;

        // TODO: b > 1 needs varlen CPU flash with interleaved cache support.
        if x.device().is_cpu() && b == 1 {
            let scale = 1.0 / (self.head_dim as f32).sqrt();

            if l == 1 && b == 1 && q.dtype() == DType::F32 {
                // Fused decode: raw slices -> raw cache -> kernel.
                let q_cont = q.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (q_g, q_l) = q_cont.storage_and_layout();
                let q_data: &[f32] = match &*q_g {
                    Storage::Cpu(cpu) => &cpu.as_slice::<f32>()?[q_l.start_offset()..],
                    _ => candle::bail!("Expected CPU storage"),
                };

                let k_cont = k.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (k_g, k_l) = k_cont.storage_and_layout();
                let k_data: &[f32] = match &*k_g {
                    Storage::Cpu(cpu) => &cpu.as_slice::<f32>()?[k_l.start_offset()..],
                    _ => candle::bail!("Expected CPU storage"),
                };

                let v_cont = v.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (v_g, v_l) = v_cont.storage_and_layout();
                let v_data: &[f32] = match &*v_g {
                    Storage::Cpu(cpu) => &cpu.as_slice::<f32>()?[v_l.start_offset()..],
                    _ => candle::bail!("Expected CPU storage"),
                };

                // Write K, V into raw cache (no tensor allocation)
                let k_len = self.num_kv_heads * self.head_dim;
                let rc = self.raw_cache.as_mut().unwrap();
                rc.write_kv(&k_data[..k_len], &v_data[..k_len]);

                // Run interleaved decode kernel
                let kv_len = rc.len();
                let q_len = self.num_heads * self.head_dim;
                let ctx = causal_decode_f32_interleaved(
                    &q_data[..q_len],
                    rc.data(),
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    kv_len,
                    scale,
                )?;

                ctx.reshape((b, l, self.hidden_size))?.apply(&self.o_proj)
            } else {
                // Prefill: interleaved cache + flash_attn; also populate raw cache for decode.
                let ic = self.interleaved_cache.as_mut().unwrap();
                let kv = ic.append(&k, &v)?;

                // Populate raw cache for subsequent decode steps
                {
                    let k_cont = k.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    let v_cont = v.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                    let (kg, kl) = k_cont.storage_and_layout();
                    let k_d: &[f32] = match &*kg {
                        Storage::Cpu(cpu) => &cpu.as_slice::<f32>()?[kl.start_offset()..],
                        _ => candle::bail!("Expected CPU"),
                    };
                    let (vg, vl) = v_cont.storage_and_layout();
                    let v_d: &[f32] = match &*vg {
                        Storage::Cpu(cpu) => &cpu.as_slice::<f32>()?[vl.start_offset()..],
                        _ => candle::bail!("Expected CPU"),
                    };
                    self.raw_cache.as_mut().unwrap().write_kv_batch(k_d, v_d, l);
                }

                let kv_k = kv.narrow(2, 0, self.head_dim)?.unsqueeze(0)?;
                let kv_v = kv.narrow(2, self.head_dim, self.head_dim)?.unsqueeze(0)?;

                let q = q.transpose(1, 2)?.contiguous()?;
                let k = kv_k.contiguous()?;
                let v = kv_v.contiguous()?;

                let ctx = flash_attn::<f32>(
                    &q,
                    &k,
                    &v,
                    scale,
                    AttnMask::causal_with_offset(offset),
                    None,
                    None,
                )?;
                let ctx = ctx.transpose(1, 2)?;
                ctx.reshape((b, l, self.hidden_size))?.apply(&self.o_proj)
            }
        } else {
            // Standard matmul attention (no flash)
            let (k, v) = self.kv_cache.as_mut().unwrap().append(&k, &v)?;

            // Fused single-query decode attention (Vulkan): one kernel instead
            // of repeat_kv + matmul + softmax + matmul. GQA uses the same
            // block grouping as repeat_kv (query head h -> kv head
            // h * num_kv_heads / num_heads). Falls back to the decomposed path
            // when the shapes/dtype don't match the kernel's contract.
            if b == 1 && l == 1 && attn_mask.is_none() && q.dtype() == DType::F32 {
                let q2 = q.reshape((self.num_heads, self.head_dim))?.contiguous()?;
                // k2/v2 keep the pre-allocated cache's row stride
                // (MAX_KV_CACHE_LEN * head_dim); the kernel consumes it via
                // its kv_stride parameter.
                let k2 = k.squeeze(0)?;
                let v2 = v.squeeze(0)?;
                let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
                let ctx = q2.fused_decode_attention(&k2, &v2, scale, self.num_kv_heads)?;
                let reshaped_ctx = ctx.reshape((b, l, self.hidden_size))?;
                return self.o_proj.forward(&reshaped_ctx);
            }

            // The cache may have a different dtype than the activations;
            // convert the views back if needed.
            let k = if k.dtype() != q.dtype() {
                k.to_dtype(q.dtype())?
            } else {
                k
            };
            let v = if v.dtype() != q.dtype() {
                v.to_dtype(q.dtype())?
            } else {
                v
            };
            let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
            let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

            let scale = 1.0 / (self.head_dim as f64).sqrt();
            let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            if let Some(m) = attn_mask {
                let scores_dtype = scores.dtype();
                let mask = if m.dtype() != scores_dtype {
                    m.to_dtype(scores_dtype)?
                } else {
                    m.clone()
                };
                scores = scores.broadcast_add(&mask)?;
            }
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let ctx = probs.matmul(&v)?;
            let reshaped_ctx = ctx.transpose(1, 2)?.reshape((b, l, self.hidden_size))?;
            self.o_proj.forward(&reshaped_ctx)
        }
    }

    fn clear_kv_cache(&mut self) {
        if let Some(c) = &mut self.kv_cache {
            c.reset();
        }
        if let Some(c) = &mut self.interleaved_cache {
            c.reset();
        }
        if let Some(c) = &mut self.raw_cache {
            c.reset();
        }
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    self_attn: AttentionWeights,
    mlp: MlpWeights,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl LayerWeights {
    #[allow(clippy::too_many_arguments)]
    fn new<R: Read + Seek>(
        gg: &mut Gguf<R>,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        rms_norm_eps: f64,
        rotary: Arc<RotaryEmbedding>,
        device: &Device,
        layer_idx: usize,
    ) -> Result<Self> {
        let prefix = format!("blk.{layer_idx}");

        let ln1 = gg.rms_norm(&format!("{prefix}.attn_norm.weight"), rms_norm_eps)?;
        let ln2 = gg.rms_norm(&format!("{prefix}.ffn_norm.weight"), rms_norm_eps)?;
        let self_attn = AttentionWeights::new(
            gg,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rotary,
            device,
            &prefix,
        )?;
        let mlp = MlpWeights::new(gg, &prefix)?;
        Ok(Self {
            self_attn,
            mlp,
            ln1,
            ln2,
        })
    }

    /// Runs attention on the already-normalized input `h`, fuses the
    /// attention residual add into the post-attention RMSNorm, and returns
    /// `(residual, mlp_output)`. The MLP residual add is fused with the next
    /// RMSNorm (`ln1` of the following layer, or the final output norm) by
    /// the caller.
    fn forward_attention_and_mlp(
        &mut self,
        residual: &Tensor,
        h: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let attn = self.self_attn.forward(h, mask, offset)?;
        // Fused add + RMSNorm: one kernel instead of add + RMSNorm.
        let (residual, mlp_in) = self.ln2.fused_add_forward(residual, &attn)?;
        let mlp_out = mlp_in.apply(&self.mlp)?;
        Ok((residual, mlp_out))
    }

    fn clear_kv_cache(&mut self) {
        self.self_attn.clear_kv_cache();
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    embed_tokens: Embedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    lm_head: QMatMul,
    device: Device,
    dtype: DType,
    span: tracing::Span,
    span_output: tracing::Span,
    decode_graph: crate::models::decode_graph::DecodeGraphCache,
}

impl ModelWeights {
    pub fn from_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        let mut gg = Gguf::new(ct, reader, device.clone());
        let md_get = |s: &str| match gg.metadata().get(s) {
            None => candle::bail!("cannot find {s} in metadata"),
            Some(v) => Ok(v),
        };

        let num_attention_heads = md_get("qwen3.attention.head_count")?.to_u32()? as usize;
        let num_kv_heads = md_get("qwen3.attention.head_count_kv")?.to_u32()? as usize;
        let head_dim = md_get("qwen3.attention.key_length")?.to_u32()? as usize;
        let num_layers = md_get("qwen3.block_count")?.to_u32()? as usize;
        let hidden_size = md_get("qwen3.embedding_length")?.to_u32()? as usize;
        let max_position_embeddings = md_get("qwen3.context_length")?.to_u32()? as usize;
        let rms_norm_eps = md_get("qwen3.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("qwen3.rope.freq_base")?.to_f32()? as f64;

        let dtype = match gg.metadata().get("general.dtype") {
            Some(v) => match v.to_u32() {
                Ok(0) => DType::F32,
                Ok(1) => DType::F16,
                _ => DType::F16,
            },
            None => DType::F16,
        };

        let embed_tensor = gg.tensor("token_embd.weight")?;
        let embed_tokens = Embedding::new(embed_tensor.dequantize(device)?, hidden_size);

        let rotary = Arc::new(RotaryEmbedding::new(
            dtype,
            head_dim,
            max_position_embeddings,
            rope_freq_base,
            device,
        )?);

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(LayerWeights::new(
                &mut gg,
                num_attention_heads,
                num_kv_heads,
                head_dim,
                rms_norm_eps,
                rotary.clone(),
                device,
                i,
            )?);
        }

        let norm = gg.rms_norm("output_norm.weight", rms_norm_eps)?;
        // Load output projection tensor, falling back to tied embeddings like gemma3
        let lm_head_tensor = match gg.tensor("output.weight") {
            Ok(tensor) => tensor,
            Err(_) => gg.tensor("token_embd.weight")?,
        };
        let lm_head = QMatMul::from_weights(lm_head_tensor.into())?;
        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            device: device.clone(),
            dtype,
            span,
            span_output,
            decode_graph: Default::default(),
        })
    }

    fn forward_hidden(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let _enter = self.span.enter();
        let (_b, l) = input.dims2()?;
        let mut residual = self.embed_tokens.forward(input)?;
        // Skip mask materialization when using CPU flash attention
        let causal_mask = if l == 1 || self.device.is_cpu() {
            None
        } else {
            Some(crate::utils::build_additive_causal_mask(
                l,
                offset,
                None,
                &self.device,
                self.dtype,
            )?)
        };
        let mut pending_mlp: Option<Tensor> = None;
        for layer in &mut self.layers {
            let h = match pending_mlp.take() {
                Some(mlp_out) => {
                    // Fused MLP residual add + next-layer RMSNorm: one kernel
                    // instead of a separate add followed by RMSNorm.
                    let (new_residual, normed) =
                        layer.ln1.fused_add_forward(&residual, &mlp_out)?;
                    residual = new_residual;
                    normed
                }
                None => layer.ln1.forward(&residual)?,
            };
            let (new_residual, mlp_out) =
                layer.forward_attention_and_mlp(&residual, &h, causal_mask.as_ref(), offset)?;
            residual = new_residual;
            pending_mlp = Some(mlp_out);
        }
        let h = match pending_mlp {
            Some(mlp_out) => {
                // Fuse the last MLP residual add with the final output norm.
                let (_residual, normed) = self.norm.fused_add_forward(&residual, &mlp_out)?;
                normed
            }
            None => self.norm.forward(&residual)?,
        };
        Ok(h)
    }

    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_b, l) = input.dims2()?;
        let h = self.forward_hidden(input, offset)?;
        let _enter = self.span_output.enter();
        let last_hidden = h.narrow(1, l - 1, 1)?;
        self.lm_head.forward(&last_hidden)?.squeeze(1)
    }

    #[cfg(feature = "vulkan")]
    fn decode_graph_signature(
        &self,
        slots: usize,
    ) -> Option<crate::models::decode_graph::DecodeGraphSignature> {
        use crate::models::decode_graph as dg;
        let Device::Vulkan(device) = &self.device else {
            return None;
        };
        let first = self.layers.first()?;
        let cache = first.self_attn.kv_cache.as_ref()?;
        let cos_dim = first
            .self_attn
            .rotary_emb
            .cos_f32_dev
            .as_ref()?
            .dim(0)
            .ok()?;
        let sin_dim = first
            .self_attn
            .rotary_emb
            .sin_f32_dev
            .as_ref()?
            .dim(0)
            .ok()?;
        let max_kv_len = cache.max_seq_len();
        let max_positions = cos_dim.min(sin_dim).min(max_kv_len);
        Some(dg::DecodeGraphSignature {
            gpu_id: device.gpu_id(),
            dtype: self.dtype,
            max_kv_len,
            max_positions,
            num_layers: self.layers.len(),
            num_heads: first.self_attn.num_heads,
            num_kv_heads: first.self_attn.num_kv_heads,
            head_dim: first.self_attn.head_dim,
            hidden_size: first.self_attn.hidden_size,
            slots,
        })
    }

    #[cfg(feature = "vulkan")]
    fn kv_caches_at_offset(&self, offset: usize) -> bool {
        if self.layers.is_empty() {
            return false;
        }
        self.layers.iter().all(|layer| {
            layer
                .self_attn
                .kv_cache
                .as_ref()
                .is_some_and(|cache| cache.seq_len() == offset)
        })
    }

    #[cfg(feature = "vulkan")]
    fn forward_greedy_capture(&self, token_input: &Tensor) -> Result<Tensor> {
        use crate::models::decode_graph as dg;
        let (_b, l) = token_input.dims2()?;
        if l != 1 {
            candle::bail!("decode graph capture requires a single token input");
        }
        let first = self.layers.first().ok_or_else(|| {
            candle::Error::Msg("decode graph capture: model has no layers".into())
        })?;
        let cos_table = first
            .self_attn
            .rotary_emb
            .cos_f32_dev
            .as_ref()
            .ok_or_else(|| {
                candle::Error::Msg("decode graph capture requires device RoPE cos table".into())
            })?
            .clone();
        let sin_table = first
            .self_attn
            .rotary_emb
            .sin_f32_dev
            .as_ref()
            .ok_or_else(|| {
                candle::Error::Msg("decode graph capture requires device RoPE sin table".into())
            })?
            .clone();
        if cos_table.dtype() != DType::F32 || sin_table.dtype() != DType::F32 {
            candle::bail!("decode graph capture requires f32 RoPE tables");
        }
        let max_len = first
            .self_attn
            .kv_cache
            .as_ref()
            .ok_or_else(|| candle::Error::Msg("decode graph capture requires a KV cache".into()))?
            .max_seq_len();
        let scratch_len =
            dg::attention_scratch_len(first.self_attn.num_heads, first.self_attn.head_dim, max_len);
        // Uninitialized arena allocation: no fill/transfer command is recorded.
        let scratch = unsafe { Tensor::empty((scratch_len,), DType::F32, &self.device)? };
        let mut residual = self.embed_tokens.forward(token_input)?;
        let mut pending_mlp: Option<Tensor> = None;
        for layer in &self.layers {
            let h = match pending_mlp.take() {
                Some(mlp_out) => {
                    let (new_residual, normed) =
                        layer.ln1.fused_add_forward(&residual, &mlp_out)?;
                    residual = new_residual;
                    normed
                }
                None => layer.ln1.forward(&residual)?,
            };
            let attn = layer
                .self_attn
                .forward_graph(&h, &scratch, &cos_table, &sin_table)?;
            let (new_residual, mlp_in) = layer.ln2.fused_add_forward(&residual, &attn)?;
            residual = new_residual;
            let mlp_out = mlp_in.apply(&layer.mlp)?;
            pending_mlp = Some(mlp_out);
        }
        let h = match pending_mlp {
            Some(mlp_out) => {
                let (_residual, normed) = self.norm.fused_add_forward(&residual, &mlp_out)?;
                normed
            }
            None => self.norm.forward(&residual)?,
        };
        let _enter = self.span_output.enter();
        let last_hidden = h.narrow(1, l - 1, 1)?;
        self.lm_head
            .forward_argmax(&last_hidden)?
            .squeeze(0)?
            .squeeze(0)
    }

    #[cfg(feature = "vulkan")]
    fn capture_decode_graph_state(
        &mut self,
        device: &candle::vulkan_backend::VulkanDevice,
        signature: crate::models::decode_graph::DecodeGraphSignature,
    ) -> Result<Option<crate::models::decode_graph::DecodeGraphState>> {
        use crate::models::decode_graph as dg;
        use candle::vulkan_backend::{capture_output_token, capture_token_input, DecodeGraph};
        let slots = signature.slots;
        let result = {
            let model = &*self;
            DecodeGraph::capture(
                device,
                slots,
                dg::DECODE_GRAPH_SLOT_REGION_BYTES,
                |dev, capture, slot, token_buffers| {
                    let prev = (slot + slots - 1) % slots;
                    let token_input = capture_token_input(dev, capture, &token_buffers[prev])?;
                    let output = model.forward_greedy_capture(&token_input)?;
                    capture_output_token(dev, capture, &output, &token_buffers[slot])?;
                    Ok(())
                },
            )
        };
        match result {
            Ok(graph) => Ok(Some(dg::DecodeGraphState::new(graph, signature))),
            Err(error) => {
                tracing::debug!("vulkan decode graph: capture failed: {error}");
                Ok(None)
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn try_graph_greedy(&mut self, input: &Tensor, offset: usize) -> Result<Option<Tensor>> {
        use crate::models::decode_graph as dg;
        let device = match &self.device {
            Device::Vulkan(device) => device.clone(),
            _ => return Ok(None),
        };
        let policy = self
            .decode_graph
            .policy(&device, dg::DecodeGraphModel::Qwen3);
        if !policy.enabled {
            if self.decode_graph.graph.is_some() || self.decode_graph.failed.is_some() {
                self.decode_graph.clear();
            }
            return Ok(None);
        }
        let (b, l) = match input.dims2() {
            Ok(dims) => dims,
            Err(_) => return Ok(None),
        };
        if b != 1 || l != 1 || input.dtype() != DType::U32 {
            return Ok(None);
        }
        let Some(signature) = self.decode_graph_signature(policy.slots) else {
            return Ok(None);
        };
        if self.decode_graph.failed == Some(signature) {
            return Ok(None);
        }
        if let Some(state) = self.decode_graph.graph.as_ref() {
            if state.signature != signature {
                tracing::debug!("vulkan decode graph: signature changed, re-capturing");
                self.decode_graph.clear();
            }
        }
        if self.decode_graph.graph.is_none() {
            if offset >= signature.max_positions || !self.kv_caches_at_offset(offset) {
                return Ok(None);
            }
            match self.capture_decode_graph_state(&device, signature) {
                Ok(Some(state)) => {
                    tracing::debug!(
                        "vulkan decode graph: captured qwen3 slots={} max_kv={} max_pos={} gpu={}",
                        state.slots(),
                        signature.max_kv_len,
                        signature.max_positions,
                        signature.gpu_id
                    );
                    self.decode_graph.graph = Some(Arc::new(state));
                    self.decode_graph.failed = None;
                }
                Ok(None) => {
                    self.decode_graph.failed = Some(signature);
                    return Ok(None);
                }
                Err(error) => {
                    tracing::debug!("vulkan decode graph: capture error: {error}");
                    self.decode_graph.failed = Some(signature);
                    return Ok(None);
                }
            }
        }
        let Some(state) = self.decode_graph.graph.as_ref().cloned() else {
            return Ok(None);
        };
        if offset >= signature.max_positions
            || signature.max_kv_len == 0
            || !self.kv_caches_at_offset(offset)
        {
            return Ok(None);
        }
        let slots = state.slots();
        let next_slot = state.next_slot();
        let expected_prev = (next_slot + slots - 1) % slots;
        let mut flags = 0u32;
        let mut token_id = 0u32;
        match state.token_slot_for_tensor(input) {
            Some(input_slot) if input_slot == expected_prev => {}
            _ => {
                let values = input.flatten_all()?.to_vec1::<u32>()?;
                if values.len() != 1 {
                    return Ok(None);
                }
                token_id = values[0];
                flags = dg::TOKEN_FROM_PARAMS_FLAG;
            }
        }
        if offset > u32::MAX as usize {
            return Ok(None);
        }
        let params = candle::vulkan_backend::GraphParams {
            scalar0: 0.0,
            scalar1: 0.0,
            token_id,
            kv_offset: offset as u32,
            kv_seqlen: (offset + 1) as u32,
            rope_offset: offset as u32,
            flags,
            reserved: 0,
        };
        let token = match state.replay(&params) {
            Ok(token) => token,
            Err(error) => {
                tracing::debug!(
                    "vulkan decode graph: replay failed: {error}; dropping graph and falling back"
                );
                self.decode_graph.clear();
                return Ok(None);
            }
        };
        for layer in &mut self.layers {
            if let Some(cache) = layer.self_attn.kv_cache.as_mut() {
                cache.advance_seq_len(1)?;
            }
        }
        Ok(Some(token))
    }

    /// Greedy decode forward: returns the argmax token id as a scalar u32
    /// tensor using the captured Vulkan decode graph when enabled
    /// (automatically enabled by the decoded-graph policy) and supported, or the fused Vulkan
    /// lm_head + argmax path otherwise (falling back to logits + argmax on
    /// other backends/dtypes).
    pub fn forward_greedy(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        if let Some(token) = self.try_graph_greedy(input, offset)? {
            return Ok(token);
        }
        self.forward_greedy_fallback(input, offset)
    }

    fn forward_greedy_fallback(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_b, l) = input.dims2()?;
        let h = self.forward_hidden(input, offset)?;
        let _enter = self.span_output.enter();
        let last_hidden = h.narrow(1, l - 1, 1)?;
        self.lm_head
            .forward_argmax(&last_hidden)?
            .squeeze(0)?
            .squeeze(0)
    }

    /// Whether a captured decode graph is currently active for this model.
    #[cfg(feature = "vulkan")]
    pub fn decode_graph_captured(&self) -> bool {
        self.decode_graph.graph.is_some()
    }

    #[cfg(feature = "vulkan")]
    #[doc(hidden)]
    pub fn set_decode_graph_policy_for_test(&mut self, enabled: bool, slots: usize) {
        self.decode_graph.set_policy_for_test(enabled, slots);
    }

    /// Number of captured-graph replays submitted by this model.
    #[cfg(feature = "vulkan")]
    pub fn decode_graph_replay_count(&self) -> u64 {
        self.decode_graph
            .graph
            .as_ref()
            .map(|state| state.replay_count())
            .unwrap_or(0)
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in &mut self.layers {
            layer.clear_kv_cache();
        }
    }
}
