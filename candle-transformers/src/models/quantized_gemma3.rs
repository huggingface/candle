//! Gemma 3 model implementation with quantization support.
//!
//! Gemma 3 is a family of multimodal language models developed by Google.
//! This implementation provides quantization for reduced memory usage and faster inference.
//!
//! Key characteristics:
//! - Group-Query Attention (GQA) with specialized key-value heads
//! - RMSNorm for layer normalization
//! - Specialized attention patterns with separate normalization for Q/K/V
//! - Feed-forward network with SwiGLU activation
//! - Support for 2/3/4/8-bit quantization
//!
//! References:
//! - [Gemma 3 Models](https://blog.google/technology/developers/gemma-3/)
//!

use crate::quantized_nn::{cat_quantized_weights, RmsNorm};
use candle::quantized::gguf_file;
use candle::quantized::QTensor;
use candle::D;
use candle::{DType, Device, IndexOp, Result, Storage, Tensor};
use candle_nn::attention::cpu_flash::causal::causal_decode_f32_interleaved;
use candle_nn::kv_cache::{PreallocKvCache, RawInterleavedKvCache};
use candle_nn::{Embedding, Module};
#[cfg(feature = "vulkan")]
use std::sync::Arc;

pub const MAX_SEQ_LEN: usize = 131072; // Gemma 3 supports 128K context window
/// Maximum number of cached positions in the pre-allocated KV cache;
/// generation fails with a clear error past this limit.
pub const MAX_KV_CACHE_LEN: usize = 8192;
pub const DEFAULT_SLIDING_WINDOW_TYPE: usize = 6;
pub const DEFAULT_ROPE_FREQUENCY: f32 = 1_000_000.;
pub const DEFAULT_ROPE_FREQUENCY_SLIDING: f32 = 10_000.;
pub const DEFAULT_ROPE_FREQUENCY_SCALE_FACTOR: f32 = 1.;

#[derive(Debug, Clone)]
struct QMatMul {
    inner: candle::quantized::QMatMul,
    span: tracing::Span,
}

impl QMatMul {
    fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        let inner = candle::quantized::QMatMul::from_qtensor(qtensor)?;
        let span = tracing::span!(tracing::Level::TRACE, "qmatmul");
        Ok(Self { inner, span })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward(xs)
    }

    fn forward_gate_up_silu(&self, xs: &Tensor, inter: usize) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward_gate_up_silu(xs, inter)
    }

    fn forward_argmax(&self, xs: &Tensor) -> Result<Tensor> {
        let _enter = self.span.enter();
        self.inner.forward_argmax(xs)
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
    /// Gate/up projection with SiLU*mul fused into the projection where
    /// supported: `silu(gate) * up`.
    fn forward_silu_mul(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Fused(w, inter) => w.forward_gate_up_silu(x, *inter),
            Self::Separate(gate, up) => {
                let gate = candle_nn::ops::silu(&gate.forward(x)?)?;
                let up = up.forward(x)?;
                let out = gate.mul(&up)?;
                Ok(out)
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    feed_forward_gate_up: GateUpProj, // ffn_gate + ffn_up in GGUF (fused when possible)
    feed_forward_down: QMatMul,       // ffn_down in GGUF
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gated = self.feed_forward_gate_up.forward_silu_mul(xs)?;
        self.feed_forward_down.forward(&gated)
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(head_dim: usize, rope_frequency: f32, device: &Device) -> Result<Self> {
        let theta: Vec<_> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_frequency.powf(i as f32 / head_dim as f32))
            .collect();
        let theta = Tensor::new(theta.as_slice(), device)?;
        let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((MAX_SEQ_LEN, 1))?
            .matmul(&theta.reshape((1, theta.elem_count()))?)?;
        let cos = idx_theta.cos()?;
        let sin = idx_theta.sin()?;
        Ok(Self { sin, cos })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Debug, Clone)]
struct LayerWeights {
    // Attention components
    attention_qkv: QkvProj, // attn_q/k/v in GGUF (fused when possible)
    attention_wo: QMatMul,

    // Specialized normalization for Q and K
    attention_q_norm: RmsNorm,
    attention_k_norm: RmsNorm,

    // Layer normalization
    attention_norm: RmsNorm,      // Applied before attention
    post_attention_norm: RmsNorm, // Applied after attention
    ffn_norm: RmsNorm,            // Applied before feedforward
    post_ffn_norm: RmsNorm,       // Applied after feedforward

    // Feed-forward network
    mlp: Mlp,

    // Attention parameters
    n_head: usize,    // Number of query heads
    n_kv_head: usize, // Number of key-value heads
    head_dim: usize,  // Dimension of each head
    q_dim: usize,     // Total dimension for queries

    sliding_window_size: Option<usize>,

    rotary_embedding: RotaryEmbedding,
    neg_inf: Tensor,

    // Cache (pre-allocated; both backends)
    kv_cache: PreallocKvCache,
    // CPU: raw interleaved cache backing the fused decode kernel
    raw_cache: Option<RawInterleavedKvCache>,

    // Tracing
    span_attn: tracing::Span,
    span_mlp: tracing::Span,
}

impl LayerWeights {
    fn mask(
        &self,
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let mask: Vec<_> = if let Some(sliding_window_size) = self.sliding_window_size {
            (0..seq_len)
                .flat_map(|i| {
                    (0..seq_len).map(move |j| {
                        if i < j || j + sliding_window_size < i {
                            0u32
                        } else {
                            1u32
                        }
                    })
                })
                .collect()
        } else {
            (0..seq_len)
                .flat_map(|i| (0..seq_len).map(move |j| if i < j { 0u32 } else { 1u32 }))
                .collect()
        };
        let mask = Tensor::from_slice(&mask, (seq_len, seq_len), device)?;
        let mask = if index_pos > 0 {
            let mask0 = Tensor::zeros((seq_len, index_pos), DType::F32, device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_sz, 1, seq_len, seq_len + index_pos))?
            .to_dtype(dtype)
    }

    /// Captured-graph variant of the fused decode attention path: full
    /// cos/sin tables and a shared preallocated attention scratch buffer; the
    /// KV row and RoPE offset come from the graph slot's GraphParams.
    #[cfg(feature = "vulkan")]
    fn forward_attn_graph(&self, x: &Tensor, scratch: &Tensor) -> Result<Tensor> {
        let span_attn = self.span_attn.clone();
        let _enter = span_attn.enter();
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q, k, v) =
            self.attention_qkv
                .forward(x, self.q_dim, self.n_kv_head * self.head_dim)?;
        if b_sz != 1
            || seq_len != 1
            || q.dtype() != DType::F32
            || k.dtype() != DType::F32
            || v.dtype() != DType::F32
        {
            candle::bail!("decode graph capture requires batch=1 seq=1 f32 q/k/v");
        }
        if self.rotary_embedding.cos.dtype() != DType::F32
            || self.rotary_embedding.sin.dtype() != DType::F32
        {
            candle::bail!("decode graph capture requires f32 RoPE tables");
        }
        if self.kv_cache.k_tensor().dtype() != DType::F16
            || self.kv_cache.v_tensor().dtype() != DType::F16
        {
            candle::bail!("decode graph capture requires f16 KV caches");
        }
        let q_weight = self.attention_q_norm.weight().clone();
        let k_weight = self.attention_k_norm.weight().clone();
        let eps = self.attention_q_norm.eps() as f32;
        let q2 = q.reshape((self.n_head, self.head_dim))?;
        let k2 = k.reshape((self.n_kv_head, self.head_dim))?;
        let v2 = v.reshape((self.n_kv_head, self.head_dim))?;
        let k_dst = self.kv_cache.k_tensor().squeeze(0)?;
        let v_dst = self.kv_cache.v_tensor().squeeze(0)?;
        let (q_out, _k_out) = q2.fused_qk_norm_rope_decode_graph(
            &k2,
            &v2,
            &q_weight,
            &k_weight,
            eps,
            &self.rotary_embedding.cos,
            &self.rotary_embedding.sin,
            &k_dst,
            &v_dst,
        )?;
        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let ctx =
            q_out.fused_decode_attention_graph(&k_dst, &v_dst, scratch, scale, self.n_kv_head)?;
        let ctx = ctx.reshape((b_sz, seq_len, self.q_dim))?;
        self.attention_wo.forward(&ctx)
    }

    #[cfg(feature = "vulkan")]
    fn forward_graph(&self, layer_in: &Tensor, scratch: &Tensor) -> Result<Tensor> {
        let residual = layer_in;
        let x = self.attention_norm.forward(layer_in)?;
        let x = self.forward_attn_graph(&x, scratch)?;
        let x = self.post_attention_norm.post_add_forward(residual, &x)?;
        let residual = &x;
        let _enter = self.span_mlp.enter();
        let x = self.ffn_norm.forward(&x)?;
        let x = self.mlp.forward(&x)?;
        let x = self.post_ffn_norm.post_add_forward(residual, &x)?;
        drop(_enter);
        Ok(x)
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
        index_pos: usize,
        b_sz: usize,
        seq_len: usize,
    ) -> Result<Option<Tensor>> {
        if !matches!(q.device(), Device::Vulkan(_))
            || b_sz != 1
            || seq_len != 1
            || q.dtype() != DType::F32
            || k.dtype() != DType::F32
            || v.dtype() != DType::F32
        {
            return Ok(None);
        }
        if self.rotary_embedding.cos.dtype() != DType::F32
            || self.rotary_embedding.sin.dtype() != DType::F32
            || index_pos >= self.rotary_embedding.cos.dim(0)?
        {
            return Ok(None);
        }
        let cos = self.rotary_embedding.cos.narrow(0, index_pos, 1)?;
        let sin = self.rotary_embedding.sin.narrow(0, index_pos, 1)?;
        if self.kv_cache.k_tensor().dtype() != DType::F16
            || self.kv_cache.v_tensor().dtype() != DType::F16
        {
            return Ok(None);
        }
        let q_weight = self.attention_q_norm.weight().clone();
        let k_weight = self.attention_k_norm.weight().clone();
        let eps = self.attention_q_norm.eps() as f32;
        let q2 = q.reshape((self.n_head, self.head_dim))?;
        let k2 = k.reshape((self.n_kv_head, self.head_dim))?;
        let v2 = v.reshape((self.n_kv_head, self.head_dim))?;
        let (q_out, k_view, v_view) = {
            let k_dst = self.kv_cache.k_tensor().squeeze(0)?;
            let v_dst = self.kv_cache.v_tensor().squeeze(0)?;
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
                self.kv_cache.seq_len(),
            )?;
            let (k_view, v_view) = self.kv_cache.advance_prewritten(1)?;
            (q_out, k_view, v_view)
        };
        let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
        let ctx = q_out.fused_decode_attention(
            &k_view.squeeze(0)?,
            &v_view.squeeze(0)?,
            scale,
            self.n_kv_head,
        )?;
        let ctx = ctx.reshape((b_sz, seq_len, self.q_dim))?;
        Ok(Some(self.attention_wo.forward(&ctx)?))
    }

    fn forward_attn(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let span_attn = self.span_attn.clone();
        let _enter = span_attn.enter();
        let (b_sz, seq_len, _) = x.dims3()?;

        let (q, k, v) =
            self.attention_qkv
                .forward(x, self.q_dim, self.n_kv_head * self.head_dim)?;

        if mask.is_none() {
            if let Some(out) = self.fused_decode_forward(&q, &k, &v, index_pos, b_sz, seq_len)? {
                return Ok(out);
            }
        }

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;

        let q = self.attention_q_norm.forward(&q.contiguous()?)?;
        let k = self.attention_k_norm.forward(&k.contiguous()?)?;

        let (q, k) = self
            .rotary_embedding
            .apply_rotary_emb_qkv(&q, &k, index_pos)?;

        // CPU single-query decode: raw interleaved cache + fused
        // multi-threaded, prefetched, GQA-aware decode kernel (no tensor
        if b_sz == 1 && seq_len == 1 && q.dtype() == DType::F32 {
            if let Some(rc) = self.raw_cache.as_mut() {
                let q_cont = q.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (q_g, q_l) = q_cont.storage_and_layout();
                let q_data: &[f32] = match &*q_g {
                    Storage::Cpu(c) => &c.as_slice::<f32>()?[q_l.start_offset()..],
                    _ => candle::bail!("expected CPU storage"),
                };
                let k_cont = k.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (k_g, k_l) = k_cont.storage_and_layout();
                let k_data: &[f32] = match &*k_g {
                    Storage::Cpu(c) => &c.as_slice::<f32>()?[k_l.start_offset()..],
                    _ => candle::bail!("expected CPU storage"),
                };
                let v_cont = v.squeeze(0)?.squeeze(1)?.contiguous()?;
                let (v_g, v_l) = v_cont.storage_and_layout();
                let v_data: &[f32] = match &*v_g {
                    Storage::Cpu(c) => &c.as_slice::<f32>()?[v_l.start_offset()..],
                    _ => candle::bail!("expected CPU storage"),
                };
                let k_len = self.n_kv_head * self.head_dim;
                rc.write_kv(&k_data[..k_len], &v_data[..k_len]);
                let ctx = causal_decode_f32_interleaved(
                    &q_data[..self.n_head * self.head_dim],
                    rc.data(),
                    self.n_head,
                    self.n_kv_head,
                    self.head_dim,
                    rc.len(),
                    1.0 / (self.head_dim as f32).sqrt(),
                )?;
                let ctx = ctx.reshape((b_sz, seq_len, self.q_dim))?;
                return self.attention_wo.forward(&ctx);
            }
        }

        // CPU: populate the raw cache with the new rows so later decode
        // steps can use the fused raw kernel (the tensor cache below
        // serves the matmul prefill).
        if b_sz == 1 && q.dtype() == DType::F32 {
            if let Some(rc) = self.raw_cache.as_mut() {
                let k_cont = k.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                let (k_g, k_l) = k_cont.storage_and_layout();
                let k_data: &[f32] = match &*k_g {
                    Storage::Cpu(c) => &c.as_slice::<f32>()?[k_l.start_offset()..],
                    _ => candle::bail!("expected CPU storage"),
                };
                let v_cont = v.squeeze(0)?.transpose(0, 1)?.contiguous()?;
                let (v_g, v_l) = v_cont.storage_and_layout();
                let v_data: &[f32] = match &*v_g {
                    Storage::Cpu(c) => &c.as_slice::<f32>()?[v_l.start_offset()..],
                    _ => candle::bail!("expected CPU storage"),
                };
                rc.write_kv_batch(k_data, v_data, seq_len);
            }
        }

        // Pre-allocated KV cache: in-place row append (a one-row copy
        // during decode) and strided views of the accumulated k/v; no
        // per-token cat or reallocation.
        let (k, v) = self.kv_cache.append(&k, &v)?;

        // Single-query decode on Vulkan: fused GQA-native attention (one
        // kernel pair; no repeat_kv, no matmul chain).
        if b_sz == 1
            && seq_len == 1
            && mask.is_none()
            && q.dtype() == DType::F32
            && matches!(q.device(), Device::Vulkan(_))
        {
            let q2 = q.contiguous()?.reshape((self.n_head, self.head_dim))?;
            // squeeze(0) keeps the pre-allocated cache's row stride
            // (MAX_KV_CACHE_LEN * head_dim) as a pure view; the kernel
            // consumes it via its kv_stride parameter. A reshape would
            // materialize the whole (kv_len, n_kv_head, head_dim) matrix
            // every token (O(n^2) copy traffic).
            let k2 = k.squeeze(0)?;
            let v2 = v.squeeze(0)?;
            let scale = (1.0 / (self.head_dim as f64).sqrt()) as f32;
            let ctx = q2.fused_decode_attention(&k2, &v2, scale, self.n_kv_head)?;
            let ctx = ctx.reshape((b_sz, seq_len, self.q_dim))?;
            return self.attention_wo.forward(&ctx);
        }

        // Prefill path: repeat KV for GQA, then the matmul chain. The
        // cache may have a different dtype than the activations; convert
        // the views back if needed.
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
        let k = crate::utils::repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = crate::utils::repeat_kv(v, self.n_head / self.n_kv_head)?;
        // Scaled Dot-Product Attention
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut attn_weights = (q.matmul(&k.transpose(2, 3)?)? * scale)?;

        if let Some(mask) = mask {
            let mask = mask.broadcast_as(attn_weights.shape())?;
            let neg_inf = self.neg_inf.broadcast_as(attn_weights.dims())?;
            attn_weights = mask.eq(0u32)?.where_cond(&neg_inf, &attn_weights)?;
        }

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let attn_output = attn_weights.matmul(&v)?;

        let attn_output = attn_output
            .transpose(1, 2)?
            .reshape((b_sz, seq_len, self.q_dim))?;

        self.attention_wo.forward(&attn_output)
    }
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    tok_embeddings: Embedding,
    embedding_length: usize,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    span: tracing::Span,
    span_output: tracing::Span,
    decode_graph: crate::models::decode_graph::DecodeGraphCache,
}

impl ModelWeights {
    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        // Detect architecture prefix by probing which keys exist in metadata.
        // This supports gemma3, gemma2, gemma, gemma-embedding, and future variants.
        let prefix = ["gemma3", "gemma2", "gemma", "gemma-embedding"]
            .iter()
            .find(|p| {
                ct.metadata
                    .contains_key(&format!("{}.attention.head_count", p))
            })
            .copied()
            .unwrap_or("gemma3");

        let md_get = |s: &str| {
            let key = format!("{prefix}.{s}");
            match ct.metadata.get(&key) {
                None => candle::bail!("cannot find {key} in metadata"),
                Some(v) => Ok(v),
            }
        };

        let head_count = md_get("attention.head_count")?.to_u32()? as usize;
        let head_count_kv = md_get("attention.head_count_kv")?.to_u32()? as usize;
        let block_count = md_get("block_count")?.to_u32()? as usize;
        let embedding_length = md_get("embedding_length")?.to_u32()? as usize;
        let key_length = md_get("attention.key_length")?.to_u32()? as usize;
        let _value_length = md_get("attention.value_length")?.to_u32()? as usize;
        let rms_norm_eps = md_get("attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let sliding_window_size = md_get("attention.sliding_window")?.to_u32()? as usize;

        let sliding_window_type = md_get("attention.sliding_window_type")
            .and_then(|m| Ok(m.to_u32()? as usize))
            .unwrap_or(DEFAULT_SLIDING_WINDOW_TYPE);

        let rope_freq_base = md_get("rope.freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY);

        let rope_freq_base_sliding = md_get("rope.local_freq_base")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_SLIDING);

        // Unused in Llama.cpp so we aren't using it here.
        let _rope_freq_scaling_factor = md_get("rope.scaling.factor")
            .and_then(|m| m.to_f32())
            .unwrap_or(DEFAULT_ROPE_FREQUENCY_SCALE_FACTOR);

        // Compute the dimensions for queries, keys, and values
        // These are the total dimensions when projected across all heads
        let q_dim = head_count * key_length;

        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        // Load token embeddings and output projection
        let tok_embeddings = ct.tensor(reader, "token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings.dequantize(device)?;
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", device)?,
            rms_norm_eps,
        )?;
        let output = match ct.tensor(reader, "output.weight", device) {
            Ok(tensor) => tensor,
            Err(_) => ct.tensor(reader, "token_embd.weight", device)?, // Use tied weights if output.weight doesn't exist
        };

        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");

            // Fused qkv: one weight matrix -> one matmul per token (fewer
            // dispatches); falls back to three separate matmuls when the
            // weights cannot be concatenated.
            let attention_qkv = match cat_quantized_weights(
                &ct,
                reader,
                &[
                    format!("{prefix}.attn_q.weight"),
                    format!("{prefix}.attn_k.weight"),
                    format!("{prefix}.attn_v.weight"),
                ],
                device,
            )? {
                Some((w, ns)) => {
                    let kv_dim = head_count_kv * key_length;
                    if ns != vec![q_dim, kv_dim, kv_dim] {
                        candle::bail!(
                            "attn qkv weights {:?} do not match the expected dims ({}, {}, {})",
                            ns,
                            q_dim,
                            kv_dim,
                            kv_dim
                        );
                    }
                    QkvProj::Fused(QMatMul::from_qtensor(w)?)
                }
                None => QkvProj::Separate(
                    QMatMul::from_qtensor(ct.tensor(
                        reader,
                        &format!("{prefix}.attn_q.weight"),
                        device,
                    )?)?,
                    QMatMul::from_qtensor(ct.tensor(
                        reader,
                        &format!("{prefix}.attn_k.weight"),
                        device,
                    )?)?,
                    QMatMul::from_qtensor(ct.tensor(
                        reader,
                        &format!("{prefix}.attn_v.weight"),
                        device,
                    )?)?,
                ),
            };
            let attention_wo =
                ct.tensor(reader, &format!("{prefix}.attn_output.weight"), device)?;

            let attention_q_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_q_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let attention_k_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_k_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let attention_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let post_attention_norm = RmsNorm::from_qtensor(
                ct.tensor(
                    reader,
                    &format!("{prefix}.post_attention_norm.weight"),
                    device,
                )?,
                rms_norm_eps,
            )?;

            let ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let post_ffn_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.post_ffw_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let feed_forward_gate_up = match cat_quantized_weights(
                &ct,
                reader,
                &[
                    format!("{prefix}.ffn_gate.weight"),
                    format!("{prefix}.ffn_up.weight"),
                ],
                device,
            )? {
                Some((w, ns)) => {
                    if ns.len() != 2 || ns[0] != ns[1] {
                        candle::bail!("ffn gate/up weights {:?} have mismatched dims", ns);
                    }
                    GateUpProj::Fused(QMatMul::from_qtensor(w)?, ns[0])
                }
                None => GateUpProj::Separate(
                    QMatMul::from_qtensor(ct.tensor(
                        reader,
                        &format!("{prefix}.ffn_gate.weight"),
                        device,
                    )?)?,
                    QMatMul::from_qtensor(ct.tensor(
                        reader,
                        &format!("{prefix}.ffn_up.weight"),
                        device,
                    )?)?,
                ),
            };
            let feed_forward_down =
                ct.tensor(reader, &format!("{prefix}.ffn_down.weight"), device)?;

            let mlp = Mlp {
                feed_forward_gate_up,
                feed_forward_down: QMatMul::from_qtensor(feed_forward_down)?,
            };

            // Sliding window pattern hardcoded to 6 because it's not explicitly defined
            let is_sliding = (layer_idx + 1) % sliding_window_type > 0;
            let sliding_window_size = is_sliding.then_some(sliding_window_size);
            let layer_rope_frequency = if is_sliding {
                rope_freq_base_sliding
            } else {
                rope_freq_base
            };

            let rotary_embedding = RotaryEmbedding::new(key_length, layer_rope_frequency, device)?;

            // Tracing spans
            let span_attn = tracing::span!(tracing::Level::TRACE, "attn");
            let span_mlp = tracing::span!(tracing::Level::TRACE, "attn-mlp");

            layers.push(LayerWeights {
                attention_qkv,
                attention_wo: QMatMul::from_qtensor(attention_wo)?,
                attention_q_norm,
                attention_k_norm,
                attention_norm,
                post_attention_norm,
                ffn_norm,
                post_ffn_norm,
                mlp,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim: key_length,
                q_dim,
                sliding_window_size,
                rotary_embedding,
                neg_inf: neg_inf.clone(),
                kv_cache: PreallocKvCache::new(
                    1,
                    head_count_kv,
                    MAX_KV_CACHE_LEN,
                    key_length,
                    // f16 on Vulkan: halves the per-token KV read
                    // bandwidth of the fused decode (the kernel loads
                    // f16, accumulates in f32).
                    if device.is_vulkan() {
                        DType::F16
                    } else {
                        DType::F32
                    },
                    device,
                )?,
                raw_cache: (device.is_cpu()).then(|| {
                    RawInterleavedKvCache::new(head_count_kv, key_length, MAX_KV_CACHE_LEN)
                }),
                span_attn,
                span_mlp,
            })
        }

        let span = tracing::span!(tracing::Level::TRACE, "model");
        let span_output = tracing::span!(tracing::Level::TRACE, "output");

        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            embedding_length,
            layers,
            norm,
            output: QMatMul::from_qtensor(output)?,
            span,
            span_output,
            decode_graph: Default::default(),
        })
    }

    fn forward_hidden(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b_sz, seq_len) = x.dims2()?;
        let _enter = self.span.enter();

        let mut layer_in = self.tok_embeddings.forward(x)?;
        layer_in = (layer_in * (self.embedding_length as f64).sqrt())?;

        for layer in self.layers.iter_mut() {
            let attention_mask = if seq_len == 1 {
                None
            } else {
                Some(layer.mask(b_sz, seq_len, index_pos, x.dtype(), x.device())?)
            };

            // Attention block
            let residual = &layer_in;
            let x = layer.attention_norm.forward(&layer_in)?;
            let x = layer.forward_attn(&x, attention_mask.as_ref(), index_pos)?;
            // Fused post-norm + residual add: one kernel instead of
            // RMSNorm + add; falls back to the decomposed path where no
            // fused kernel exists.
            let x = layer.post_attention_norm.post_add_forward(residual, &x)?;

            // Feed-forward block
            let _enter = layer.span_mlp.enter();
            let residual = &x;
            let x = layer.ffn_norm.forward(&x)?;
            let x = layer.mlp.forward(&x)?;
            let x = layer.post_ffn_norm.post_add_forward(residual, &x)?;
            drop(_enter);

            layer_in = x;
        }
        Ok(layer_in)
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_, seq_len) = x.dims2()?;
        let layer_in = self.forward_hidden(x, index_pos)?;
        let _enter = self.span_output.enter();
        let x = layer_in.i((.., seq_len - 1, ..))?;
        let x = self.norm.forward(&x)?;
        let output = self.output.forward(&x)?;
        Ok(output)
    }

    #[cfg(feature = "vulkan")]
    fn decode_graph_signature(
        &self,
        slots: usize,
    ) -> Option<crate::models::decode_graph::DecodeGraphSignature> {
        use crate::models::decode_graph as dg;
        let Device::Vulkan(device) = self.tok_embeddings.embeddings().device() else {
            return None;
        };
        let first = self.layers.first()?;
        let cos_dim = first.rotary_embedding.cos.dim(0).ok()?;
        let sin_dim = first.rotary_embedding.sin.dim(0).ok()?;
        let max_kv_len = first.kv_cache.max_seq_len();
        let max_positions = cos_dim.min(sin_dim).min(max_kv_len);
        Some(dg::DecodeGraphSignature {
            gpu_id: device.gpu_id(),
            dtype: self.tok_embeddings.embeddings().dtype(),
            max_kv_len,
            max_positions,
            num_layers: self.layers.len(),
            num_heads: first.n_head,
            num_kv_heads: first.n_kv_head,
            head_dim: first.head_dim,
            hidden_size: self.embedding_length,
            slots,
        })
    }

    #[cfg(feature = "vulkan")]
    fn kv_caches_at_offset(&self, offset: usize) -> bool {
        if self.layers.is_empty() {
            return false;
        }
        self.layers
            .iter()
            .all(|layer| layer.kv_cache.seq_len() == offset)
    }

    #[cfg(feature = "vulkan")]
    fn forward_greedy_capture(&self, token_input: &Tensor) -> Result<Tensor> {
        use crate::models::decode_graph as dg;
        let (_, seq_len) = token_input.dims2()?;
        if seq_len != 1 {
            candle::bail!("decode graph capture requires a single token input");
        }
        let first = self.layers.first().ok_or_else(|| {
            candle::Error::Msg("decode graph capture: model has no layers".into())
        })?;
        let scratch_len =
            dg::attention_scratch_len(first.n_head, first.head_dim, first.kv_cache.max_seq_len());
        let scratch = unsafe { Tensor::empty((scratch_len,), DType::F32, token_input.device())? };
        let mut layer_in = self.tok_embeddings.forward(token_input)?;
        // Affine (push-constant scale) instead of `* scalar`: the scalar-mul
        // op uploads a scalar tensor through a staging buffer and records a
        // transfer command, which captured decode command buffers avoid.
        layer_in = layer_in.affine((self.embedding_length as f64).sqrt(), 0.0)?;
        for layer in &self.layers {
            layer_in = layer.forward_graph(&layer_in, &scratch)?;
        }
        let _enter = self.span_output.enter();
        let x = layer_in.i((.., seq_len - 1, ..))?;
        let x = self.norm.forward(&x)?;
        self.output.forward_argmax(&x)?.squeeze(0)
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
        let device = match input.device() {
            Device::Vulkan(device) => device.clone(),
            _ => return Ok(None),
        };
        let policy = self
            .decode_graph
            .policy(&device, dg::DecodeGraphModel::Gemma3);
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
                        "vulkan decode graph: captured gemma3 slots={} max_kv={} max_pos={} gpu={}",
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
            layer.kv_cache.advance_seq_len(1)?;
        }
        Ok(Some(token))
    }

    /// Greedy decode forward: returns the argmax token id as a scalar u32
    /// tensor using the captured Vulkan decode graph when enabled
    /// (automatically enabled by the decoded-graph policy) and supported, or the fused Vulkan
    /// lm_head + argmax path otherwise (falls back to logits + argmax on
    /// other backends/dtypes).
    pub fn forward_greedy(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        #[cfg(feature = "vulkan")]
        if let Some(token) = self.try_graph_greedy(x, index_pos)? {
            return Ok(token);
        }
        self.forward_greedy_fallback(x, index_pos)
    }

    fn forward_greedy_fallback(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_, seq_len) = x.dims2()?;
        let layer_in = self.forward_hidden(x, index_pos)?;
        let _enter = self.span_output.enter();
        let x = layer_in.i((.., seq_len - 1, ..))?;
        let x = self.norm.forward(&x)?;
        self.output.forward_argmax(&x)?.squeeze(0)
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
            layer.kv_cache.reset();
        }
    }
}
