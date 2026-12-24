//! Z-Image implementation with quantization support.
//!
//! Z-Image-Turbo is a 6B parameter text-to-image model. The transformer takes 6.6GB with 8 bits
//! per weight. Only the transformer blocks and the text encoder are quantized: the embedders, the
//! final layer and the VAE are those of [`z_image`](super::z_image).
//!
//! The transformer has the tensor names of the original checkpoint, as the published GGUF files
//! do: the queries, keys and values of a block are a single `attention.qkv` tensor. The text
//! encoder has llama.cpp's names, so that it can be loaded from any GGUF file of Qwen3-4B.
//!
//! Everything is computed in `f32`, which is what the quantized matmul kernels need.
//!
//! References:
//! - [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
//! - [Z-Image-Turbo in GGUF](https://huggingface.co/leejet/Z-Image-Turbo-GGUF)
//! - [Qwen3-4B in GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)

use crate::models::z_image::text_encoder::TextEncoderConfig;
use crate::models::z_image::transformer::{
    apply_rotary_emb, create_coordinate_grid, patchify, unpatchify, Config, FinalLayer,
    RopeEmbedder, TimestepEmbedder, ADALN_EMBED_DIM,
};
use crate::quantized_nn::{linear, linear_no_bias, Linear, RmsNorm};
use crate::quantized_var_builder::VarBuilder;
use crate::utils::{build_additive_causal_mask, repeat_kv};
use candle::quantized::QTensor;
use candle::{DType, Module, Result, Tensor, D};
use std::collections::HashMap;
use std::sync::Arc;

/// How many heads attend at a time in [`attention`]. The scores of all 30 heads of the
/// transformer would take 2GB for the 4128 tokens of a 1280x720 image and its prompt.
const HEADS_PER_CHUNK: usize = 5;

/// Attention without a fused kernel, a few heads at a time.
///
/// `mask` is additive and broadcast over the scores.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let scale = 1.0 / (q.dim(D::Minus1)? as f64).sqrt();
    let num_heads = q.dim(1)?;
    let mut chunks = Vec::with_capacity(num_heads.div_ceil(HEADS_PER_CHUNK));
    for start in (0..num_heads).step_by(HEADS_PER_CHUNK) {
        let len = HEADS_PER_CHUNK.min(num_heads - start);
        let q = q.narrow(1, start, len)?.contiguous()?;
        let k = k.narrow(1, start, len)?.contiguous()?;
        let v = v.narrow(1, start, len)?.contiguous()?;
        let scores = (q.matmul(&k.t()?)? * scale)?;
        let scores = match mask {
            Some(mask) => scores.broadcast_add(mask)?,
            None => scores,
        };
        chunks.push(candle_nn::ops::softmax_last_dim(&scores)?.matmul(&v)?);
    }
    Tensor::cat(&chunks, 1)
}

/// SwiGLU feed forward network, `down(silu(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Module for FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = x.apply(&self.gate)?.silu()?;
        (gate * x.apply(&self.up)?)?.apply(&self.down)
    }
}

#[derive(Debug, Clone)]
struct Attention {
    qkv: Linear,
    out: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.head_dim();
        Ok(Self {
            qkv: linear_no_bias(cfg.dim, 3 * cfg.dim, vb.pp("qkv"))?,
            out: linear_no_bias(cfg.dim, cfg.dim, vb.pp("out"))?,
            q_norm: RmsNorm::new(head_dim, 1e-5, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, 1e-5, vb.pp("k_norm"))?,
            n_heads: cfg.n_heads,
            head_dim,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, seq_len, dim) = x.dims3()?;
        let qkv = x.apply(&self.qkv)?;
        let part = |i: usize| {
            qkv.narrow(D::Minus1, i * dim, dim)?.contiguous()?.reshape((
                b,
                seq_len,
                self.n_heads,
                self.head_dim,
            ))
        };
        let q = apply_rotary_emb(&self.q_norm.forward(&part(0)?)?, cos, sin)?;
        let k = apply_rotary_emb(&self.k_norm.forward(&part(1)?)?, cos, sin)?;
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = part(2)?.transpose(1, 2)?.contiguous()?;
        let xs = if x.device().is_metal() {
            let mask = match mask {
                Some(mask) => Some(mask.broadcast_as((b, self.n_heads, seq_len, seq_len))?),
                None => None,
            };
            let scale = 1.0 / (self.head_dim as f32).sqrt();
            candle_nn::ops::sdpa(&q, &k, &v, mask.as_ref(), false, scale, 1.0)?
        } else {
            attention(&q, &k, &v, mask)?
        };
        xs.transpose(1, 2)?
            .reshape((b, seq_len, dim))?
            .apply(&self.out)
    }
}

#[derive(Debug, Clone)]
struct Block {
    attention: Attention,
    feed_forward: FeedForward,
    attention_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    adaln_modulation: Option<Linear>,
}

impl Block {
    fn new(cfg: &Config, modulation: bool, vb: VarBuilder) -> Result<Self> {
        let (dim, hidden_dim) = (cfg.dim, cfg.hidden_dim());
        let vb_ff = vb.pp("feed_forward");
        let norm = |name: &str| RmsNorm::new(dim, cfg.norm_eps, vb.pp(name));
        let adaln_modulation = if modulation {
            let vb = vb.pp("adaLN_modulation").pp(0);
            Some(linear(dim.min(ADALN_EMBED_DIM), 4 * dim, vb)?)
        } else {
            None
        };
        Ok(Self {
            attention: Attention::new(cfg, vb.pp("attention"))?,
            feed_forward: FeedForward {
                gate: linear_no_bias(dim, hidden_dim, vb_ff.pp("w1"))?,
                down: linear_no_bias(hidden_dim, dim, vb_ff.pp("w2"))?,
                up: linear_no_bias(dim, hidden_dim, vb_ff.pp("w3"))?,
            },
            attention_norm1: norm("attention_norm1")?,
            attention_norm2: norm("attention_norm2")?,
            ffn_norm1: norm("ffn_norm1")?,
            ffn_norm2: norm("ffn_norm2")?,
            adaln_modulation,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
    ) -> Result<Tensor> {
        match (&self.adaln_modulation, adaln_input) {
            (Some(adaln), Some(adaln_input)) => {
                let chunks = adaln_input
                    .apply(adaln)?
                    .unsqueeze(1)?
                    .chunk(4, D::Minus1)?;
                let scale_msa = (&chunks[0] + 1.0)?;
                let gate_msa = chunks[1].tanh()?;
                let scale_mlp = (&chunks[2] + 1.0)?;
                let gate_mlp = chunks[3].tanh()?;

                let xs = self.attention_norm1.forward(x)?.broadcast_mul(&scale_msa)?;
                let xs = self.attention.forward(&xs, mask, cos, sin)?;
                let x = (x + gate_msa.broadcast_mul(&self.attention_norm2.forward(&xs)?)?)?;

                let xs = self.ffn_norm1.forward(&x)?.broadcast_mul(&scale_mlp)?;
                let xs = self.feed_forward.forward(&xs)?;
                x + gate_mlp.broadcast_mul(&self.ffn_norm2.forward(&xs)?)?
            }
            (Some(_), None) => candle::bail!("this block needs the timestep embedding"),
            (None, _) => {
                let xs = self.attention_norm1.forward(x)?;
                let xs = self.attention.forward(&xs, mask, cos, sin)?;
                let x = (x + self.attention_norm2.forward(&xs)?)?;

                let xs = self.feed_forward.forward(&self.ffn_norm1.forward(&x)?)?;
                x + self.ffn_norm2.forward(&xs)?
            }
        }
    }
}

/// The quantized counterpart of
/// [`z_image::ZImageTransformer2DModel`](super::z_image::ZImageTransformer2DModel).
#[derive(Debug, Clone)]
pub struct ZImageTransformer2DModel {
    t_embedder: TimestepEmbedder,
    cap_embedder_norm: RmsNorm,
    cap_embedder_linear: Linear,
    x_embedder: Linear,
    final_layer: FinalLayer,
    noise_refiner: Vec<Block>,
    context_refiner: Vec<Block>,
    layers: Vec<Block>,
    rope_embedder: RopeEmbedder,
    cfg: Config,
}

impl ZImageTransformer2DModel {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        if cfg.n_kv_heads != cfg.n_heads || !cfg.qk_norm {
            candle::bail!("only n_kv_heads == n_heads with qk_norm is supported")
        }
        let device = vb.device();
        let patch_dim = cfg.all_f_patch_size[0] * cfg.all_patch_size[0].pow(2) * cfg.in_channels;

        // The timestep embedder and the final layer are those of the dense model.
        let mut dense = HashMap::new();
        for layer in [
            "t_embedder.mlp.0",
            "t_embedder.mlp.2",
            "final_layer.linear",
            "final_layer.adaLN_modulation.1",
        ] {
            for name in ["weight", "bias"] {
                let name = format!("{layer}.{name}");
                let tensor = vb.get_no_shape(&name)?.dequantize(device)?;
                dense.insert(name, tensor);
            }
        }
        let dense = candle_nn::VarBuilder::from_tensors(dense, DType::F32, device);

        let blocks = |name: &str, len: usize, modulation: bool| {
            (0..len)
                .map(|i| Block::new(cfg, modulation, vb.pp(name).pp(i)))
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            t_embedder: TimestepEmbedder::new(
                cfg.dim.min(ADALN_EMBED_DIM),
                1024,
                dense.pp("t_embedder"),
            )?,
            cap_embedder_norm: RmsNorm::new(
                cfg.cap_feat_dim,
                cfg.norm_eps,
                vb.pp("cap_embedder").pp(0),
            )?,
            cap_embedder_linear: linear(cfg.cap_feat_dim, cfg.dim, vb.pp("cap_embedder").pp(1))?,
            x_embedder: linear(patch_dim, cfg.dim, vb.pp("x_embedder"))?,
            final_layer: FinalLayer::new(cfg.dim, patch_dim, dense.pp("final_layer"))?,
            noise_refiner: blocks("noise_refiner", cfg.n_refiner_layers, true)?,
            context_refiner: blocks("context_refiner", cfg.n_refiner_layers, false)?,
            layers: blocks("layers", cfg.n_layers, true)?,
            rope_embedder: RopeEmbedder::new(
                cfg.rope_theta,
                cfg.axes_dims.clone(),
                cfg.axes_lens.clone(),
                device,
                DType::F32,
            )?,
            cfg: cfg.clone(),
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `x` - Latent tensor (B, C, F, H, W)
    /// * `t` - Timesteps [0, 1] (B,)
    /// * `cap_feats` - Caption features (B, text_len, cap_feat_dim)
    /// * `cap_mask` - Caption attention mask (B, text_len), 1=valid, 0=padding
    ///
    /// The output has the dtype of `x`.
    pub fn forward(
        &self,
        x: &Tensor,
        t: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
    ) -> Result<Tensor> {
        let device = x.device();
        let (b, _c, f, h, w) = x.dims5()?;
        let patch_size = self.cfg.all_patch_size[0];
        let f_patch_size = self.cfg.all_f_patch_size[0];
        let text_len = cap_feats.dim(1)?;

        let t = (t.to_dtype(DType::F32)? * self.cfg.t_scale)?;
        let adaln_input = self.t_embedder.forward(&t)?;

        let (patches, size) = patchify(&x.to_dtype(DType::F32)?, patch_size, f_patch_size)?;
        let mut img = patches.apply(&self.x_embedder)?;
        let img_len = img.dim(1)?;
        let img_ids = create_coordinate_grid(
            (f / f_patch_size, h / patch_size, w / patch_size),
            (text_len + 1, 0, 0),
            device,
        )?;
        let (img_cos, img_sin) = self.rope_embedder.forward(&img_ids)?;

        let cap_feats = cap_feats.to_dtype(DType::F32)?;
        let mut cap = self
            .cap_embedder_norm
            .forward(&cap_feats)?
            .apply(&self.cap_embedder_linear)?;
        let cap_ids = create_coordinate_grid((text_len, 1, 1), (1, 0, 0), device)?;
        let (cap_cos, cap_sin) = self.rope_embedder.forward(&cap_ids)?;

        // Without padding there is nothing to mask, which saves the scores' worth of memory.
        let cap_mask = cap_mask.to_dtype(DType::F32)?;
        let valid = cap_mask.sum_all()?.to_scalar::<f32>()? as usize;
        let (cap_mask, mask) = if valid == b * text_len {
            (None, None)
        } else {
            let additive = |mask: &Tensor| ((mask - 1.0)? * 1e9)?.reshape((b, 1, 1, ()));
            let img_mask = Tensor::ones((b, img_len), DType::F32, device)?;
            let mask = Tensor::cat(&[&img_mask, &cap_mask], 1)?;
            (Some(additive(&cap_mask)?), Some(additive(&mask)?))
        };

        for layer in &self.noise_refiner {
            img = layer.forward(&img, None, &img_cos, &img_sin, Some(&adaln_input))?;
        }
        for layer in &self.context_refiner {
            cap = layer.forward(&cap, cap_mask.as_ref(), &cap_cos, &cap_sin, None)?;
        }

        let mut unified = Tensor::cat(&[&img, &cap], 1)?;
        let cos = Tensor::cat(&[&img_cos, &cap_cos], 0)?;
        let sin = Tensor::cat(&[&img_sin, &cap_sin], 0)?;
        for layer in &self.layers {
            unified = layer.forward(&unified, mask.as_ref(), &cos, &sin, Some(&adaln_input))?;
        }

        let img = unified.narrow(1, 0, img_len)?;
        let img = self.final_layer.forward(&img, &adaln_input)?;
        unpatchify(&img, size, patch_size, f_patch_size, self.cfg.in_channels)?.to_dtype(x.dtype())
    }

    /// Get model configuration
    pub fn config(&self) -> &Config {
        &self.cfg
    }
}

#[derive(Debug, Clone)]
struct EncoderLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    mlp: FeedForward,
    attn_norm: RmsNorm,
    ffn_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl EncoderLayer {
    fn new(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let (size, inner, head_dim) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim);
        let (q_dim, kv_dim) = (
            cfg.num_attention_heads * head_dim,
            cfg.num_key_value_heads * head_dim,
        );
        let norm = |size: usize, name: &str| RmsNorm::new(size, cfg.rms_norm_eps, vb.pp(name));
        Ok(Self {
            q_proj: linear_no_bias(size, q_dim, vb.pp("attn_q"))?,
            k_proj: linear_no_bias(size, kv_dim, vb.pp("attn_k"))?,
            v_proj: linear_no_bias(size, kv_dim, vb.pp("attn_v"))?,
            o_proj: linear_no_bias(q_dim, size, vb.pp("attn_output"))?,
            q_norm: norm(head_dim, "attn_q_norm")?,
            k_norm: norm(head_dim, "attn_k_norm")?,
            mlp: FeedForward {
                gate: linear_no_bias(size, inner, vb.pp("ffn_gate"))?,
                up: linear_no_bias(size, inner, vb.pp("ffn_up"))?,
                down: linear_no_bias(inner, size, vb.pp("ffn_down"))?,
            },
            attn_norm: norm(size, "attn_norm")?,
            ffn_norm: norm(size, "ffn_norm")?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
        })
    }

    fn attention(&self, x: &Tensor, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, seq_len, _) = x.dims3()?;
        let heads = |x: Tensor, n: usize| x.reshape((b, seq_len, n, self.head_dim));
        let q = self
            .q_norm
            .forward(&heads(x.apply(&self.q_proj)?, self.num_heads)?)?;
        let k = self
            .k_norm
            .forward(&heads(x.apply(&self.k_proj)?, self.num_kv_heads)?)?;
        let v = heads(x.apply(&self.v_proj)?, self.num_kv_heads)?;
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&k, cos, sin)?;
        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(k, n_rep)?.contiguous()?;
        let v = repeat_kv(v, n_rep)?.contiguous()?;
        attention(&q, &k, &v, Some(mask))?
            .transpose(1, 2)?
            .reshape((b, seq_len, ()))?
            .apply(&self.o_proj)
    }

    fn forward(&self, x: &Tensor, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x = (x + self.attention(&self.attn_norm.forward(x)?, mask, cos, sin)?)?;
        let xs = self.ffn_norm.forward(&x)?.apply(&self.mlp)?;
        x + xs
    }
}

/// The quantized counterpart of [`z_image::ZImageTextEncoder`](super::z_image::ZImageTextEncoder).
///
/// Z-Image uses the hidden states before the last layer, which therefore isn't built.
#[derive(Debug, Clone)]
pub struct ZImageTextEncoder {
    embed_tokens: Arc<QTensor>,
    layers: Vec<EncoderLayer>,
    cos: Tensor,
    sin: Tensor,
}

impl ZImageTextEncoder {
    pub fn new(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let device = vb.device();
        let layers = (0..cfg.num_hidden_layers.saturating_sub(1))
            .map(|i| EncoderLayer::new(cfg, vb.pp("blk").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let inv_freq: Vec<f32> = (0..cfg.head_dim)
            .step_by(2)
            .map(|i| 1.0 / cfg.rope_theta.powf(i as f64 / cfg.head_dim as f64) as f32)
            .collect();
        let inv_freq = Tensor::new(inv_freq, device)?.unsqueeze(0)?;
        let positions = Tensor::arange(0u32, cfg.max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        let freqs = positions.matmul(&inv_freq)?;
        Ok(Self {
            embed_tokens: vb.get((cfg.vocab_size, cfg.hidden_size), "token_embd.weight")?,
            layers,
            cos: freqs.cos()?,
            sin: freqs.sin()?,
        })
    }

    /// Encode text, returning second-to-last layer hidden states (B, seq_len, hidden_size)
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_b, seq_len) = input_ids.dims2()?;
        let mask = build_additive_causal_mask(seq_len, 0, None, input_ids.device(), DType::F32)?;
        let cos = self.cos.narrow(0, 0, seq_len)?;
        let sin = self.sin.narrow(0, 0, seq_len)?;
        let mut xs = self.embed_tokens.embedding(input_ids)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &mask, &cos, &sin)?;
        }
        Ok(xs)
    }
}
