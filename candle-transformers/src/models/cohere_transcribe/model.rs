//! Cohere Transcribe 2.0: a Conformer encoder and a Transformer decoder.
//!
//! https://huggingface.co/CohereLabs/cohere-transcribe-2.0
//!
//! Ported from the reference implementation in `transformers`
//! (`models/cohere_asr_v2/modeling_cohere_asr_v2.py`). Weight names are those of the released
//! checkpoint, which loads directly. Batch size 1, without padding: long audio is split into
//! chunks by the caller, as the reference processor does.

use super::audio;
use candle::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, Embedding, Linear, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub conv_kernel_size: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub num_mel_bins: usize,
    #[serde(default = "half")]
    pub feed_forward_residual_scale: f64,
}

fn half() -> f64 {
    0.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AlignmentHeadConfig {
    /// The encoder block whose output the CTC timestamp head reads.
    pub word_timestamp_layer: usize,
    /// CTC vocabulary size (the alignment tokenizer's), including the blank.
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub encoder_config: EncoderConfig,
    pub decoder_config: DecoderConfig,
    pub alignment_head_config: AlignmentHeadConfig,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
}

/// RMSNorm with the weight applied after normalizing, in f32.
#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(size, "weight")?,
            eps,
        })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let var = x.sqr()?.mean_keepdim(D::Minus1)?;
        let x = x.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        x.to_dtype(dtype)?.broadcast_mul(&self.weight)
    }
}

/// `cos` and `sin` tables for rotary embeddings, as (positions, head_dim / 2).
#[derive(Debug, Clone)]
struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    fn new(
        head_dim: usize,
        max_len: usize,
        theta: f64,
        dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let inv: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / theta.powf(2.0 * i as f64 / head_dim as f64) as f32)
            .collect();
        let inv = Tensor::new(inv.as_slice(), dev)?.unsqueeze(0)?;
        let pos = Tensor::arange(0u32, max_len as u32, dev)?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        let freqs = pos.broadcast_mul(&inv)?;
        Ok(Self {
            cos: freqs.cos()?.to_dtype(dtype)?,
            sin: freqs.sin()?.to_dtype(dtype)?,
        })
    }

    /// Rotates `x` of shape (batch, heads, seq, head_dim) for positions `start..start + seq`.
    fn apply(&self, x: &Tensor, start: usize) -> Result<Tensor> {
        let seq = x.dim(2)?;
        let cos = self.cos.narrow(0, start, seq)?;
        let sin = self.sin.narrow(0, start, seq)?;
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }
}

fn linear(i: usize, o: usize, bias: bool, vb: VarBuilder) -> Result<Linear> {
    if bias {
        candle_nn::linear(i, o, vb)
    } else {
        candle_nn::linear_no_bias(i, o, vb)
    }
}

/// softmax(q k^T * scale + mask) v, with grouped-query heads repeated to match `q`.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let (_, n_heads, _, head_dim) = q.dims4()?;
    let n_kv = k.dim(1)?;
    let (k, v) = if n_kv == n_heads {
        (k.clone(), v.clone())
    } else {
        let rep = n_heads / n_kv;
        let repeat = |t: &Tensor| -> Result<Tensor> {
            let (b, h, s, d) = t.dims4()?;
            t.unsqueeze(2)?
                .expand((b, h, rep, s, d))?
                .reshape((b, h * rep, s, d))
        };
        (repeat(k)?, repeat(v)?)
    };
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut w = (q.contiguous()?.matmul(&k.t()?.contiguous()?)? * scale)?;
    if let Some(m) = mask {
        w = w.broadcast_add(m)?;
    }
    let w = candle_nn::ops::softmax_last_dim(&w.to_dtype(DType::F32)?)?.to_dtype(q.dtype())?;
    w.matmul(&v.contiguous()?)
}

// ---------------------------------------------------------------------------------------------
// Encoder

/// Three stride-2 convolutions (the 2nd and 3rd depthwise-separable) over (time, mel), then a
/// linear projection: 8x subsampling in time.
#[derive(Debug, Clone)]
struct Subsampler {
    convs: Vec<(Conv2d, bool)>, // (conv, followed by SiLU)
    out: Linear,
}

impl Subsampler {
    fn new(cfg: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let out_vb = vb.pp("out");
        let (c, k, s) = (
            cfg.subsampling_conv_channels,
            cfg.subsampling_conv_kernel_size,
            cfg.subsampling_conv_stride,
        );
        let strided = |groups| Conv2dConfig {
            padding: (k - 1) / 2,
            stride: s,
            dilation: 1,
            groups,
            cudnn_fwd_algo: None,
        };
        let pointwise = Conv2dConfig {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let vb = vb.pp("conv");
        // Layer indices follow the checkpoint's nn.Sequential (activations take indices too).
        let mut convs = vec![(candle_nn::conv2d(1, c, k, strided(1), vb.pp("0"))?, true)];
        let n_layers = cfg.subsampling_factor.trailing_zeros() as usize;
        let mut idx = 2;
        for _ in 1..n_layers {
            convs.push((candle_nn::conv2d(c, c, k, strided(c), vb.pp(idx))?, false));
            convs.push((candle_nn::conv2d(c, c, 1, pointwise, vb.pp(idx + 1))?, true));
            idx += 3;
        }
        let freq = cfg.num_mel_bins / s.pow(n_layers as u32);
        let out = candle_nn::linear(c * freq, cfg.hidden_size, out_vb)?;
        Ok(Self { convs, out })
    }

    /// (batch, frames, mel) → (batch, frames / 8, hidden)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.unsqueeze(1)?;
        for (conv, act) in &self.convs {
            x = conv.forward(&x)?;
            if *act {
                x = x.silu()?;
            }
        }
        let (b, c, t, f) = x.dims4()?;
        let x = x.transpose(1, 2)?.reshape((b, t, c * f))?;
        self.out.forward(&x)
    }
}

#[derive(Debug, Clone)]
struct SwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl SwiGlu {
    fn new(hidden: usize, inter: usize, bias: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear(hidden, inter, bias, vb.pp("gate_proj"))?,
            up: linear(hidden, inter, bias, vb.pp("up_proj"))?,
            down: linear(inter, hidden, bias, vb.pp("down_proj"))?,
        })
    }
}

impl Module for SwiGlu {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down
            .forward(&(self.gate.forward(x)?.silu()? * self.up.forward(x)?)?)
    }
}

/// Bidirectional self-attention with per-head QK RMSNorm before RoPE.
#[derive(Debug, Clone)]
struct EncoderAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    head_dim: usize,
}

impl EncoderAttention {
    fn new(cfg: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = h / cfg.num_attention_heads;
        Ok(Self {
            q: linear(h, h, false, vb.pp("linear_q"))?,
            k: linear(h, h, false, vb.pp("linear_k"))?,
            v: linear(h, h, false, vb.pp("linear_v"))?,
            o: linear(h, h, true, vb.pp("linear_out"))?,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            n_heads: cfg.num_attention_heads,
            head_dim,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Rotary) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let heads = |l: &Linear| l.forward(x)?.reshape((b, t, self.n_heads, self.head_dim));
        let q = rope.apply(&self.q_norm.forward(&heads(&self.q)?)?.transpose(1, 2)?, 0)?;
        let k = rope.apply(&self.k_norm.forward(&heads(&self.k)?)?.transpose(1, 2)?, 0)?;
        let v = heads(&self.v)?.transpose(1, 2)?;
        let y = attention(&q, &k, &v, None)?
            .transpose(1, 2)?
            .reshape((b, t, ()))?;
        self.o.forward(&y)
    }
}

/// Pointwise conv + GLU, depthwise conv, BatchNorm (inference), SiLU, pointwise conv.
#[derive(Debug, Clone)]
struct ConvModule {
    pw1: Linear,
    dw_weight: Tensor, // (channels, kernel)
    dw_bias: Tensor,
    bn_scale: Tensor,
    bn_shift: Tensor,
    pw2: Linear,
    kernel: usize,
}

impl ConvModule {
    fn new(cfg: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let c = cfg.hidden_size;
        let k = cfg.conv_kernel_size;
        // 1x1 convolutions are linear layers over channels.
        let pw = |name: &str, o: usize| -> Result<Linear> {
            let w = vb.pp(name).get((o, c, 1), "weight")?.squeeze(2)?;
            let b = vb.pp(name).get(o, "bias")?;
            Ok(Linear::new(w, Some(b)))
        };
        let bn = vb.pp("batch_norm");
        let mean = bn.get(c, "running_mean")?.to_dtype(DType::F32)?;
        let var = bn.get(c, "running_var")?.to_dtype(DType::F32)?;
        let w = bn.get(c, "weight")?.to_dtype(DType::F32)?;
        let b = bn.get(c, "bias")?.to_dtype(DType::F32)?;
        let scale = w.div(&(var + 1e-5)?.sqrt()?)?;
        let shift = (b - mean.mul(&scale)?)?;
        let dtype = vb.dtype();
        Ok(Self {
            pw1: pw("pointwise_conv1", 2 * c)?,
            dw_weight: vb
                .pp("depthwise_conv")
                .get((c, 1, k), "weight")?
                .squeeze(1)?,
            dw_bias: vb.pp("depthwise_conv").get(c, "bias")?,
            bn_scale: scale.to_dtype(dtype)?,
            bn_shift: shift.to_dtype(dtype)?,
            pw2: pw("pointwise_conv2", c)?,
            kernel: k,
        })
    }

    /// x: (batch, time, channels)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.pw1.forward(x)?;
        let c = x.dim(2)? / 2;
        let x = (x.narrow(2, 0, c)? * candle_nn::ops::sigmoid(&x.narrow(2, c, c)?)?)?;
        // Depthwise conv over time, as a sum of shifted copies: candle runs grouped convs
        // group by group, which is far too slow for 1280 groups.
        let t = x.dim(1)?;
        let pad = (self.kernel - 1) / 2;
        let xp = x.pad_with_zeros(1, pad, pad)?;
        let mut y = self.dw_bias.broadcast_as(x.shape())?.contiguous()?;
        for j in 0..self.kernel {
            let w = self.dw_weight.narrow(1, j, 1)?.squeeze(1)?;
            y = (y + xp.narrow(1, j, t)?.broadcast_mul(&w)?)?;
        }
        let y = y
            .broadcast_mul(&self.bn_scale)?
            .broadcast_add(&self.bn_shift)?
            .silu()?;
        self.pw2.forward(&y)
    }
}

#[derive(Debug, Clone)]
struct ConformerBlock {
    ff1: SwiGlu,
    attn: EncoderAttention,
    conv: ConvModule,
    ff2: SwiGlu,
    norm_ff1: RmsNorm,
    norm_attn: RmsNorm,
    norm_conv: RmsNorm,
    norm_ff2: RmsNorm,
    ff_scale: f64,
}

impl ConformerBlock {
    fn new(cfg: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let (h, eps) = (cfg.hidden_size, cfg.rms_norm_eps);
        Ok(Self {
            ff1: SwiGlu::new(h, cfg.intermediate_size, true, vb.pp("feed_forward1"))?,
            attn: EncoderAttention::new(cfg, vb.pp("self_attn"))?,
            conv: ConvModule::new(cfg, vb.pp("conv"))?,
            ff2: SwiGlu::new(h, cfg.intermediate_size, true, vb.pp("feed_forward2"))?,
            norm_ff1: RmsNorm::new(h, eps, vb.pp("norm_feed_forward1"))?,
            norm_attn: RmsNorm::new(h, eps, vb.pp("norm_self_att"))?,
            norm_conv: RmsNorm::new(h, eps, vb.pp("norm_conv"))?,
            norm_ff2: RmsNorm::new(h, eps, vb.pp("norm_feed_forward2"))?,
            ff_scale: cfg.feed_forward_residual_scale,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Rotary) -> Result<Tensor> {
        let x = (x + (self.ff1.forward(&self.norm_ff1.forward(x)?)? * self.ff_scale)?)?;
        let x = (&x + self.attn.forward(&self.norm_attn.forward(&x)?, rope)?)?;
        let x = (&x + self.conv.forward(&self.norm_conv.forward(&x)?)?)?;
        &x + (self.ff2.forward(&self.norm_ff2.forward(&x)?)? * self.ff_scale)?
    }
}

pub struct EncoderOutput {
    /// Final encoder states, (batch, frames, encoder hidden).
    pub hidden: Tensor,
    /// Output of block `word_timestamp_layer`, which the CTC head reads.
    pub timestamp_states: Tensor,
}

#[derive(Debug, Clone)]
pub struct Encoder {
    subsampler: Subsampler,
    blocks: Vec<ConformerBlock>,
    final_norm: RmsNorm,
    rope: Rotary,
    tap: usize,
}

impl Encoder {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let e = &cfg.encoder_config;
        let blocks = (0..e.num_hidden_layers)
            .map(|i| ConformerBlock::new(e, vb.pp(format!("layers.{i}"))))
            .collect::<Result<_>>()?;
        let head_dim = e.hidden_size / e.num_attention_heads;
        Ok(Self {
            subsampler: Subsampler::new(e, vb.pp("pre_encode"))?,
            blocks,
            final_norm: RmsNorm::new(e.hidden_size, e.rms_norm_eps, vb.pp("final_norm"))?,
            // Long enough for the 35 s chunks the processor makes, with plenty to spare.
            rope: Rotary::new(
                head_dim,
                8192,
                e.rope_parameters.rope_theta,
                vb.dtype(),
                vb.device(),
            )?,
            tap: cfg.alignment_head_config.word_timestamp_layer,
        })
    }

    /// features: (batch, frames, mel), normalized log-mel features.
    pub fn forward(&self, features: &Tensor) -> Result<EncoderOutput> {
        let mut x = self.subsampler.forward(features)?;
        let mut tapped = None;
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &self.rope)?;
            if i == self.tap {
                tapped = Some(x.clone());
            }
        }
        let hidden = self.final_norm.forward(&x)?;
        Ok(EncoderOutput {
            timestamp_states: tapped.unwrap_or_else(|| hidden.clone()),
            hidden,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Decoder

#[derive(Debug, Clone)]
struct SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    cache: Option<(Tensor, Tensor)>,
}

impl SelfAttention {
    fn new(cfg: &DecoderConfig, vb: VarBuilder) -> Result<Self> {
        let (h, d) = (cfg.hidden_size, cfg.head_dim);
        Ok(Self {
            q: linear(h, cfg.num_attention_heads * d, false, vb.pp("q_proj"))?,
            k: linear(h, cfg.num_key_value_heads * d, false, vb.pp("k_proj"))?,
            v: linear(h, cfg.num_key_value_heads * d, false, vb.pp("v_proj"))?,
            o: linear(cfg.num_attention_heads * d, h, false, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new(d, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(d, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            n_heads: cfg.num_attention_heads,
            n_kv: cfg.num_key_value_heads,
            head_dim: d,
            cache: None,
        })
    }

    fn forward(
        &mut self,
        x: &Tensor,
        start: usize,
        rope: &Rotary,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let q = self
            .q
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?;
        let k = self
            .k
            .forward(x)?
            .reshape((b, t, self.n_kv, self.head_dim))?;
        let v = self
            .v
            .forward(x)?
            .reshape((b, t, self.n_kv, self.head_dim))?
            .transpose(1, 2)?;
        let q = rope.apply(&self.q_norm.forward(&q)?.transpose(1, 2)?, start)?;
        let k = rope.apply(&self.k_norm.forward(&k)?.transpose(1, 2)?, start)?;
        let (k, v) = match &self.cache {
            Some((pk, pv)) => (
                Tensor::cat(&[pk, &k], 2)?,
                Tensor::cat(&[pv, &v.contiguous()?], 2)?,
            ),
            None => (k, v.contiguous()?),
        };
        self.cache = Some((k.clone(), v.clone()));
        let y = attention(&q, &k, &v, mask)?
            .transpose(1, 2)?
            .reshape((b, t, ()))?;
        self.o.forward(&y)
    }
}

#[derive(Debug, Clone)]
struct CrossAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    head_dim: usize,
    kv: Option<(Tensor, Tensor)>,
}

impl CrossAttention {
    fn new(cfg: &DecoderConfig, vb: VarBuilder) -> Result<Self> {
        let (h, d, n) = (cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads);
        Ok(Self {
            q: linear(h, n * d, false, vb.pp("q_proj"))?,
            k: linear(h, n * d, false, vb.pp("k_proj"))?,
            v: linear(h, n * d, false, vb.pp("v_proj"))?,
            o: linear(n * d, h, false, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new(d, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(d, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            n_heads: n,
            head_dim: d,
            kv: None,
        })
    }

    fn forward(&mut self, x: &Tensor, memory: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        if self.kv.is_none() {
            let s = memory.dim(1)?;
            let k = self
                .k
                .forward(memory)?
                .reshape((b, s, self.n_heads, self.head_dim))?;
            let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
            let v = self
                .v
                .forward(memory)?
                .reshape((b, s, self.n_heads, self.head_dim))?;
            self.kv = Some((k, v.transpose(1, 2)?.contiguous()?));
        }
        let (k, v) = self.kv.as_ref().unwrap();
        let q = self
            .q
            .forward(x)?
            .reshape((b, t, self.n_heads, self.head_dim))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let y = attention(&q, k, v, None)?
            .transpose(1, 2)?
            .reshape((b, t, ()))?;
        self.o.forward(&y)
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_norm: RmsNorm,
    self_attn: SelfAttention,
    cross_norm: RmsNorm,
    cross_attn: CrossAttention,
    ffn_norm: RmsNorm,
    ffn: SwiGlu,
}

impl DecoderLayer {
    fn new(cfg: &DecoderConfig, vb: VarBuilder) -> Result<Self> {
        let (h, eps) = (cfg.hidden_size, cfg.rms_norm_eps);
        Ok(Self {
            self_norm: RmsNorm::new(h, eps, vb.pp("self_norm"))?,
            self_attn: SelfAttention::new(cfg, vb.pp("self_attention"))?,
            cross_norm: RmsNorm::new(h, eps, vb.pp("cross_norm"))?,
            cross_attn: CrossAttention::new(cfg, vb.pp("cross_attention"))?,
            ffn_norm: RmsNorm::new(h, eps, vb.pp("ffn_norm"))?,
            ffn: SwiGlu::new(h, cfg.intermediate_size, false, vb.pp("ffn"))?,
        })
    }

    fn forward(
        &mut self,
        x: &Tensor,
        memory: &Tensor,
        start: usize,
        rope: &Rotary,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let x = (x + self
            .self_attn
            .forward(&self.self_norm.forward(x)?, start, rope, mask)?)?;
        let x = (&x
            + self
                .cross_attn
                .forward(&self.cross_norm.forward(&x)?, memory)?)?;
        &x + self.ffn.forward(&self.ffn_norm.forward(&x)?)?
    }
}

#[derive(Debug, Clone)]
pub struct Decoder {
    embed: Embedding,
    bridge: Linear,
    layers: Vec<DecoderLayer>,
    final_norm: RmsNorm,
    rope: Rotary,
    memory: Option<Tensor>,
    pos: usize,
}

impl Decoder {
    fn new(cfg: &DecoderConfig, enc_hidden: usize, vb: VarBuilder) -> Result<Self> {
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| DecoderLayer::new(cfg, vb.pp(format!("layers.{i}"))))
            .collect::<Result<_>>()?;
        let embed = candle_nn::embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb.pp("embedding.token_embedding"),
        )?;
        Ok(Self {
            embed,
            bridge: linear(enc_hidden, cfg.hidden_size, false, vb.pp("encoder_bridge"))?,
            layers,
            final_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("final_norm"))?,
            rope: Rotary::new(
                cfg.head_dim,
                cfg.max_position_embeddings,
                cfg.rope_parameters.rope_theta,
                vb.dtype(),
                vb.device(),
            )?,
            memory: None,
            pos: 0,
        })
    }

    /// Start decoding against new encoder states (clears every cache).
    pub fn reset(&mut self, encoder_hidden: &Tensor) -> Result<()> {
        self.memory = Some(self.bridge.forward(encoder_hidden)?);
        self.pos = 0;
        for l in &mut self.layers {
            l.self_attn.cache = None;
            l.cross_attn.kv = None;
        }
        Ok(())
    }

    /// Feed `tokens` (batch, n) after those already fed; returns logits (batch, n, vocab).
    pub fn forward(&mut self, tokens: &Tensor) -> Result<Tensor> {
        let memory = self.memory.clone().expect("Decoder::reset first");
        let t = tokens.dim(1)?;
        let pos = self.pos;
        let mask = if t > 1 {
            let m: Vec<f32> = (0..t)
                .flat_map(|i| {
                    (0..pos + t).map(move |j| if j > pos + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            Some(Tensor::from_vec(m, (t, pos + t), tokens.device())?.to_dtype(memory.dtype())?)
        } else {
            None
        };
        let mut x = self.embed.forward(tokens)?;
        for l in &mut self.layers {
            x = l.forward(&x, &memory, self.pos, &self.rope, mask.as_ref())?;
        }
        self.pos += t;
        let x = self.final_norm.forward(&x)?;
        // The output projection is tied to the token embedding.
        x.broadcast_matmul(&self.embed.embeddings().t()?)
    }
}

// ---------------------------------------------------------------------------------------------

pub struct CohereTranscribe {
    pub encoder: Encoder,
    pub decoder: Decoder,
    /// The CTC timestamp head, kept in f32.
    ctc_head: Linear,
    /// The checkpoint's mel filterbank, (n_mels, n_fft/2 + 1) row-major, and analysis window.
    mel_filters: Vec<f32>,
    window: Vec<f32>,
    pub config: Config,
    device: Device,
    dtype: DType,
}

impl CohereTranscribe {
    pub fn new(cfg: Config, vb: VarBuilder) -> Result<Self> {
        let encoder = Encoder::new(&cfg, vb.pp("encoder"))?;
        let decoder = Decoder::new(
            &cfg.decoder_config,
            cfg.encoder_config.hidden_size,
            vb.pp("transf_decoder._decoder"),
        )?;
        let a = &cfg.alignment_head_config;
        let head = vb.pp(format!("aux_ctc.heads.{}.net.1", a.word_timestamp_layer));
        let w = head
            .get((a.vocab_size, cfg.encoder_config.hidden_size, 1), "weight")?
            .squeeze(2)?;
        let b = head.get(a.vocab_size, "bias")?;
        let ctc_head = Linear::new(w.to_dtype(DType::F32)?, Some(b.to_dtype(DType::F32)?));
        let n_mels = cfg.encoder_config.num_mel_bins;
        let fb = vb.pp("preprocessor.featurizer");
        let mel_filters = fb
            .get((1, n_mels, audio::N_FFT / 2 + 1), "fb")?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let window = fb
            .get(audio::WIN_LENGTH, "window")?
            .to_dtype(DType::F32)?
            .to_vec1()?;
        Ok(Self {
            encoder,
            decoder,
            ctc_head,
            mel_filters,
            window,
            config: cfg,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// Normalized log-mel features for one chunk of 16 kHz mono audio (at most 35 s; see
    /// [`audio::split_chunks`]), as a (1, frames, n_mels) tensor in the model's dtype.
    pub fn features(&self, samples: &[f32]) -> Result<Tensor> {
        let n_mels = self.config.encoder_config.num_mel_bins;
        let (mel, frames) = audio::log_mel(samples, &self.mel_filters, n_mels, &self.window);
        Tensor::from_vec(mel, (1, frames, n_mels), &self.device)?.to_dtype(self.dtype)
    }

    /// CTC logits over the alignment vocabulary, (1, frames, classes), computed in f32.
    pub fn ctc_logits(&self, out: &EncoderOutput) -> Result<Tensor> {
        self.ctc_head
            .forward(&out.timestamp_states.to_dtype(DType::F32)?)
    }

    /// The CTC blank: the last class of the timestamp head.
    pub fn blank_id(&self) -> u32 {
        (self.config.alignment_head_config.vocab_size - 1) as u32
    }

    /// Greedy decoding from `prompt` (e.g. `▁<|startofcontext|><|startoftranscript|><|pnc|>
    /// <|verbatim|><|ja|>`) until end-of-text or `max_new_tokens`. Returns the new tokens,
    /// without the end-of-text token.
    pub fn generate(
        &mut self,
        encoder_hidden: &Tensor,
        prompt: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        self.decoder.reset(encoder_hidden)?;
        let eos = self.config.eos_token_id;
        let mut input = Tensor::new(prompt, &self.device)?.unsqueeze(0)?;
        let mut out = Vec::new();
        for _ in 0..max_new_tokens {
            let logits = self.decoder.forward(&input)?;
            let next = logits
                .i((0, logits.dim(1)? - 1))?
                .to_dtype(DType::F32)?
                .argmax(0)?
                .to_scalar::<u32>()?;
            if next == eos {
                break;
            }
            out.push(next);
            input = Tensor::new(&[next], &self.device)?.unsqueeze(0)?;
        }
        Ok(out)
    }
}
