//! Spark2_5: the dense decoder architecture behind the iFlytek Spark-X2.5 and
//! Spark-X2.6 series (X2.6 keeps the X2.5 architecture; gains come from post-training).
//!
//! Qwen3-style skeleton with a fused q/k/v projection, a per-head sigmoid output
//! gate, a 3:1 sliding-window / full-attention layer layout and per-layer-type
//! partial RoPE.

use crate::{
    models::glm4::EosTokenId,
    models::with_tracing::{linear_b, linear_no_bias, Linear, RmsNorm},
    utils::repeat_kv,
};
use candle::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{kv_cache::ConcatKvCache, Activation, VarBuilder};
use std::sync::Arc;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GateAct {
    #[default]
    Sigmoid,
    Silu,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct RopeParams {
    #[serde(default)]
    pub rope_type: Option<String>,
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
}

fn default_partial_rotary_factor() -> f32 {
    1.0
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct RopeParameters {
    pub sliding_attention: RopeParams,
    pub full_attention: RopeParams,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            sliding_attention: RopeParams {
                rope_type: None,
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
            },
            full_attention: RopeParams {
                rope_type: None,
                rope_theta: 5_000_000.0,
                partial_rotary_factor: 0.25,
            },
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub hidden_act: Activation,
    #[serde(default)]
    pub attention_bias: bool,
    pub sliding_window: Option<usize>,
    pub layer_types: Option<Vec<String>>,
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default = "default_true")]
    pub headwise_attn_output_gate: bool,
    #[serde(default)]
    pub gate_attn_act_mode: GateAct,
    pub eos_token_id: Option<EosTokenId>,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        match &self.layer_types {
            Some(types) => types[layer_idx] == "full_attention",
            None => (layer_idx + 1).is_multiple_of(4),
        }
    }

    fn rope_params(&self, full_attention: bool) -> RopeParams {
        let params = self.rope_parameters.clone().unwrap_or_default();
        if full_attention {
            params.full_attention
        } else {
            params.sliding_attention
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RotaryEmbedding {
    inv_freq: Tensor,
    rotary_dim: usize,
    device: Device,
}

impl RotaryEmbedding {
    pub(crate) fn new(params: &RopeParams, head_dim: usize, dev: &Device) -> Result<Self> {
        if let Some(rope_type) = &params.rope_type {
            if rope_type != "default" {
                candle::bail!("unsupported rope_type {rope_type} for spark2_5")
            }
        }
        let rotary_dim = (head_dim as f32 * params.partial_rotary_factor) as usize;
        // Frequency denominator is the rotary dim, honoring partial_rotary_factor.
        let inv_freq: Vec<_> = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1f32 / params.rope_theta.powf(i as f64 / rotary_dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        Ok(Self {
            inv_freq,
            rotary_dim,
            device: dev.clone(),
        })
    }

    /// Rotate the first `rotary_dim` dims in fp32; remaining dims pass through.
    pub(crate) fn apply(&self, xs: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, _, seq_len, head_dim) = xs.dims4()?;
        let t = Tensor::arange(offset as u32, (offset + seq_len) as u32, &self.device)?
            .to_dtype(DType::F32)?
            .reshape((seq_len, 1))?;
        let freqs = t.matmul(&self.inv_freq)?;
        let cos = freqs.cos()?.contiguous()?;
        let sin = freqs.sin()?.contiguous()?;
        let xs_rot = xs
            .narrow(D::Minus1, 0, self.rotary_dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let xs_rot = candle_nn::rotary_emb::rope(&xs_rot, &cos, &sin)?.to_dtype(xs.dtype())?;
        if self.rotary_dim == head_dim {
            return Ok(xs_rot);
        }
        let xs_pass = xs.narrow(D::Minus1, self.rotary_dim, head_dim - self.rotary_dim)?;
        Tensor::cat(&[&xs_rot, &xs_pass], D::Minus1)?.contiguous()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    act_fn: Activation,
}

impl Mlp {
    pub(crate) fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
            act_fn: cfg.hidden_act,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let lhs = x.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = x.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Attention {
    q_k_v_proj: Linear,
    g_proj: Option<Linear>,
    out_proj: Linear,
    gate_act: GateAct,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    kv_cache: ConcatKvCache,
}

impl Attention {
    pub(crate) fn new(
        cfg: &Config,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let q_k_v_proj = linear_b(
            cfg.hidden_size,
            q_dim + 2 * kv_dim,
            cfg.attention_bias,
            vb.pp("q_k_v_proj"),
        )?;
        let g_proj = if cfg.headwise_attn_output_gate {
            Some(linear_b(
                cfg.hidden_size,
                num_heads,
                cfg.attention_bias,
                vb.pp("g_proj"),
            )?)
        } else {
            None
        };
        let out_proj = linear_b(
            q_dim,
            cfg.hidden_size,
            cfg.attention_bias,
            vb.pp("out_proj"),
        )?;

        Ok(Self {
            q_k_v_proj,
            g_proj,
            out_proj,
            gate_act: cfg.gate_attn_act_mode,
            num_heads,
            num_kv_heads,
            num_kv_groups: num_heads / num_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            rotary_emb,
            kv_cache: ConcatKvCache::new(2),
        })
    }

    pub(crate) fn forward(
        &mut self,
        x: &Tensor,
        attn_mask: Option<&Tensor>,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;

        // Fused q/k/v projection, split in q|k|v order.
        let qkv = self.q_k_v_proj.forward(x)?;
        let q = qkv.narrow(D::Minus1, 0, self.q_dim)?;
        let k = qkv.narrow(D::Minus1, self.q_dim, self.kv_dim)?;
        let v = qkv.narrow(D::Minus1, self.q_dim + self.kv_dim, self.kv_dim)?;

        let q = q
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = self.rotary_emb.apply(&q, offset)?;
        let k = self.rotary_emb.apply(&k, offset)?;

        let (k, v) = self.kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let k = repeat_kv(k, self.num_kv_groups)?;
        let v = repeat_kv(v, self.num_kv_groups)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        if let Some(m) = attn_mask {
            scores = scores.broadcast_add(m)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?;

        // Per-head output gate, computed in fp32 from the layer input.
        let ctx = match &self.g_proj {
            Some(g_proj) => {
                let gate = g_proj.forward(x)?.to_dtype(DType::F32)?;
                let gate = match self.gate_act {
                    GateAct::Sigmoid => candle_nn::ops::sigmoid(&gate)?,
                    GateAct::Silu => gate.silu()?,
                };
                let gate = gate.to_dtype(ctx.dtype())?.transpose(1, 2)?.unsqueeze(3)?;
                ctx.broadcast_mul(&gate)?
            }
            None => ctx,
        };

        ctx.transpose(1, 2)?
            .reshape((b, l, self.q_dim))?
            .apply(&self.out_proj)
    }

    pub(crate) fn clear_kv_cache(&mut self) {
        self.kv_cache.reset();
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl DecoderLayer {
    fn new(cfg: &Config, rotary: Arc<RotaryEmbedding>, vb: VarBuilder) -> Result<Self> {
        let self_attn = Attention::new(cfg, rotary, vb.pp("self_attn"))?;
        let mlp = Mlp::new(cfg, vb.pp("mlp"))?;
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn forward(&mut self, x: &Tensor, mask: Option<&Tensor>, offset: usize) -> Result<Tensor> {
        let h = self.input_layernorm.forward(x)?;
        let h = self.self_attn.forward(&h, mask, offset)?;
        let x = (x + h)?;
        let h = self.post_attention_layernorm.forward(&x)?;
        let h = h.apply(&self.mlp)?;
        x + h
    }

    fn clear_kv_cache(&mut self) {
        self.self_attn.clear_kv_cache();
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    embedding: candle_nn::Embedding,
    layers: Vec<DecoderLayer>,
    layer_is_full: Vec<bool>,
    sliding_window: Option<usize>,
    norm: RmsNorm,
    device: Device,
    dtype: DType,
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let embedding =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("model.embedding"))?;
        let head_dim = cfg.head_dim();
        let sliding_rope = Arc::new(RotaryEmbedding::new(
            &cfg.rope_params(false),
            head_dim,
            vb.device(),
        )?);
        let full_rope = Arc::new(RotaryEmbedding::new(
            &cfg.rope_params(true),
            head_dim,
            vb.device(),
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_is_full = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb.pp("model.layers");
        for i in 0..cfg.num_hidden_layers {
            let is_full = cfg.is_full_attention(i);
            let rotary = if is_full { &full_rope } else { &sliding_rope };
            layers.push(DecoderLayer::new(cfg, rotary.clone(), vb_l.pp(i))?);
            layer_is_full.push(is_full);
        }
        Ok(Self {
            embedding,
            layers,
            layer_is_full,
            sliding_window: cfg.sliding_window,
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model.norm"))?,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_b, l) = input.dims2()?;
        let mut h = self.embedding.forward(input)?;

        let full_mask = if l > 1 {
            Some(crate::utils::build_additive_causal_mask(
                l,
                offset,
                None,
                &self.device,
                self.dtype,
            )?)
        } else {
            None
        };
        // Sliding layers need a mask even at l == 1 to hide out-of-window cached KV.
        let sliding_mask = match self.sliding_window {
            Some(w) => Some(crate::utils::build_additive_causal_mask(
                l,
                offset,
                Some(w),
                &self.device,
                self.dtype,
            )?),
            None => full_mask.clone(),
        };

        for (i, layer) in self.layers.iter_mut().enumerate() {
            let mask = if self.layer_is_full[i] {
                full_mask.as_ref()
            } else {
                sliding_mask.as_ref()
            };
            h = layer.forward(&h, mask, offset)?;
        }
        self.norm.forward(&h)
    }

    pub fn clear_kv_cache(&mut self) {
        for l in &mut self.layers {
            l.clear_kv_cache();
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelForCausalLM {
    base: Model,
    lm_head: Linear,
}

impl ModelForCausalLM {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let base = Model::new(cfg, vb.clone())?;
        let lm_head = if cfg.tie_word_embeddings {
            Linear::from_weights(base.embedding.embeddings().clone(), None)
        } else {
            linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };
        Ok(Self { base, lm_head })
    }

    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let (_, l) = input.dims2()?;
        self.base
            .forward(input, offset)?
            .narrow(1, l - 1, 1)?
            .apply(&self.lm_head)
    }

    pub fn clear_kv_cache(&mut self) {
        self.base.clear_kv_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_config() -> Config {
        serde_json::from_str(
            r#"{
                "vocab_size": 32,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "hidden_act": "gelu",
                "sliding_window": 4,
                "eos_token_id": 1
            }"#,
        )
        .unwrap()
    }

    fn random_vb(cfg: &Config, dev: &Device) -> Result<VarBuilder<'static>> {
        fn add<S: Into<candle::Shape>>(
            ts: &mut HashMap<String, Tensor>,
            name: String,
            shape: S,
            dev: &Device,
        ) -> Result<()> {
            ts.insert(name, Tensor::rand(0f32, 1f32, shape, dev)?);
            Ok(())
        }
        let mut ts = HashMap::new();
        add(
            &mut ts,
            "model.embedding.weight".into(),
            (cfg.vocab_size, cfg.hidden_size),
            dev,
        )?;
        add(&mut ts, "model.norm.weight".into(), (cfg.hidden_size,), dev)?;
        let head_dim = cfg.head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_kv_heads() * head_dim;
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            add(
                &mut ts,
                format!("{p}.self_attn.q_k_v_proj.weight"),
                (q_dim + 2 * kv_dim, cfg.hidden_size),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.self_attn.g_proj.weight"),
                (cfg.num_attention_heads, cfg.hidden_size),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.self_attn.out_proj.weight"),
                (cfg.hidden_size, q_dim),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.mlp.gate_proj.weight"),
                (cfg.intermediate_size, cfg.hidden_size),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.mlp.up_proj.weight"),
                (cfg.intermediate_size, cfg.hidden_size),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.mlp.down_proj.weight"),
                (cfg.hidden_size, cfg.intermediate_size),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.input_layernorm.weight"),
                (cfg.hidden_size,),
                dev,
            )?;
            add(
                &mut ts,
                format!("{p}.post_attention_layernorm.weight"),
                (cfg.hidden_size,),
                dev,
            )?;
        }
        Ok(VarBuilder::from_tensors(ts, DType::F32, dev))
    }

    #[test]
    fn checkpoint_config_parses() {
        // config.json of XHToken/Spark-X2.6-1.7B (identical to Spark-X2.5-1.7B).
        let cfg: Config = serde_json::from_str(
            r#"{
                "architectures": ["Spark2_5ForCausalLM"],
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "dtype": "bfloat16",
                "eos_token_id": 1,
                "gate_attn_act_mode": "sigmoid",
                "head_dim": 256,
                "headwise_attn_output_gate": true,
                "hidden_act": "gelu",
                "hidden_size": 2048,
                "initializer_range": 0.0221,
                "intermediate_size": 6656,
                "max_position_embeddings": 1048576,
                "mlp_bias": false,
                "model_type": "spark2_5",
                "num_attention_heads": 8,
                "num_hidden_layers": 28,
                "num_key_value_heads": 2,
                "pad_token_id": 2,
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
                    "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000}
                },
                "sliding_window": 512,
                "tie_word_embeddings": true,
                "use_cache": true,
                "vocab_size": 131072
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.head_dim(), 256);
        assert_eq!(cfg.num_kv_heads(), 2);
        assert_eq!(cfg.sliding_window, Some(512));
        assert!(cfg.is_full_attention(3));
        assert!(!cfg.is_full_attention(26));
        assert!(cfg.is_full_attention(27));
        assert_eq!(cfg.rope_params(true).rope_theta, 5_000_000.0);
        assert_eq!(cfg.rope_params(false).partial_rotary_factor, 1.0);
        assert_eq!(cfg.gate_attn_act_mode, GateAct::Sigmoid);
        assert!(matches!(cfg.eos_token_id, Some(EosTokenId::Single(1))));
    }

    #[test]
    fn checkpoint_config_4b_parses() {
        // config.json of XHToken/Spark-X2.6-4B (identical to Spark-X2.5-4B):
        // same architecture as 1.7B, only dimensions differ.
        let cfg: Config = serde_json::from_str(
            r#"{
                "architectures": ["Spark2_5ForCausalLM"],
                "attention_bias": false,
                "eos_token_id": 1,
                "gate_attn_act_mode": "sigmoid",
                "head_dim": 256,
                "headwise_attn_output_gate": true,
                "hidden_act": "gelu",
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "max_position_embeddings": 1048576,
                "model_type": "spark2_5",
                "num_attention_heads": 16,
                "num_hidden_layers": 36,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-06,
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
                    "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000}
                },
                "sliding_window": 512,
                "tie_word_embeddings": true,
                "vocab_size": 131072
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.head_dim(), 256);
        assert_eq!(cfg.num_kv_heads(), 4);
        assert_eq!(cfg.num_hidden_layers, 36);
        // Default layer pattern matches the checkpoint's explicit layer_types.
        assert!(cfg.is_full_attention(35));
        assert!(!cfg.is_full_attention(34));
        assert_eq!(cfg.rope_params(true).partial_rotary_factor, 0.25);
    }

    #[test]
    fn config_defaults_match_hf() {
        let cfg = tiny_config();
        // layer_types default: full attention every 4th layer.
        assert!(!cfg.is_full_attention(0));
        assert!(cfg.is_full_attention(3));
        let sliding = cfg.rope_params(false);
        assert_eq!(sliding.rope_theta, 10_000.0);
        assert_eq!(sliding.partial_rotary_factor, 1.0);
        let full = cfg.rope_params(true);
        assert_eq!(full.rope_theta, 5_000_000.0);
        assert_eq!(full.partial_rotary_factor, 0.25);
        assert!(cfg.headwise_attn_output_gate);
        assert_eq!(cfg.gate_attn_act_mode, GateAct::Sigmoid);
        assert_eq!(cfg.num_kv_heads(), 2);
        assert_eq!(cfg.head_dim(), 8);
    }

    #[test]
    fn partial_rope_matches_reference_math() -> Result<()> {
        let dev = Device::Cpu;
        let params = RopeParams {
            rope_type: None,
            rope_theta: 5_000_000.0,
            partial_rotary_factor: 0.25,
        };
        let head_dim = 8;
        let rope = RotaryEmbedding::new(&params, head_dim, &dev)?;
        assert_eq!(rope.rotary_dim, 2);
        let xs = Tensor::rand(0f32, 1f32, (1, 1, 3, head_dim), &dev)?;
        let out = rope.apply(&xs, 5)?;
        // Reference: rotate the first rotary_dim dims with rotate_half in fp32,
        // inv_freq denominator = rotary_dim; remaining dims pass through.
        let rotary_dim = 2;
        let inv_freq: Vec<f32> = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1f32 / 5_000_000f64.powf(i as f64 / rotary_dim as f64) as f32)
            .collect();
        let xs_v = xs.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        let out_v = out.squeeze(0)?.squeeze(0)?.to_vec2::<f32>()?;
        for (t, pos) in (5..8).enumerate() {
            for (k, &f) in inv_freq.iter().enumerate() {
                let angle = pos as f32 * f;
                let (x0, x1) = (xs_v[t][2 * k], xs_v[t][2 * k + 1]);
                // rotate_half on a 2-dim slice: [x0, x1] -> [-x1, x0]
                let expect0 = x0 * angle.cos() - x1 * angle.sin();
                let expect1 = x1 * angle.cos() + x0 * angle.sin();
                assert!((out_v[t][2 * k] - expect0).abs() < 1e-5);
                assert!((out_v[t][2 * k + 1] - expect1).abs() < 1e-5);
            }
            for d in rotary_dim..head_dim {
                assert_eq!(out_v[t][d], xs_v[t][d]);
            }
        }
        Ok(())
    }

    #[test]
    fn incremental_decode_matches_full_replay() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = tiny_config();
        let vb = random_vb(&cfg, &dev)?;
        let mut model = ModelForCausalLM::new(&cfg, vb)?;
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        let input = Tensor::new(&tokens[..], &dev)?.unsqueeze(0)?;
        let full = model.forward(&input, 0)?;
        model.clear_kv_cache();
        let prefix = Tensor::new(&tokens[..6], &dev)?.unsqueeze(0)?;
        model.forward(&prefix, 0)?;
        let mut incremental = None;
        for (i, &t) in tokens[6..].iter().enumerate() {
            let step = Tensor::new(&[t], &dev)?.unsqueeze(0)?;
            incremental = Some(model.forward(&step, 6 + i)?);
        }
        let a = full.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?;
        let b = incremental
            .unwrap()
            .squeeze(0)?
            .squeeze(0)?
            .to_vec1::<f32>()?;
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-4, "logits diverged: {x} vs {y}");
        }
        Ok(())
    }
}
