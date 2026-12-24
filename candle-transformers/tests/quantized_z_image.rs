//! The quantized Z-Image model against the one that isn't quantized, on small random weights.

use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{DType, Device, Result, Tensor};
use candle_nn::{Activation, VarBuilder};
use candle_transformers::models::quantized_z_image as quantized;
use candle_transformers::models::z_image::{
    Config, TextEncoderConfig, ZImageTextEncoder, ZImageTransformer2DModel,
};
use candle_transformers::quantized_var_builder;
use std::collections::HashMap;

/// Weights of both models: the same numbers, under the names that each has for them.
struct Weights {
    dense: HashMap<String, Tensor>,
    gguf: Vec<(String, QTensor)>,
    dtype: GgmlDType,
    state: u32,
}

impl Weights {
    fn new(dtype: GgmlDType) -> Self {
        Self {
            dense: HashMap::new(),
            gguf: vec![],
            dtype,
            state: 42,
        }
    }

    /// Uniform numbers in [-1, 1).
    fn random(&mut self, shape: &[usize]) -> Result<Tensor> {
        let data: Vec<f32> = (0..shape.iter().product())
            .map(|_| {
                self.state ^= self.state << 13;
                self.state ^= self.state >> 17;
                self.state ^= self.state << 5;
                (self.state >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu)
    }

    /// Adds a tensor to the GGUF file and returns the numbers that its bits stand for.
    fn add(&mut self, name: String, tensor: &Tensor, dtype: GgmlDType) -> Result<Tensor> {
        let tensor = QTensor::quantize(tensor, dtype)?;
        let dense = tensor.dequantize(&Device::Cpu)?;
        self.gguf.push((name, tensor));
        Ok(dense)
    }

    /// The weight of a linear layer from `from` to `to` features, in the GGUF file only.
    fn matrix(&mut self, gguf: &str, [to, from]: [usize; 2], dtype: GgmlDType) -> Result<Tensor> {
        let weight = (self.random(&[to, from])? * (3.0 / from as f64).sqrt())?;
        self.add(format!("{gguf}.weight"), &weight, dtype)
    }

    fn linear(&mut self, gguf: &str, dense: &str, size: [usize; 2]) -> Result<()> {
        let weight = self.matrix(gguf, size, self.dtype)?;
        self.dense.insert(format!("{dense}.weight"), weight);
        Ok(())
    }

    fn bias(&mut self, gguf: &str, dense: &str, size: usize) -> Result<()> {
        let bias = (self.random(&[size])? * 0.25)?;
        let bias = self.add(format!("{gguf}.bias"), &bias, GgmlDType::F32)?;
        self.dense.insert(format!("{dense}.bias"), bias);
        Ok(())
    }

    /// A linear layer that no published file has quantized.
    fn embedder(&mut self, gguf: &str, dense: &str, size: [usize; 2]) -> Result<()> {
        let weight = self.matrix(gguf, size, GgmlDType::F32)?;
        self.dense.insert(format!("{dense}.weight"), weight);
        self.bias(gguf, dense, size[0])
    }

    fn norm(&mut self, gguf: &str, dense: &str, size: usize) -> Result<()> {
        let weight = ((self.random(&[size])? * 0.5)? + 1.0)?;
        let weight = self.add(format!("{gguf}.weight"), &weight, GgmlDType::F32)?;
        self.dense.insert(format!("{dense}.weight"), weight);
        Ok(())
    }

    fn build(self) -> Result<(VarBuilder<'static>, quantized_var_builder::VarBuilder)> {
        let mut file = std::io::Cursor::new(vec![]);
        let tensors: Vec<_> = self.gguf.iter().map(|(n, t)| (n.as_str(), t)).collect();
        gguf_file::write(&mut file, &[], &tensors)?;
        let dense = VarBuilder::from_tensors(self.dense, DType::F32, &Device::Cpu);
        let gguf =
            quantized_var_builder::VarBuilder::from_gguf_buffer(&file.into_inner(), &Device::Cpu)?;
        Ok((dense, gguf))
    }
}

fn transformer_config() -> Config {
    Config {
        in_channels: 4,
        dim: 96,
        n_layers: 2,
        n_refiner_layers: 1,
        // More than one chunk of heads.
        n_heads: 6,
        n_kv_heads: 6,
        cap_feat_dim: 64,
        axes_dims: vec![4, 6, 6],
        ..Config::z_image_turbo()
    }
}

fn transformer_weights(cfg: &Config, dtype: GgmlDType) -> Result<Weights> {
    let (dim, hidden, head) = (cfg.dim, cfg.hidden_dim(), cfg.head_dim());
    let patch = 4 * cfg.in_channels;
    let mut w = Weights::new(dtype);
    w.embedder("t_embedder.mlp.0", "t_embedder.mlp.0", [1024, 256])?;
    w.embedder("t_embedder.mlp.2", "t_embedder.mlp.2", [dim, 1024])?;
    w.embedder("x_embedder", "all_x_embedder.2-1", [dim, patch])?;
    w.norm("cap_embedder.0", "cap_embedder.0", cfg.cap_feat_dim)?;
    w.embedder("cap_embedder.1", "cap_embedder.1", [dim, cfg.cap_feat_dim])?;
    for name in ["linear", "adaLN_modulation.1"] {
        let to = if name == "linear" { patch } else { dim };
        let (gguf, dense) = ("final_layer", "all_final_layer.2-1");
        w.embedder(
            &format!("{gguf}.{name}"),
            &format!("{dense}.{name}"),
            [to, dim],
        )?;
    }
    for name in ["x_pad_token", "cap_pad_token"] {
        let token = w.random(&[1, dim])?;
        w.dense.insert(name.to_string(), token);
    }
    for (group, len, modulation) in [
        ("noise_refiner", cfg.n_refiner_layers, true),
        ("context_refiner", cfg.n_refiner_layers, false),
        ("layers", cfg.n_layers, true),
    ] {
        for i in 0..len {
            let block = format!("{group}.{i}");
            let qkv = w.matrix(&format!("{block}.attention.qkv"), [3 * dim, dim], dtype)?;
            for (name, part) in ["to_q", "to_k", "to_v"].iter().zip(qkv.chunk(3, 0)?) {
                w.dense
                    .insert(format!("{block}.attention.{name}.weight"), part);
            }
            let mut linear = |gguf: &str, dense: &str, size| {
                w.linear(
                    &format!("{block}.{gguf}"),
                    &format!("{block}.{dense}"),
                    size,
                )
            };
            linear("attention.out", "attention.to_out.0", [dim, dim])?;
            linear("feed_forward.w1", "feed_forward.w1", [hidden, dim])?;
            linear("feed_forward.w2", "feed_forward.w2", [dim, hidden])?;
            linear("feed_forward.w3", "feed_forward.w3", [hidden, dim])?;
            if modulation {
                let name = format!("{block}.adaLN_modulation.0");
                w.linear(&name, &name, [4 * dim, dim])?;
                w.bias(&name, &name, 4 * dim)?;
            }
            for (gguf, dense, size) in [
                ("attention.q_norm", "attention.norm_q", head),
                ("attention.k_norm", "attention.norm_k", head),
                ("attention_norm1", "attention_norm1", dim),
                ("attention_norm2", "attention_norm2", dim),
                ("ffn_norm1", "ffn_norm1", dim),
                ("ffn_norm2", "ffn_norm2", dim),
            ] {
                w.norm(
                    &format!("{block}.{gguf}"),
                    &format!("{block}.{dense}"),
                    size,
                )?;
            }
        }
    }
    Ok(w)
}

fn encoder_config() -> TextEncoderConfig {
    TextEncoderConfig {
        vocab_size: 50,
        hidden_size: 64,
        intermediate_size: 96,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        attention_bias: false,
        hidden_act: Activation::Silu,
        max_position_embeddings: 64,
    }
}

fn encoder_weights(cfg: &TextEncoderConfig, dtype: GgmlDType) -> Result<Weights> {
    let (size, inner, head) = (cfg.hidden_size, cfg.intermediate_size, cfg.head_dim);
    let q = cfg.num_attention_heads * head;
    let kv = cfg.num_key_value_heads * head;
    let mut w = Weights::new(dtype);
    w.linear("token_embd", "model.embed_tokens", [cfg.vocab_size, size])?;
    for i in 0..cfg.num_hidden_layers {
        for (gguf, dense, size) in [
            ("attn_q", "self_attn.q_proj", [q, size]),
            ("attn_k", "self_attn.k_proj", [kv, size]),
            ("attn_v", "self_attn.v_proj", [kv, size]),
            ("attn_output", "self_attn.o_proj", [size, q]),
            ("ffn_gate", "mlp.gate_proj", [inner, size]),
            ("ffn_up", "mlp.up_proj", [inner, size]),
            ("ffn_down", "mlp.down_proj", [size, inner]),
        ] {
            w.linear(
                &format!("blk.{i}.{gguf}"),
                &format!("model.layers.{i}.{dense}"),
                size,
            )?;
        }
        for (gguf, dense, size) in [
            ("attn_q_norm", "self_attn.q_norm", head),
            ("attn_k_norm", "self_attn.k_norm", head),
            ("attn_norm", "input_layernorm", size),
            ("ffn_norm", "post_attention_layernorm", size),
        ] {
            w.norm(
                &format!("blk.{i}.{gguf}"),
                &format!("model.layers.{i}.{dense}"),
                size,
            )?;
        }
    }
    Ok(w)
}

/// The largest difference, as a share of the largest number expected.
fn off(actual: &Tensor, expected: &Tensor) -> Result<f32> {
    assert_eq!(actual.dims(), expected.dims());
    let largest = |t: &Tensor| t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>();
    Ok(largest(&(actual - expected)?)? / largest(expected)?)
}

/// `F32` leaves the weights as they are. With `Q8_0` the matmul kernels also round the other
/// factor to 8 bits.
const DTYPES: [(GgmlDType, f32); 2] = [(GgmlDType::F32, 1e-5), (GgmlDType::Q8_0, 0.05)];

#[test]
fn transformer_matches_the_dense_one() -> Result<()> {
    let cfg = transformer_config();
    for (dtype, tolerance) in DTYPES {
        let mut weights = transformer_weights(&cfg, dtype)?;
        let latents = weights.random(&[2, 4, 1, 6, 10])?;
        let cap_feats = weights.random(&[2, 7, cfg.cap_feat_dim])?;
        let t = Tensor::new(&[0.3f32, 0.8], &Device::Cpu)?;
        let (dense, gguf) = weights.build()?;
        let dense = ZImageTransformer2DModel::new(&cfg, dense)?;
        let quantized = quantized::ZImageTransformer2DModel::new(&cfg, gguf)?;

        let full = Tensor::ones((2, 7), DType::U8, &Device::Cpu)?;
        let padded = Tensor::new(
            &[[1u8, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]],
            &Device::Cpu,
        )?;
        for mask in [&full, &padded] {
            let expected = dense.forward(&latents, &t, &cap_feats, mask)?;
            let actual = quantized.forward(&latents, &t, &cap_feats, mask)?;
            let off = off(&actual, &expected)?;
            assert!(off < tolerance, "{dtype:?}: {off}");
        }
    }
    Ok(())
}

#[test]
fn text_encoder_matches_the_dense_one() -> Result<()> {
    let cfg = encoder_config();
    for (dtype, tolerance) in DTYPES {
        let (dense, gguf) = encoder_weights(&cfg, dtype)?.build()?;
        let dense = ZImageTextEncoder::new(&cfg, dense)?;
        let quantized = quantized::ZImageTextEncoder::new(&cfg, gguf)?;

        let ids = Tensor::new(&[[3u32, 14, 15, 9, 26], [5, 35, 8, 9, 7]], &Device::Cpu)?;
        let off = off(&quantized.forward(&ids)?, &dense.forward(&ids)?)?;
        assert!(off < tolerance, "{dtype:?}: {off}");
    }
    Ok(())
}
