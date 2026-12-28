use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{mistral, quantized_mistral};
use std::collections::HashMap;
use std::io::Cursor;

fn fixture() -> Result<(mistral::Config, HashMap<String, Tensor>)> {
    let cfg = mistral::Config {
        vocab_size: 64,
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        max_position_embeddings: 8,
        sliding_window: Some(1),
        ..mistral::Config::config_7b_v0_1(false)
    };
    // Uniform attention over one-hot values exposes exactly which tokens are visible.
    let eye = Tensor::eye(64, DType::F32, &Device::Cpu)?;
    let zero = Tensor::zeros((64, 64), DType::F32, &Device::Cpu)?;
    let norm = Tensor::ones(64, DType::F32, &Device::Cpu)?;
    let weights = HashMap::from([
        ("model.embed_tokens.weight".into(), eye.clone()),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            zero.clone(),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            zero.clone(),
        ),
        ("model.layers.0.self_attn.v_proj.weight".into(), eye.clone()),
        ("model.layers.0.self_attn.o_proj.weight".into(), eye.clone()),
        ("model.layers.0.mlp.gate_proj.weight".into(), zero.clone()),
        ("model.layers.0.mlp.up_proj.weight".into(), zero.clone()),
        ("model.layers.0.mlp.down_proj.weight".into(), zero),
        ("model.layers.0.input_layernorm.weight".into(), norm.clone()),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            norm.clone(),
        ),
        ("model.norm.weight".into(), norm),
        ("lm_head.weight".into(), eye),
    ]);
    Ok((cfg, weights))
}

fn check_window<M: Clone>(
    model: M,
    forward: impl Fn(&mut M, &Tensor, usize) -> Result<Tensor>,
) -> Result<()> {
    let ids = Tensor::new(&[[0u32, 0, 1, 2], [32, 32, 33, 34]], &Device::Cpu)?;
    for chunks in [&[2, 2][..], &[3, 1], &[1, 1, 1, 1]] {
        let mut cached = model.clone();
        let mut offset = 0;
        for &len in chunks {
            let chunk = ids.narrow(1, offset, len)?.contiguous()?;
            let actual = forward(&mut cached, &chunk, offset)?;
            offset += len;
            let prefix = ids.narrow(1, 0, offset)?.contiguous()?;
            let full = forward(&mut model.clone(), &prefix, 0)?;
            assert_eq!(full.dims(), &[2, 1, 64]);
            assert_eq!(actual.dims(), full.dims());
            let full = full.flatten_all()?.to_vec1::<f32>()?;
            if offset == 4 {
                // Token 0 has expired, but token 1 is still at the window boundary.
                assert_eq!(full[0], 0.);
                assert!(full[1] > 0.);
            }
            let actual = actual.flatten_all()?.to_vec1::<f32>()?;
            for (a, b) in full.iter().zip(actual) {
                assert!((a - b).abs() < 1e-5, "{chunks:?} at {offset}: {a} vs {b}");
            }
        }
    }
    Ok(())
}

#[test]
fn mistral_cached_window() -> Result<()> {
    let (cfg, weights) = fixture()?;
    let vb = VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu);
    check_window(mistral::Model::new(&cfg, vb)?, mistral::Model::forward)
}

#[test]
fn quantized_mistral_cached_window() -> Result<()> {
    let (cfg, weights) = fixture()?;
    let mut quantized = Vec::new();
    for (name, tensor) in &weights {
        let dtype = if tensor.rank() == 2 {
            GgmlDType::Q8_0
        } else {
            GgmlDType::F32
        };
        quantized.push((name.as_str(), QTensor::quantize(tensor, dtype)?));
    }
    let tensors: Vec<_> = quantized.iter().map(|(k, v)| (*k, v)).collect();
    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &[], &tensors)?;
    let vb = quantized_mistral::VarBuilder::from_gguf_buffer(buf.get_ref(), &Device::Cpu)?;
    check_window(
        quantized_mistral::Model::new(&cfg, vb)?,
        quantized_mistral::Model::forward,
    )
}
