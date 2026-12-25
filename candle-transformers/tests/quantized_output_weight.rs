//! Regression tests for https://github.com/huggingface/candle/issues/4349
//!
//! The quantized loaders fall back to `token_embd.weight` (tied embeddings) when
//! `output.weight` is missing. That fallback must only happen when the tensor is
//! absent: any other error while loading `output.weight` has to be reported,
//! otherwise the model silently uses the wrong lm_head and generates garbage.
//!
//! The models are built with zero blocks so only the embedding, the final norm
//! and the output projection are loaded.

use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{Device, Result, Tensor};
use std::io::Cursor;

const VOCAB: usize = 8;
const HIDDEN: usize = 8;

#[derive(Clone, Copy)]
enum Output {
    /// `output.weight` is present and readable.
    Present,
    /// `output.weight` is listed in the header but its data cannot be read.
    Corrupt,
    /// `output.weight` is not in the file (tied embeddings).
    Absent,
    /// `output.weight` is unreadable and a valid `lm_head.weight` is also
    /// present (lfm2 accepts several candidate names for the output).
    CorruptWithLmHead,
}

fn metadata() -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value::{Array, String as S, F32, U32};
    let mut md = vec![
        (
            "general.architecture".to_string(),
            S("qwen3moe".to_string()),
        ),
        ("general.dtype".to_string(), U32(0)),
    ];
    for arch in [
        "llama", "qwen2", "qwen3", "qwen3moe", "glm4", "gemma3", "lfm2",
    ] {
        let kv = |k: &str, v: gguf_file::Value| (format!("{arch}.{k}"), v);
        md.extend([
            kv("attention.head_count", U32(2)),
            kv("attention.head_count_kv", U32(2)),
            kv("attention.key_length", U32(4)),
            kv("attention.value_length", U32(4)),
            kv("attention.layer_norm_rms_epsilon", F32(1e-6)),
            kv("attention.sliding_window", U32(16)),
            kv("block_count", U32(0)),
            kv("embedding_length", U32(HIDDEN as u32)),
            kv("context_length", U32(16)),
            kv("rope.dimension_count", U32(4)),
            kv("rope.freq_base", F32(10000.)),
            kv("expert_feed_forward_length", U32(8)),
            kv("expert_count", U32(2)),
            kv("expert_used_count", U32(1)),
            kv("shortconv.l_cache", U32(3)),
        ]);
    }
    // lfm2 reads head_count_kv as a per-layer list.
    md.retain(|(k, _)| k != "lfm2.attention.head_count_kv");
    md.push((
        "lfm2.attention.head_count_kv".to_string(),
        Array(vec![U32(2)]),
    ));
    md
}

/// Builds a tiny GGUF file in memory and returns its parsed content and bytes.
fn build(output: Output) -> Result<(gguf_file::Content, Cursor<Vec<u8>>)> {
    let dev = Device::Cpu;
    let q = |t: Tensor| QTensor::quantize(&t, GgmlDType::F32);
    let token_embd =
        q(Tensor::arange(0f32, (VOCAB * HIDDEN) as f32, &dev)?.reshape((VOCAB, HIDDEN))?)?;
    let output_norm = q(Tensor::ones(HIDDEN, candle::DType::F32, &dev)?)?;
    let output_w = q(Tensor::ones((VOCAB, HIDDEN), candle::DType::F32, &dev)?)?;

    let mut tensors = vec![
        ("token_embd.weight", &token_embd),
        ("output_norm.weight", &output_norm),
    ];
    if !matches!(output, Output::Absent) {
        tensors.push(("output.weight", &output_w));
    }
    if let Output::CorruptWithLmHead = output {
        tensors.push(("lm_head.weight", &output_w));
    }
    let md = metadata();
    let md: Vec<(&str, &gguf_file::Value)> = md.iter().map(|(k, v)| (k.as_str(), v)).collect();

    let mut buf = Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &md, &tensors)?;
    buf.set_position(0);
    let mut content = gguf_file::Content::read(&mut buf)?;
    if let Output::Corrupt | Output::CorruptWithLmHead = output {
        // Point the tensor past the end of the file so reading it fails, the
        // same way a device allocation failure or an IO error would.
        content
            .tensor_infos
            .get_mut("output.weight")
            .unwrap()
            .offset = 1 << 40;
    }
    Ok((content, buf))
}

macro_rules! output_weight_tests {
    ($name:ident, |$ct:ident, $r:ident, $dev:ident| $load:expr) => {
        mod $name {
            use super::*;

            fn load(output: Output) -> Result<()> {
                let ($ct, mut buf) = build(output)?;
                let $r = &mut buf;
                let $dev = &Device::Cpu;
                $load.map(|_| ())
            }

            #[test]
            fn present_output_weight_loads() -> Result<()> {
                load(Output::Present)
            }

            #[test]
            fn absent_output_weight_falls_back_to_tied_embeddings() -> Result<()> {
                load(Output::Absent)
            }

            #[test]
            fn corrupt_output_weight_is_an_error() {
                let err = load(Output::Corrupt).expect_err(
                    "a failed output.weight load must not fall back to token_embd.weight",
                );
                assert!(err.to_string().contains("output.weight"), "{err}");
            }
        }
    };
}

use candle_transformers::models as m;

output_weight_tests!(llama, |ct, r, dev| {
    m::quantized_llama::ModelWeights::from_gguf(ct, r, dev)
});
output_weight_tests!(qwen2, |ct, r, dev| {
    m::quantized_qwen2::ModelWeights::from_gguf(ct, r, dev)
});
output_weight_tests!(qwen3, |ct, r, dev| {
    m::quantized_qwen3::ModelWeights::from_gguf(ct, r, dev)
});
output_weight_tests!(qwen3_moe, |ct, r, dev| {
    m::quantized_qwen3_moe::GGUFQWenMoE::from_gguf(ct, r, dev, candle::DType::F32)
});
output_weight_tests!(glm4, |ct, r, dev| {
    m::quantized_glm4::ModelWeights::from_gguf(ct, r, dev, candle::DType::F32)
});
output_weight_tests!(gemma3, |ct, r, dev| {
    m::quantized_gemma3::ModelWeights::from_gguf(ct, r, dev)
});
output_weight_tests!(lfm2, |ct, r, dev| {
    m::quantized_lfm2::ModelWeights::from_gguf(ct, r, dev)
});

/// A present but unreadable candidate must not be skipped in favour of the
/// next candidate name either.
#[test]
fn lfm2_corrupt_output_weight_does_not_fall_through_to_lm_head() -> Result<()> {
    let (ct, mut buf) = build(Output::CorruptWithLmHead)?;
    assert!(
        m::quantized_lfm2::ModelWeights::from_gguf(ct, &mut buf, &Device::Cpu).is_err(),
        "a failed output.weight load must not fall back to lm_head.weight"
    );
    Ok(())
}
