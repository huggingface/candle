use candle::{DType, Device, Result, Tensor};
use candle_transformers::models::quantized_qwen3::RotaryEmbedding;

/// Rotate an all-ones query at `pos` and return it as a flat vector.
fn rotated(rope: &RotaryEmbedding, pos: usize) -> Result<Vec<f32>> {
    let q = Tensor::ones((1, 1, 1, 128), DType::F32, &Device::Cpu)?;
    let (q, _) = rope.apply(&q, &q, pos)?;
    q.flatten_all()?.to_vec1::<f32>()
}

// Past 2048, f16 can't hold every integer, so positions built in f16 collapse:
// 4097 and 4098 both round to 4096. Each position must still get its own angles.
#[test]
fn rope_tells_neighbouring_positions_apart_on_long_prompts() -> Result<()> {
    let rope = RotaryEmbedding::new(DType::F16, 128, 8192, 1_000_000.0, &Device::Cpu)?;
    let (a, b) = (rotated(&rope, 4097)?, rotated(&rope, 4098)?);
    let diff = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(
        diff > 0.1,
        "positions 4097 and 4098 rotate alike (max diff {diff})"
    );
    Ok(())
}
