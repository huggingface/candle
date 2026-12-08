//! Cohere Transcribe 2.0 speech recognition.
//!
//! A 48-layer Conformer encoder (8x convolutional subsampling, RoPE, macaron feed-forward)
//! with an 8-layer Transformer decoder, plus a CTC head on an early encoder layer that gives
//! word-level timestamps by forced alignment. The model takes 16 kHz audio of up to 35 s at a
//! time. Longer audio is split at quiet points first, as the reference processor does.
//!
//! - 🤗 [Model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
//! - 💻 Transformers Python [reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py)
//!
//! ```ignore
//! use candle_transformers::models::cohere_transcribe::{audio, model};
//! let mut m = model::CohereTranscribe::new(config, vb)?;
//! for (start, end) in audio::split_chunks(&pcm) {
//!     let enc = m.encoder.forward(&m.features(&pcm[start..end])?)?;
//!     let tokens = m.generate(&enc.hidden, &prompt, 448)?;
//! }
//! ```
//!
//! See the `cohere-transcribe` example for the prompt and for timestamps.

pub mod align;
pub mod audio;
pub mod model;

pub use model::{CohereTranscribe, Config, EncoderOutput};
