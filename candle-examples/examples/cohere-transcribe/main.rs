//! Speech recognition with Cohere Transcribe 2.0, optionally with word timestamps.
//!
//! https://huggingface.co/CohereLabs/cohere-transcribe-2.0

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

use anyhow::{anyhow, Error as E, Result};
use candle::{DType, IndexOp};
use candle_nn::VarBuilder;
use candle_transformers::models::cohere_transcribe::{align, audio, CohereTranscribe, Config};
use clap::Parser;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Run on CPU rather than on GPU.
    #[arg(long)]
    cpu: bool,

    /// Audio file to transcribe (any format symphonia reads). Defaults to a sample of JFK's
    /// inaugural address, in English.
    #[arg(long)]
    input: Option<String>,

    /// Language spoken, as a two-letter code (en, ja, de, fr, zh, ...).
    #[arg(long, default_value = "en")]
    language: String,

    /// Print the start and end time of each token.
    #[arg(long)]
    timestamps: bool,

    /// Leave out punctuation and capitalization.
    #[arg(long)]
    no_punctuation: bool,

    #[arg(long, default_value = "CohereLabs/cohere-transcribe-2.0")]
    model_id: String,

    #[arg(long, default_value_t = 448)]
    max_new_tokens: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = candle_examples::device(args.cpu)?;
    let api = candle_examples::hub::Api::new()?;
    let repo = api.model(&args.model_id);
    let config: Config = serde_json::from_slice(&std::fs::read(repo.get("config.json")?)?)?;
    let tokenizer = Tokenizer::from_file(repo.get("tokenizer.json")?).map_err(E::msg)?;
    // The CTC timestamp head has its own, character-level vocabulary.
    let align_tokenizer =
        Tokenizer::from_file(repo.get("alignment_tokenizer/tokenizer.json")?).map_err(E::msg)?;

    // The checkpoint is bf16. The CPU runs f32.
    let dtype = if device.is_cpu() {
        DType::F32
    } else {
        DType::BF16
    };
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[repo.get("model.safetensors")?], dtype, &device)?
    };
    let mut model = CohereTranscribe::new(config, vb)?;

    let input = match args.input {
        Some(input) => std::path::PathBuf::from(input),
        None => api
            .dataset("Narsil/candle-examples")
            .get("samples_jfk.wav")?,
    };
    let (pcm, sample_rate) = candle_examples::audio::pcm_decode(&input)?;
    let pcm = if sample_rate as usize != audio::SAMPLE_RATE {
        candle_examples::audio::resample(&pcm, sample_rate, audio::SAMPLE_RATE as u32)?
    } else {
        pcm
    };

    let token = |t: &str| {
        tokenizer
            .token_to_id(t)
            .ok_or_else(|| anyhow!("token {t} not in the vocabulary"))
    };
    let prompt = [
        model.config.decoder_start_token_id,
        token("<|startofcontext|>")?,
        token("<|startoftranscript|>")?,
        token(if args.no_punctuation {
            "<|nopnc|>"
        } else {
            "<|pnc|>"
        })?,
        token("<|verbatim|>")?,
        token(&format!("<|{}|>", args.language))?,
    ];
    let classes = model.config.alignment_head_config.vocab_size;
    let frame_secs = (model.config.encoder_config.subsampling_factor * audio::HOP) as f64
        / audio::SAMPLE_RATE as f64;

    // Audio longer than 35 s is split at quiet points and transcribed chunk by chunk.
    let mut text = String::new();
    for (start, end) in audio::split_chunks(&pcm) {
        let chunk = &pcm[start..end];
        let encoded = model.encoder.forward(&model.features(chunk)?)?;
        let tokens = model.generate(&encoded.hidden, &prompt, args.max_new_tokens)?;
        let chunk_text = tokenizer.decode(&tokens, true).map_err(E::msg)?;
        text.push_str(&chunk_text);

        if args.timestamps {
            let mut log_probs = model.ctc_logits(&encoded)?.i(0)?.flatten_all()?.to_vec1()?;
            align::log_softmax_rows(&mut log_probs, classes);
            let offset = start as f64 / audio::SAMPLE_RATE as f64;
            print_timestamps(
                &tokenizer,
                &align_tokenizer,
                &tokens,
                &log_probs,
                classes,
                model.blank_id(),
                frame_secs,
                offset,
            )?;
        }
    }
    println!("{}", text.trim());
    Ok(())
}

/// Time each decoded token by forced alignment of its characters on the CTC head.
/// Punctuation has no CTC labels and so gets no time.
#[allow(clippy::too_many_arguments)]
fn print_timestamps(
    tokenizer: &Tokenizer,
    align_tokenizer: &Tokenizer,
    tokens: &[u32],
    log_probs: &[f32],
    classes: usize,
    blank: u32,
    frame_secs: f64,
    offset: f64,
) -> Result<()> {
    // One piece per token. Byte-fallback tokens are grouped until they form whole characters.
    let mut pieces = Vec::new();
    let mut pending = Vec::new();
    for &t in tokens {
        pending.push(t);
        let s = tokenizer.decode(&pending, true).map_err(E::msg)?;
        if !s.contains('\u{fffd}') || pending.len() >= 4 {
            if !s.is_empty() {
                pieces.push(s);
            }
            pending.clear();
        }
    }
    // The head was trained on lower-cased, NFKC-normalized text. NFKC is skipped here; it
    // only matters for full-width and compatibility characters.
    let mut labels = Vec::new();
    for p in &pieces {
        let ids = align_tokenizer
            .encode(p.to_lowercase(), false)
            .map_err(E::msg)?
            .get_ids()
            .iter()
            .copied()
            .filter(|&i| i != blank)
            .collect::<Vec<_>>();
        labels.push(ids);
    }
    let flat: Vec<u32> = labels.iter().flatten().copied().collect();
    let Some(spans) = align::align_secs(log_probs, classes, &flat, blank, frame_secs) else {
        println!("(alignment failed for this chunk)");
        return Ok(());
    };
    let mut k = 0;
    for (piece, l) in pieces.iter().zip(&labels) {
        if !l.is_empty() {
            let (s, e) = (spans[k].0, spans[k + l.len() - 1].1);
            println!("[{:8.2} - {:8.2}] {piece}", s + offset, e + offset);
        }
        k += l.len();
    }
    Ok(())
}
