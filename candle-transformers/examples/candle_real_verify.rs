//! Live Ascend 910B4 verification against real 2026 HuggingFace pretrained checkpoints:
//! - `Qwen/Qwen3-0.6B` (text generation logits + greedy Top-1 + 8-token decode)
//! - `Qwen/Qwen3-Embedding-0.6B` (L2-normalized sentence embeddings, auto-strips `model.` prefix)
//! - `openai/whisper-large-v3-turbo` (128-mel encoder hidden states + greedy transcription)
//!
//! Runs CPU `F32` reference and NPU `F32` sequentially per model, dropping each model before
//! loading the next so peak host RAM stays well below 8 GiB on free-tier 4C/8GB containers.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{qwen3, whisper};
use serde_json::{json, Value};
use tokenizers::Tokenizer;

const MEL_FILTERS_128: &[u8] =
    include_bytes!("../../candle-examples/examples/whisper/melfilters128.bytes");

const QWEN3_PROMPT: &str = "The capital of France is";
const EMBED_SENTENCES: [&str; 2] = [
    "Ascend CANN runtime enables pure Rust inference.",
    "Huawei NPU accelerates transformer and convolution workloads.",
];

struct Args {
    qwen3_dir: Option<PathBuf>,
    embed_dir: Option<PathBuf>,
    whisper_dir: Option<PathBuf>,
    wav: Option<PathBuf>,
    qwen3_4b_dir: Option<PathBuf>,
    qwen3_4b_only: bool,
}

fn parse_args() -> Result<Args> {
    let mut qwen3_dir = None;
    let mut embed_dir = None;
    let mut whisper_dir = None;
    let mut wav = None;
    let mut qwen3_4b_dir = None;
    let mut qwen3_4b_only = false;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--qwen3-4b-only" => {
                qwen3_4b_only = true;
            }
            "--qwen3-dir" => {
                let val = it.next().context("missing value for --qwen3-dir")?;
                qwen3_dir = Some(PathBuf::from(val));
            }
            "--embed-dir" => {
                let val = it.next().context("missing value for --embed-dir")?;
                embed_dir = Some(PathBuf::from(val));
            }
            "--whisper-dir" => {
                let val = it.next().context("missing value for --whisper-dir")?;
                whisper_dir = Some(PathBuf::from(val));
            }
            "--wav" => {
                let val = it.next().context("missing value for --wav")?;
                wav = Some(PathBuf::from(val));
            }
            "--qwen3-4b-dir" => {
                let val = it.next().context("missing value for --qwen3-4b-dir")?;
                qwen3_4b_dir = Some(PathBuf::from(val));
            }
            other => bail!("unknown argument: {other}"),
        }
    }
    if qwen3_4b_only {
        if qwen3_4b_dir.is_none() {
            bail!("--qwen3-4b-dir required when --qwen3-4b-only is set");
        }
    } else if qwen3_dir.is_none() || embed_dir.is_none() || whisper_dir.is_none() || wav.is_none() {
        bail!("--qwen3-dir, --embed-dir, --whisper-dir, and --wav required (or pass --qwen3-4b-only --qwen3-4b-dir <path>)");
    }
    Ok(Args {
        qwen3_dir,
        embed_dir,
        whisper_dir,
        wav,
        qwen3_4b_dir,
        qwen3_4b_only,
    })
}

fn collect_safetensors_shards(dir: &PathBuf) -> Result<Vec<PathBuf>> {
    let mut shards = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let p = entry?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        bail!("no *.safetensors files found in {}", dir.display());
    }
    Ok(shards)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "cosine length mismatch");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64 - y as f64).abs())
        .fold(0.0f64, f64::max)
}

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x = (*x as f64 / norm) as f32;
        }
    }
}

fn load_wav_16k_mono(path: &PathBuf) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("failed opening WAV {}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != whisper::SAMPLE_RATE as u32 {
        bail!(
            "expected {} Hz WAV, got {} Hz",
            whisper::SAMPLE_RATE,
            spec.sample_rate
        );
    }
    let channels = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map_err(Into::into))
            .collect::<Result<Vec<_>>>()?,
        hound::SampleFormat::Int => {
            let max_val = ((1i64 << (spec.bits_per_sample - 1)) - 1) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max_val).map_err(Into::into))
                .collect::<Result<Vec<_>>>()?
        }
    };
    if channels == 1 {
        Ok(raw)
    } else {
        Ok(raw
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect())
    }
}

fn load_mel_filters_128() -> Vec<f32> {
    let mut out = Vec::with_capacity(MEL_FILTERS_128.len() / 4);
    for chunk in MEL_FILTERS_128.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    out
}

fn mem_free_bytes(dev: &Device) -> Option<(usize, usize)> {
    match dev {
        Device::Cann(cd) => cd.runtime().mem_info().ok().map(|m| (m.free_bytes, m.total_bytes)),
        _ => None,
    }
}

fn verify_qwen3(dir: &PathBuf, npu: &Device, t0: Instant) -> Result<Value> {
    eprintln!("[{:.1}s] qwen3: start load config/tokenizer", t0.elapsed().as_secs_f64());
    let cfg_bytes = std::fs::read(dir.join("config.json")).context("qwen3 config.json")?;
    let cfg: qwen3::Config = serde_json::from_slice(&cfg_bytes).context("parse qwen3 config")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("qwen3 tokenizer: {e}"))?;
    let enc = tok
        .encode(QWEN3_PROMPT, true)
        .map_err(|e| anyhow::anyhow!("qwen3 encode: {e}"))?;
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    let st_path = dir.join("model.safetensors");

    let cpu = Device::Cpu;
    eprintln!("[{:.1}s] qwen3: cpu load + forward", t0.elapsed().as_secs_f64());
    let (cpu_logits, cpu_top1) = {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&st_path], DType::F32, &cpu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), &cpu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?;
        let v = logits.to_vec1::<f32>()?;
        let top1 = argmax(&v);
        (v, top1)
    };
    eprintln!("[{:.1}s] qwen3: cpu done (top1={cpu_top1}), npu load + forward", t0.elapsed().as_secs_f64());

    let (npu_logits, npu_top1, gen_ids, gen_text) = {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&st_path], DType::F32, npu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), npu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?;
        let v = logits.to_vec1::<f32>()?;
        let top1 = argmax(&v);
        eprintln!("[{:.1}s] qwen3: npu prefill done (top1={top1}), decode 8 tokens", t0.elapsed().as_secs_f64());

        let mut out_ids = Vec::with_capacity(8);
        let mut next_tok = top1 as u32;
        out_ids.push(next_tok);
        let mut offset = prompt_ids.len();
        for _ in 1..8 {
            let step_in = Tensor::new(&[next_tok], npu)?.unsqueeze(0)?;
            let step_logits = model.forward(&step_in, offset)?.squeeze(0)?.squeeze(0)?;
            let sv = step_logits.to_vec1::<f32>()?;
            next_tok = argmax(&sv) as u32;
            out_ids.push(next_tok);
            offset += 1;
        }
        let text = tok
            .decode(&out_ids, true)
            .map_err(|e| anyhow::anyhow!("qwen3 decode: {e}"))?;
        eprintln!("[{:.1}s] qwen3: npu done (gen={text:?})", t0.elapsed().as_secs_f64());
        (v, top1, out_ids, text)
    };

    let cos = cosine(&npu_logits, &cpu_logits);
    let err = max_abs_err(&npu_logits, &cpu_logits);
    let ok = cos >= 0.9995 && npu_top1 == cpu_top1;
    let cpu_tok_str = tok.decode(&[cpu_top1 as u32], false).unwrap_or_default();
    let npu_tok_str = tok.decode(&[npu_top1 as u32], false).unwrap_or_default();
    Ok(json!({
        "ok": ok,
        "model": "Qwen/Qwen3-0.6B",
        "prompt": QWEN3_PROMPT,
        "prompt_tokens": prompt_ids.len(),
        "logits_cosine": cos,
        "logits_max_abs_err": err,
        "cpu_top1_id": cpu_top1,
        "npu_top1_id": npu_top1,
        "cpu_top1_token": cpu_tok_str,
        "npu_top1_token": npu_tok_str,
        "top1_match": npu_top1 == cpu_top1,
        "npu_gen_8_ids": gen_ids,
        "npu_gen_8_text": gen_text,
    }))
}

fn run_embeddings(dir: &PathBuf, dev: &Device, cfg: &qwen3::Config, tok: &Tokenizer) -> Result<Vec<Vec<f32>>> {
    let st_path = dir.join("model.safetensors");
    // Qwen/Qwen3-Embedding-0.6B stores weights without the `model.` prefix (`embed_tokens.weight`, ...).
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&st_path], DType::F32, dev)? }
        .rename_f(|name| name.strip_prefix("model.").unwrap_or(name).to_string());
    let mut out = Vec::with_capacity(EMBED_SENTENCES.len());
    for sent in EMBED_SENTENCES {
        let mut model = qwen3::Model::new(cfg, vb.clone())?;
        let enc = tok
            .encode(sent, true)
            .map_err(|e| anyhow::anyhow!("embed encode: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().to_vec();
        let len = ids.len();
        let input = Tensor::new(ids.as_slice(), dev)?.unsqueeze(0)?;
        let hidden = model.forward(&input, 0)?;
        let last = hidden.i((0, len - 1, ..))?.to_vec1::<f32>()?;
        let mut vec = last;
        l2_normalize(&mut vec);
        out.push(vec);
    }
    Ok(out)
}

fn verify_embedding(dir: &PathBuf, npu: &Device, t0: Instant) -> Result<Value> {
    eprintln!("[{:.1}s] embed: start load config/tokenizer", t0.elapsed().as_secs_f64());
    let cfg_bytes = std::fs::read(dir.join("config.json")).context("embed config.json")?;
    let cfg: qwen3::Config = serde_json::from_slice(&cfg_bytes).context("parse embed config")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("embed tokenizer: {e}"))?;

    eprintln!("[{:.1}s] embed: cpu forward", t0.elapsed().as_secs_f64());
    let cpu_embs = run_embeddings(dir, &Device::Cpu, &cfg, &tok)?;
    eprintln!("[{:.1}s] embed: cpu done, npu forward", t0.elapsed().as_secs_f64());
    let npu_embs = run_embeddings(dir, npu, &cfg, &tok)?;
    eprintln!("[{:.1}s] embed: npu done", t0.elapsed().as_secs_f64());

    let mut cosines = Vec::with_capacity(EMBED_SENTENCES.len());
    let mut errs = Vec::with_capacity(EMBED_SENTENCES.len());
    for (c, n) in cpu_embs.iter().zip(npu_embs.iter()) {
        cosines.push(cosine(n, c));
        errs.push(max_abs_err(n, c));
    }
    let min_cos = cosines.iter().copied().fold(f64::INFINITY, f64::min);
    let max_err = errs.iter().copied().fold(0.0f64, f64::max);
    let ok = min_cos >= 0.9995;
    Ok(json!({
        "ok": ok,
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "sentences": EMBED_SENTENCES.len(),
        "dim": cpu_embs[0].len(),
        "cosines": cosines,
        "min_cosine": min_cos,
        "max_abs_err": max_err,
    }))
}

fn token_id(tok: &Tokenizer, s: &str) -> Result<u32> {
    tok.token_to_id(s)
        .with_context(|| format!("missing whisper special token {s}"))
}

fn whisper_encode_and_decode(
    dir: &PathBuf,
    cfg: &whisper::Config,
    dev: &Device,
    mel_cpu: &Tensor,
    prompt_prefix: &[u32],
    eot_id: u32,
    max_new: usize,
    label: &str,
    t0: Instant,
) -> Result<(Vec<f32>, Vec<u32>)> {
    eprintln!("[{:.1}s] whisper_{label}: loading weights", t0.elapsed().as_secs_f64());
    let st_path = dir.join("model.safetensors");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&st_path], DType::F32, dev)? };
    let mut model = whisper::model::Whisper::load(&vb, cfg.clone())?;
    let mel = mel_cpu.to_device(dev)?;
    eprintln!("[{:.1}s] whisper_{label}: encoder forward", t0.elapsed().as_secs_f64());
    let enc_out = model.encoder.forward(&mel, true)?;
    let enc_vec = enc_out.flatten_all()?.to_vec1::<f32>()?;
    eprintln!("[{:.1}s] whisper_{label}: encoder done (len={}), decode up to {max_new}", t0.elapsed().as_secs_f64(), enc_vec.len());

    let mut tokens = prompt_prefix.to_vec();
    let mut generated = Vec::new();
    for step in 0..max_new {
        let dec_in = Tensor::new(tokens.as_slice(), dev)?.unsqueeze(0)?;
        let ys = model.decoder.forward(&dec_in, &enc_out, step == 0)?;
        let seq_len = ys.dim(1)?;
        let last_h = ys.i((0..1, seq_len - 1..seq_len, ..))?;
        let logits = model.decoder.final_linear(&last_h)?.i((0, 0, ..))?;
        let v = logits.to_vec1::<f32>()?;
        let next = argmax(&v) as u32;
        if next == eot_id {
            eprintln!("[{:.1}s] whisper_{label}: hit EOT at step {step}", t0.elapsed().as_secs_f64());
            break;
        }
        tokens.push(next);
        generated.push(next);
    }
    eprintln!("[{:.1}s] whisper_{label}: done ({} tokens)", t0.elapsed().as_secs_f64(), generated.len());
    Ok((enc_vec, generated))
}

fn verify_whisper(dir: &PathBuf, wav_path: &PathBuf, npu: &Device, t0: Instant) -> Result<Value> {
    eprintln!("[{:.1}s] whisper: loading config/tokenizer/wav", t0.elapsed().as_secs_f64());
    let cfg_bytes = std::fs::read(dir.join("config.json")).context("whisper config.json")?;
    let cfg: whisper::Config = serde_json::from_slice(&cfg_bytes).context("parse whisper config")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("whisper tokenizer: {e}"))?;
    let pcm = load_wav_16k_mono(wav_path)?;
    let mel_filters = load_mel_filters_128();
    let mel_data = whisper::audio::pcm_to_mel(&cfg, &pcm, &mel_filters);
    let n_frames = mel_data.len() / cfg.num_mel_bins;
    eprintln!("[{:.1}s] whisper: wav samples={} mel_bins={} n_frames={n_frames}", t0.elapsed().as_secs_f64(), pcm.len(), cfg.num_mel_bins);
    let mel_full = Tensor::from_vec(mel_data, (1, cfg.num_mel_bins, n_frames), &Device::Cpu)?;
    let use_frames = n_frames.min(whisper::N_FRAMES);
    let mel_cpu = if n_frames > use_frames {
        mel_full.narrow(2, 0, use_frames)?.contiguous()?
    } else {
        mel_full
    };

    let sot = token_id(&tok, whisper::SOT_TOKEN)?;
    let en = token_id(&tok, "<|en|>")?;
    let transcribe = token_id(&tok, whisper::TRANSCRIBE_TOKEN)?;
    let notimestamps = token_id(&tok, whisper::NO_TIMESTAMPS_TOKEN)?;
    let eot = token_id(&tok, whisper::EOT_TOKEN)?;
    let prefix = [sot, en, transcribe, notimestamps];

    let (cpu_enc, cpu_ids) =
        whisper_encode_and_decode(dir, &cfg, &Device::Cpu, &mel_cpu, &prefix, eot, 64, "cpu", t0)?;
    let (npu_enc, npu_ids) =
        whisper_encode_and_decode(dir, &cfg, npu, &mel_cpu, &prefix, eot, 64, "npu", t0)?;

    let cpu_text = tok
        .decode(&cpu_ids, true)
        .map_err(|e| anyhow::anyhow!("whisper cpu decode: {e}"))?;
    let npu_text = tok
        .decode(&npu_ids, true)
        .map_err(|e| anyhow::anyhow!("whisper npu decode: {e}"))?;
    let enc_cos = cosine(&npu_enc, &cpu_enc);
    let enc_err = max_abs_err(&npu_enc, &cpu_enc);
    let text_match = cpu_text.trim() == npu_text.trim();
    let ok = enc_cos >= 0.999 && text_match;
    Ok(json!({
        "ok": ok,
        "model": "openai/whisper-large-v3-turbo",
        "audio_samples": pcm.len(),
        "mel_shape": [1, cfg.num_mel_bins, n_frames],
        "encoder_cosine": enc_cos,
        "encoder_max_abs_err": enc_err,
        "cpu_tokens": cpu_ids.len(),
        "npu_tokens": npu_ids.len(),
        "cpu_transcript": cpu_text.trim(),
        "npu_transcript": npu_text.trim(),
        "transcript_match": text_match,
    }))
}

fn main() -> ExitCode {
    match run() {
        Ok(ok) => {
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("candle_real_verify error: {err:#}");
            ExitCode::from(2)
        }
    }
}

fn verify_qwen3_4b(dir: &PathBuf, npu: &Device, t0: Instant) -> Result<Value> {
    eprintln!("[{:.1}s] qwen3_4b: start load config/tokenizer", t0.elapsed().as_secs_f64());
    let cfg_bytes = std::fs::read(dir.join("config.json")).context("qwen3_4b config.json")?;
    let cfg: qwen3::Config = serde_json::from_slice(&cfg_bytes).context("parse qwen3_4b config")?;
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("qwen3_4b tokenizer: {e}"))?;
    let enc = tok
        .encode(QWEN3_PROMPT, true)
        .map_err(|e| anyhow::anyhow!("qwen3_4b encode: {e}"))?;
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    let shards = collect_safetensors_shards(dir)?;
    let shard_refs: Vec<&PathBuf> = shards.iter().collect();
    eprintln!(
        "[{:.1}s] qwen3_4b: found {} shards, cpu F32 forward",
        t0.elapsed().as_secs_f64(),
        shards.len()
    );

    let cpu = Device::Cpu;
    let (cpu_logits, cpu_top1) = {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shard_refs, DType::F32, &cpu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), &cpu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?;
        let v = logits.to_vec1::<f32>()?;
        let top1 = argmax(&v);
        (v, top1)
    };
    eprintln!(
        "[{:.1}s] qwen3_4b: cpu F32 done (top1={cpu_top1}), npu F32 forward",
        t0.elapsed().as_secs_f64()
    );

    let (npu_f32_logits, npu_f32_top1, gen_f32_ids, gen_f32_text) = {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shard_refs, DType::F32, npu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), npu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?;
        let v = logits.to_vec1::<f32>()?;
        let top1 = argmax(&v);
        let mut out_ids = Vec::with_capacity(8);
        let mut next_tok = top1 as u32;
        out_ids.push(next_tok);
        let mut offset = prompt_ids.len();
        for _ in 1..8 {
            let step_in = Tensor::new(&[next_tok], npu)?.unsqueeze(0)?;
            let step_logits = model.forward(&step_in, offset)?.squeeze(0)?.squeeze(0)?;
            let sv = step_logits.to_vec1::<f32>()?;
            next_tok = argmax(&sv) as u32;
            out_ids.push(next_tok);
            offset += 1;
        }
        let text = tok
            .decode(&out_ids, true)
            .map_err(|e| anyhow::anyhow!("qwen3_4b f32 decode: {e}"))?;
        (v, top1, out_ids, text)
    };
    npu.synchronize().ok();
    eprintln!(
        "[{:.1}s] qwen3_4b: npu F32 done (top1={npu_f32_top1}, gen={gen_f32_text:?}), npu BF16 forward",
        t0.elapsed().as_secs_f64()
    );

    let (npu_bf16_logits, npu_bf16_top1, gen_bf16_ids, gen_bf16_text, cold_bf16_before, cold_bf16_after) = {
        let before = mem_free_bytes(npu).unwrap_or((0, 0)).0;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shard_refs, DType::BF16, npu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), npu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
        let v = logits.to_vec1::<f32>()?;
        let top1 = argmax(&v);
        let mut out_ids = Vec::with_capacity(8);
        let mut next_tok = top1 as u32;
        out_ids.push(next_tok);
        let mut offset = prompt_ids.len();
        for _ in 1..8 {
            let step_in = Tensor::new(&[next_tok], npu)?.unsqueeze(0)?;
            let step_logits = model
                .forward(&step_in, offset)?
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?;
            let sv = step_logits.to_vec1::<f32>()?;
            next_tok = argmax(&sv) as u32;
            out_ids.push(next_tok);
            offset += 1;
        }
        let text = tok
            .decode(&out_ids, true)
            .map_err(|e| anyhow::anyhow!("qwen3_4b bf16 decode: {e}"))?;
        drop(model);
        npu.synchronize().ok();
        let after = mem_free_bytes(npu).unwrap_or((0, 0)).0;
        (v, top1, out_ids, text, before, after)
    };
    eprintln!(
        "[{:.1}s] qwen3_4b: npu BF16 warm pass #1 done (top1={npu_bf16_top1}, gen={gen_bf16_text:?}), running steady pass #2",
        t0.elapsed().as_secs_f64()
    );
    let (steady_before, steady_after) = {
        let before = mem_free_bytes(npu).unwrap_or((0, 0)).0;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&shard_refs, DType::BF16, npu)? };
        let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
        let input = Tensor::new(prompt_ids.as_slice(), npu)?.unsqueeze(0)?;
        let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?;
        let _ = logits.to_vec1::<f32>()?;
        drop(model);
        npu.synchronize().ok();
        let after = mem_free_bytes(npu).unwrap_or((0, 0)).0;
        (before, after)
    };
    let cold_bf16_drift_bytes = cold_bf16_before.abs_diff(cold_bf16_after);
    let total_bytes = mem_free_bytes(npu).unwrap_or((0, 0)).1;
    let cold_bf16_drift_pct = if total_bytes > 0 {
        (cold_bf16_drift_bytes as f64 / total_bytes as f64) * 100.0
    } else {
        0.0
    };

    let f32_cos = cosine(&npu_f32_logits, &cpu_logits);
    let f32_err = max_abs_err(&npu_f32_logits, &cpu_logits);
    let bf16_cos = cosine(&npu_bf16_logits, &cpu_logits);
    let bf16_err = max_abs_err(&npu_bf16_logits, &cpu_logits);
    let steady_drift_bytes = steady_before.abs_diff(steady_after);
    let steady_drift_pct = if total_bytes > 0 {
        (steady_drift_bytes as f64 / total_bytes as f64) * 100.0
    } else {
        0.0
    };
    let ok = f32_cos >= 0.9995
        && npu_f32_top1 == cpu_top1
        && bf16_cos >= 0.999
        && npu_bf16_top1 == cpu_top1
        && steady_drift_pct <= 1.0;

    Ok(json!({
        "ok": ok,
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "shards": shards.len(),
        "prompt": QWEN3_PROMPT,
        "prompt_tokens": prompt_ids.len(),
        "cpu_top1_id": cpu_top1,
        "cpu_top1_token": tok.decode(&[cpu_top1 as u32], false).unwrap_or_default(),
        "f32": {
            "logits_cosine": f32_cos,
            "logits_max_abs_err": f32_err,
            "npu_top1_id": npu_f32_top1,
            "top1_match": npu_f32_top1 == cpu_top1,
            "npu_gen_8_ids": gen_f32_ids,
            "npu_gen_8_text": gen_f32_text,
        },
        "bf16": {
            "logits_cosine": bf16_cos,
            "logits_max_abs_err": bf16_err,
            "npu_top1_id": npu_bf16_top1,
            "top1_match": npu_bf16_top1 == cpu_top1,
            "npu_gen_8_ids": gen_bf16_ids,
            "npu_gen_8_text": gen_bf16_text,
            "cold_drift_bytes": cold_bf16_drift_bytes,
            "cold_drift_pct": cold_bf16_drift_pct,
            "steady_free_before": steady_before,
            "steady_free_after": steady_after,
            "steady_drift_bytes": steady_drift_bytes,
            "steady_drift_pct": steady_drift_pct,
        },
    }))
}

fn run() -> Result<bool> {
    let t0 = Instant::now();
    let args = parse_args()?;
    eprintln!("[{:.1}s] init Device::new_cann(0)", t0.elapsed().as_secs_f64());
    let npu = Device::new_cann(0).context("Device::new_cann(0)")?;

    if args.qwen3_4b_only {
        let dir = args.qwen3_4b_dir.context("--qwen3-4b-dir required")?;
        let val = verify_qwen3_4b(&dir, &npu, t0)?;
        let ok = val["ok"].as_bool().unwrap_or(false);
        let (workspace_bytes, inflight_count, inflight_bytes) = match &npu {
            Device::Cann(cd) => {
                let (cnt, bytes) = cd.inflight_stats();
                (cd.workspace_bytes(), cnt, bytes)
            }
            _ => (0, 0, 0),
        };
        let out = json!({
            "status": if ok { "PASS" } else { "FAIL" },
            "passed": usize::from(ok),
            "total": 1,
            "failed": if ok { vec![] } else { vec!["qwen3_4b"] },
            "qwen3_4b": val,
            "workspace_bytes": workspace_bytes,
            "inflight_count": inflight_count,
            "inflight_bytes": inflight_bytes,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(ok);
    }

    let qwen3_dir = args.qwen3_dir.context("--qwen3-dir required")?;
    let embed_dir = args.embed_dir.context("--embed-dir required")?;
    let whisper_dir = args.whisper_dir.context("--whisper-dir required")?;
    let wav = args.wav.context("--wav required")?;
    let (free_before, total_bytes) = mem_free_bytes(&npu).unwrap_or((0, 0));

    let mut failed: Vec<String> = Vec::new();
    let mut passed = 0usize;

    let qwen3_val = match verify_qwen3(&qwen3_dir, &npu, t0) {
        Ok(v) => {
            if v["ok"].as_bool().unwrap_or(false) {
                passed += 1;
            } else {
                failed.push(format!("qwen3_0_6b: {v}"));
            }
            v
        }
        Err(e) => {
            failed.push(format!("qwen3_0_6b: {e:#}"));
            json!({ "ok": false, "error": format!("{e:#}") })
        }
    };

    npu.synchronize().ok();

    let embed_val = match verify_embedding(&embed_dir, &npu, t0) {
        Ok(v) => {
            if v["ok"].as_bool().unwrap_or(false) {
                passed += 1;
            } else {
                failed.push(format!("qwen3_embedding_0_6b: {v}"));
            }
            v
        }
        Err(e) => {
            failed.push(format!("qwen3_embedding_0_6b: {e:#}"));
            json!({ "ok": false, "error": format!("{e:#}") })
        }
    };

    npu.synchronize().ok();

    let whisper_val = match verify_whisper(&whisper_dir, &wav, &npu, t0) {
        Ok(v) => {
            if v["ok"].as_bool().unwrap_or(false) {
                passed += 1;
            } else {
                failed.push(format!("whisper_large_v3_turbo: {v}"));
            }
            v
        }
        Err(e) => {
            failed.push(format!("whisper_large_v3_turbo: {e:#}"));
            json!({ "ok": false, "error": format!("{e:#}") })
        }
    };

    npu.synchronize().ok();
    let (cold_free_after, _) = mem_free_bytes(&npu).unwrap_or((0, 0));
    let cold_drift_bytes = free_before.abs_diff(cold_free_after);
    let cold_drift_pct = if total_bytes > 0 {
        (cold_drift_bytes as f64 / total_bytes as f64) * 100.0
    } else {
        0.0
    };

    // Steady-state HBM leak check: run one warm NPU-only load + forward + drop pass of Qwen3-0.6B
    // after WorkspaceArena & CANN operator caches have already warmed up.
    let (steady_free_before, steady_free_after, steady_err) = {
        let before = mem_free_bytes(&npu).unwrap_or((0, 0)).0;
        let warm_res: Result<usize> = (|| {
            eprintln!("[{:.1}s] hbm_steady: warm qwen3_npu pass", t0.elapsed().as_secs_f64());
            let cfg_bytes = std::fs::read(qwen3_dir.join("config.json")).context("steady config")?;
            let cfg: qwen3::Config = serde_json::from_slice(&cfg_bytes).context("steady parse cfg")?;
            let tok = Tokenizer::from_file(qwen3_dir.join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("steady tokenizer: {e}"))?;
            let enc = tok
                .encode(QWEN3_PROMPT, true)
                .map_err(|e| anyhow::anyhow!("steady encode: {e}"))?;
            let ids: Vec<u32> = enc.get_ids().to_vec();
            let st_path = qwen3_dir.join("model.safetensors");
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&st_path], DType::F32, &npu)? };
            let mut model = qwen3::ModelForCausalLM::new(&cfg, vb)?;
            let input = Tensor::new(ids.as_slice(), &npu)?.unsqueeze(0)?;
            let logits = model.forward(&input, 0)?.squeeze(0)?.squeeze(0)?;
            let v = logits.to_vec1::<f32>()?;
            Ok(argmax(&v))
        })();
        npu.synchronize().ok();
        let after = mem_free_bytes(&npu).unwrap_or((0, 0)).0;
        match warm_res {
            Ok(top1) => {
                eprintln!("[{:.1}s] hbm_steady: done (top1={top1})", t0.elapsed().as_secs_f64());
                (before, after, None)
            }
            Err(e) => (before, after, Some(format!("{e:#}"))),
        }
    };
    let steady_drift_bytes = steady_free_before.abs_diff(steady_free_after);
    let steady_drift_pct = if total_bytes > 0 {
        (steady_drift_bytes as f64 / total_bytes as f64) * 100.0
    } else {
        0.0
    };
    let (workspace_bytes, inflight_count, inflight_bytes) = match &npu {
        Device::Cann(cd) => {
            let (cnt, bytes) = cd.inflight_stats();
            (cd.workspace_bytes(), cnt, bytes)
        }
        _ => (0, 0, 0),
    };
    let hbm_ok = steady_err.is_none() && steady_drift_pct <= 1.0;
    let total = 4usize;
    if hbm_ok {
        passed += 1;
    } else if let Some(ref e) = steady_err {
        failed.push(format!("hbm_steady_err: {e}"));
    } else {
        failed.push(format!("hbm_leak: steady_drift_pct={steady_drift_pct:.4}"));
    }

    let ok = passed == total && failed.is_empty();
    let out = json!({
        "status": if ok { "PASS" } else { "FAIL" },
        "passed": passed,
        "total": total,
        "failed": failed,
        "qwen3": qwen3_val,
        "embedding": embed_val,
        "whisper": whisper_val,
        "hbm": {
            "total_bytes": total_bytes,
            "cold_free_before": free_before,
            "cold_free_after": cold_free_after,
            "cold_drift_bytes": cold_drift_bytes,
            "cold_drift_pct": cold_drift_pct,
            "steady_free_before": steady_free_before,
            "steady_free_after": steady_free_after,
            "steady_drift_bytes": steady_drift_bytes,
            "steady_drift_pct": steady_drift_pct,
            "workspace_bytes": workspace_bytes,
            "inflight_count": inflight_count,
            "inflight_bytes": inflight_bytes,
            "steady_err": steady_err,
        }
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(ok)
}
