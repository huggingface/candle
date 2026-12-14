use crate::quantized::gguf_file;
use crate::{Context, Error, Result};
use std::collections::{HashMap, HashSet};
use tokenizers::{
    decoders::{
        byte_fallback::ByteFallback, byte_level::ByteLevel as ByteLevelDecoder, fuse::Fuse,
        sequence::Sequence as DecoderSequence, strip::Strip, DecoderWrapper,
    },
    models::bpe::{Vocab, BPE},
    normalizers::{
        prepend::Prepend, replace::Replace, unicode::NFC, utils::Sequence as NormalizerSequence,
        NormalizerWrapper,
    },
    pre_tokenizers::{
        byte_level::ByteLevel as ByteLevelPre,
        sequence::Sequence,
        split::{Split, SplitPattern},
        PreTokenizerWrapper,
    },
    processors::sequence::Sequence as ProcessorSequence,
    processors::{byte_level::ByteLevel as ByteLevelProcessor, PostProcessorWrapper},
    tokenizer::SplitDelimiterBehavior,
    AddedToken, Tokenizer,
};

pub trait TokenizerFromGguf: Sized {
    fn from_gguf(ct: &gguf_file::Content) -> Result<Self>;
}

fn metadata_value<'a>(ct: &'a gguf_file::Content, key: &str) -> Result<&'a gguf_file::Value> {
    ct.metadata
        .get(key)
        .with_context(|| format!("missing GGUF metadata key `{key}`"))
}

fn gguf_value_to_u32(v: &gguf_file::Value) -> Result<u32> {
    use gguf_file::Value::*;
    match v {
        U8(v) => Ok(*v as u32),
        I8(v) => Ok(*v as u32),
        U16(v) => Ok(*v as u32),
        I16(v) => Ok(*v as u32),
        U32(v) => Ok(*v),
        I32(v) => Ok(*v as u32),
        U64(v) => Ok(*v as u32),
        I64(v) => Ok(*v as u32),
        _ => crate::bail!("expected numeric value for token type/id, got {v:?}"),
    }
}

fn value_to_string_array(v: &gguf_file::Value, name: &str) -> Result<Vec<String>> {
    let arr = v
        .to_vec()
        .with_context(|| format!("`{name}` is not an array"))?;
    arr.iter()
        .map(|v| {
            v.to_string()
                .map(|s| s.to_string())
                .with_context(|| format!("`{name}` element is not a string: {v:?}"))
        })
        .collect()
}

fn value_to_f32_array(v: &gguf_file::Value, name: &str) -> Result<Vec<f32>> {
    let arr = v
        .to_vec()
        .with_context(|| format!("`{name}` is not an array"))?;
    arr.iter()
        .map(|v| {
            v.to_f32()
                .with_context(|| format!("`{name}` element is not an f32: {v:?}"))
        })
        .collect()
}

const SENTENCEPIECE_SPACE: &str = "\u{2581}";

fn sentencepiece_merges(tokens: &[String], scores: &[f32]) -> Vec<(String, String)> {
    let ids: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect();
    let mut merges = Vec::new();
    for (id, token) in tokens.iter().enumerate() {
        for (split, _) in token.char_indices().skip(1) {
            let (left, right) = token.split_at(split);
            if let (Some(&left_id), Some(&right_id)) = (ids.get(left), ids.get(right)) {
                merges.push((scores[id], id, left_id, right_id));
            }
        }
    }
    merges.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    merges
        .into_iter()
        .map(|(_, _, left, right)| (tokens[left].clone(), tokens[right].clone()))
        .collect()
}

fn sentencepiece_tokenizer(ct: &gguf_file::Content, tokens: &[String]) -> Result<Tokenizer> {
    let scores = value_to_f32_array(
        metadata_value(ct, "tokenizer.ggml.scores")?,
        "tokenizer.ggml.scores",
    )?;
    if scores.len() != tokens.len() {
        crate::bail!(
            "`tokenizer.ggml.scores` has {} entries for {} tokens",
            scores.len(),
            tokens.len()
        )
    }
    let vocab: Vocab = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as u32))
        .collect();
    let merges = sentencepiece_merges(tokens, &scores);
    let mut builder = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .fuse_unk(true);
    for key in [
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.unk_token_id",
    ] {
        if let Ok(val) = metadata_value(ct, key) {
            let token_id = gguf_value_to_u32(val)?;
            if let Some(token) = tokens.get(token_id as usize) {
                builder = builder.unk_token(token.clone());
            }
            break;
        }
    }
    let bpe = builder.build().map_err(Error::wrap)?;
    let mut tokenizer = Tokenizer::new(bpe);

    let add_space_prefix = match metadata_value(ct, "tokenizer.ggml.add_space_prefix") {
        Ok(val) => val.to_bool()?,
        Err(_) => true,
    };
    let escape_spaces: NormalizerWrapper = Replace::new(" ", SENTENCEPIECE_SPACE)
        .map_err(Error::wrap)?
        .into();
    let normalizer = if add_space_prefix {
        NormalizerSequence::new(vec![
            Prepend::new(SENTENCEPIECE_SPACE.to_string()).into(),
            escape_spaces,
        ])
        .into()
    } else {
        escape_spaces
    };
    tokenizer
        .with_normalizer(Some(normalizer))
        .map_err(Error::wrap)?;

    let mut decoders: Vec<DecoderWrapper> = vec![
        Replace::new(SENTENCEPIECE_SPACE, " ")
            .map_err(Error::wrap)?
            .into(),
        ByteFallback::new().into(),
        Fuse::new().into(),
    ];
    if add_space_prefix {
        decoders.push(Strip::new(' ', 1, 0).into());
    }
    tokenizer.with_decoder(Some(DecoderSequence::new(decoders)));
    Ok(tokenizer)
}

fn merges_from_value(v: &gguf_file::Value) -> Result<Vec<(String, String)>> {
    value_to_string_array(v, "tokenizer.ggml.merges")?
        .into_iter()
        .map(|m| {
            m.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .ok_or_else(|| Error::msg(format!("invalid merge entry `{m}`")))
        })
        .collect()
}

struct Pipeline {
    normalizer: Option<NormalizerWrapper>,
    pretokenizer: Option<PreTokenizerWrapper>,
    decoder: Option<DecoderWrapper>,
    post_processor: Option<PostProcessorWrapper>,
}

impl Pipeline {
    fn apply(self, tokenizer: &mut Tokenizer) -> Result<()> {
        if let Some(norm) = self.normalizer {
            tokenizer.with_normalizer(Some(norm)).map_err(Error::wrap)?;
        }
        if let Some(pt) = self.pretokenizer {
            tokenizer.with_pre_tokenizer(Some(pt));
        }
        if let Some(dec) = self.decoder {
            tokenizer.with_decoder(Some(dec));
        }
        if let Some(pp) = self.post_processor {
            tokenizer.with_post_processor(Some(pp));
        }
        Ok(())
    }
}

fn pre_tokenizer_sequence(regex: &str, byte_level: ByteLevelPre) -> Result<PreTokenizerWrapper> {
    let split = Split::new(
        SplitPattern::Regex(regex.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(Error::wrap)?;
    Ok(Sequence::new(vec![split.into(), byte_level.into()]).into())
}

fn pipeline_from_pre(pre: &str) -> Result<Pipeline> {
    const REGEX_QWEN2: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const REGEX_LLAMA3: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    Ok(match pre {
        // Matches Qwen2 tokenizer.json settings
        "qwen2" => Pipeline {
            normalizer: Some(NFC.into()),
            pretokenizer: Some(pre_tokenizer_sequence(
                REGEX_QWEN2,
                ByteLevelPre::new(false, false, false),
            )?),
            decoder: Some(ByteLevelDecoder::new(false, false, false).into()),
            post_processor: Some(ByteLevelProcessor::new(false, false, false).into()),
        },
        // Matches Smaug/Llama3 style byte-level BPE
        "smaug-bpe" | "lfm2" | "llama3" => Pipeline {
            normalizer: None,
            pretokenizer: Some(pre_tokenizer_sequence(
                REGEX_LLAMA3,
                ByteLevelPre::new(false, true, false),
            )?),
            decoder: Some(ByteLevelDecoder::new(true, true, true).into()),
            post_processor: Some(ByteLevelProcessor::new(true, false, true).into()),
        },
        // Default GPT-2 style BPE
        _ => Pipeline {
            normalizer: None,
            pretokenizer: Some(ByteLevelPre::default().into()),
            decoder: Some(ByteLevelDecoder::default().into()),
            post_processor: Some(ByteLevelProcessor::default().into()),
        },
    })
}

fn template_processor(
    tokens: &[String],
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    add_bos: bool,
    add_eos: bool,
) -> Option<PostProcessorWrapper> {
    if (!add_bos && !add_eos) || tokens.is_empty() {
        return None;
    }

    let bos = bos_id.and_then(|id| tokens.get(id as usize)).cloned();
    let eos = eos_id.and_then(|id| tokens.get(id as usize)).cloned();

    let mut specials = Vec::new();
    if add_bos {
        let bos_id = bos_id?;
        let bos_tok = bos.clone()?;
        specials.push((bos_tok.clone(), bos_id));
    }
    if add_eos {
        let eos_id = eos_id?;
        let eos_tok = eos.clone()?;
        specials.push((eos_tok.clone(), eos_id));
    }

    let mut single = Vec::new();
    if add_bos {
        single.push(bos.clone()?);
    }
    single.push("$0".to_string());
    if add_eos {
        single.push(eos.clone()?);
    }

    let mut pair = Vec::new();
    if add_bos {
        pair.push(format!("{}:0", bos.clone()?));
    }
    pair.push("$A:0".to_string());
    if add_eos {
        pair.push(format!("{}:0", eos.clone()?));
    }
    if add_bos {
        pair.push(format!("{}:1", bos.clone()?));
    }
    pair.push("$B:1".to_string());
    if add_eos {
        pair.push(format!("{}:1", eos.clone()?));
    }

    let proc = tokenizers::processors::template::TemplateProcessing::builder()
        .try_single(single)
        .ok()?
        .try_pair(pair)
        .ok()?
        .special_tokens(specials)
        .build()
        .ok()?;

    Some(PostProcessorWrapper::Template(proc))
}

fn byte_level_tokenizer(
    ct: &gguf_file::Content,
    tokens: &[String],
) -> Result<(Tokenizer, Option<PostProcessorWrapper>)> {
    let vocab: Vocab = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.clone(), i as u32))
        .collect();
    let merges = merges_from_value(metadata_value(ct, "tokenizer.ggml.merges")?)?;

    let mut builder = BPE::builder().vocab_and_merges(vocab, merges);

    if let Ok(val) = metadata_value(ct, "tokenizer.ggml.unk_token_id") {
        let token_id = gguf_value_to_u32(val)?;
        if let Some(token) = tokens.get(token_id as usize) {
            builder = builder.unk_token(token.clone());
        }
    }

    if let Ok(val) = metadata_value(ct, "tokenizer.ggml.byte_fallback") {
        builder = builder.byte_fallback(val.to_bool()?);
    }

    let pre = metadata_value(ct, "tokenizer.ggml.pre")
        .and_then(|v| v.to_string())
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "gpt2".to_string());
    let pipeline = pipeline_from_pre(pre.as_str())?;

    if let Ok(val) = metadata_value(ct, "tokenizer.ggml.ignore_merges") {
        builder = builder.ignore_merges(val.to_bool()?);
    }

    let bpe = builder.build().map_err(Error::wrap)?;
    let mut tokenizer = Tokenizer::new(bpe);
    let post_processor_base = pipeline.post_processor.clone();

    pipeline.apply(&mut tokenizer)?;
    Ok((tokenizer, post_processor_base))
}

impl TokenizerFromGguf for Tokenizer {
    fn from_gguf(ct: &gguf_file::Content) -> Result<Self> {
        let model_kind = metadata_value(ct, "tokenizer.ggml.model")?
            .to_string()?
            .to_lowercase();
        let tokens = value_to_string_array(
            metadata_value(ct, "tokenizer.ggml.tokens")?,
            "tokenizer.ggml.tokens",
        )?;
        let (mut tokenizer, post_processor_base) = match model_kind.as_str() {
            "gpt2" => byte_level_tokenizer(ct, &tokens)?,
            "llama" => (sentencepiece_tokenizer(ct, &tokens)?, None),
            _ => crate::bail!("unsupported tokenizer model `{model_kind}`"),
        };

        let add_bos = metadata_value(ct, "tokenizer.ggml.add_bos_token")
            .and_then(|v| v.to_bool())
            .unwrap_or(false);
        let add_eos = metadata_value(ct, "tokenizer.ggml.add_eos_token")
            .and_then(|v| v.to_bool())
            .unwrap_or(false);
        let bos_id = metadata_value(ct, "tokenizer.ggml.bos_token_id")
            .and_then(gguf_value_to_u32)
            .ok();
        let eos_id = metadata_value(ct, "tokenizer.ggml.eos_token_id")
            .and_then(gguf_value_to_u32)
            .ok();

        // Compose existing post-processor with a template-based one if needed
        let template_pp = template_processor(&tokens, bos_id, eos_id, add_bos, add_eos);
        if template_pp.is_some() || post_processor_base.is_some() {
            let mut steps = Vec::new();
            if let Some(pp) = post_processor_base {
                steps.push(pp);
            }
            if let Some(tp) = template_pp {
                steps.push(tp);
            }
            let pp = if steps.len() == 1 {
                steps.pop().unwrap()
            } else {
                ProcessorSequence::new(steps).into()
            };
            tokenizer.with_post_processor(Some(pp));
        }

        // Mark special tokens so decode(skip_special_tokens = true) behaves as expected
        if let Ok(gguf_file::Value::Array(arr)) = metadata_value(ct, "tokenizer.ggml.token_type") {
            let mut specials = Vec::new();
            for (idx, v) in arr.iter().enumerate() {
                let ty = gguf_value_to_u32(v)?;
                // Aligns with llama_token_type: treat non-normal/non-byte tokens as special.
                let is_special = matches!(ty, 2..=5);
                if is_special {
                    if let Some(tok) = tokens.get(idx) {
                        specials.push(AddedToken::from(tok.clone(), true));
                    }
                }
            }
            if !specials.is_empty() {
                tokenizer
                    .add_special_tokens(specials)
                    .map_err(Error::wrap)?;
            }
        }

        let mut explicit_specials = HashSet::new();
        for key in [
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.pad_token_id",
            "tokenizer.ggml.sep_token_id",
            "tokenizer.ggml.unk_token_id",
        ] {
            if let Ok(val) = metadata_value(ct, key) {
                explicit_specials.insert(gguf_value_to_u32(val)?);
            }
        }
        if !explicit_specials.is_empty() {
            let specials: Vec<_> = explicit_specials
                .into_iter()
                .filter_map(|id| tokens.get(id as usize))
                .map(|tok| AddedToken::from(tok.clone(), true))
                .collect();
            if !specials.is_empty() {
                tokenizer
                    .add_special_tokens(specials)
                    .map_err(Error::wrap)?;
            }
        }

        Ok(tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::tokenizer::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

    fn splits(pre: &str, input: &str) -> Vec<String> {
        let pipeline = pipeline_from_pre(pre).unwrap();
        let mut pre_tokenized = PreTokenizedString::from(input);
        pipeline
            .pretokenizer
            .unwrap()
            .pre_tokenize(&mut pre_tokenized)
            .unwrap();
        pre_tokenized
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect()
    }

    // Sample made to test negative lookahead like (`\s+(?!\S)`).
    // If someone changes the backend to one that does not support backtracking regex the tests below will fail.
    const SAMPLE: &str = "Hello'Ve world 123\n\n  foo";

    #[test]
    fn qwen2_pretokenizer_splits() {
        assert_eq!(
            splits("qwen2", SAMPLE),
            [
                "Hello",
                "'Ve",
                "\u{120}world",
                "\u{120}",
                "1",
                "2",
                "3",
                "\u{10a}\u{10a}",
                "\u{120}",
                "\u{120}foo"
            ]
        );
    }

    fn sentencepiece_content(add_space_prefix: Option<bool>) -> gguf_file::Content {
        let tokens = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "a",
            "b",
            "\u{2581}a",
            "ab",
            "\u{2581}ab",
            "<0x0A>",
        ];
        let scores = [0f32, 0.0, 0.0, -10.0, -10.0, -10.0, -3.0, -2.0, -1.0, 0.0];
        let types = [2i32, 3, 3, 1, 1, 1, 1, 1, 1, 6];
        let mut metadata: HashMap<String, gguf_file::Value> = [
            (
                "tokenizer.ggml.model",
                gguf_file::Value::String("llama".to_string()),
            ),
            (
                "tokenizer.ggml.tokens",
                gguf_file::Value::Array(
                    tokens
                        .iter()
                        .map(|t| gguf_file::Value::String(t.to_string()))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.scores",
                gguf_file::Value::Array(scores.iter().map(|v| gguf_file::Value::F32(*v)).collect()),
            ),
            (
                "tokenizer.ggml.token_type",
                gguf_file::Value::Array(types.iter().map(|v| gguf_file::Value::I32(*v)).collect()),
            ),
            ("tokenizer.ggml.unknown_token_id", gguf_file::Value::U32(0)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        if let Some(add) = add_space_prefix {
            metadata.insert(
                "tokenizer.ggml.add_space_prefix".to_string(),
                gguf_file::Value::Bool(add),
            );
        }
        gguf_file::Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: Default::default(),
            tensor_data_offset: 0,
        }
    }

    #[test]
    fn sentencepiece_merges_follow_the_score_of_the_merged_piece() {
        let tokens: Vec<String> = ["a", "b", "c", "ab", "bc", "abc"]
            .iter()
            .map(|t| t.to_string())
            .collect();
        let scores = [0f32, 0.0, 0.0, -2.0, -1.0, -3.0];
        let merges = sentencepiece_merges(&tokens, &scores);
        let expected: Vec<(String, String)> = [("b", "c"), ("a", "b"), ("a", "bc"), ("ab", "c")]
            .iter()
            .map(|(l, r)| (l.to_string(), r.to_string()))
            .collect();
        assert_eq!(merges, expected);
    }

    #[test]
    fn sentencepiece_vocabularies_prefix_a_space_and_fall_back_to_bytes() {
        let tokenizer = Tokenizer::from_gguf(&sentencepiece_content(None)).unwrap();
        assert_eq!(tokenizer.encode("ab", false).unwrap().get_ids(), [8]);
        assert_eq!(tokenizer.encode("a\n", false).unwrap().get_ids(), [6, 9]);
        assert_eq!(tokenizer.encode("ab ab", false).unwrap().get_ids(), [8, 8]);
        assert_eq!(tokenizer.decode(&[8, 8], false).unwrap(), "ab ab");
        assert_eq!(tokenizer.decode(&[6, 9], false).unwrap(), "a\n");
    }

    #[test]
    fn sentencepiece_space_prefix_follows_the_metadata() {
        let tokenizer = Tokenizer::from_gguf(&sentencepiece_content(Some(false))).unwrap();
        assert_eq!(tokenizer.encode("ab", false).unwrap().get_ids(), [7]);
        assert_eq!(tokenizer.decode(&[8], false).unwrap(), " ab");
    }

    #[test]
    fn sentencepiece_scores_must_cover_the_vocabulary() {
        let mut content = sentencepiece_content(None);
        content.metadata.insert(
            "tokenizer.ggml.scores".to_string(),
            gguf_file::Value::Array(vec![gguf_file::Value::F32(0.0)]),
        );
        assert!(Tokenizer::from_gguf(&content).is_err());
    }

    #[test]
    fn unknown_tokenizer_models_are_refused() {
        let mut content = sentencepiece_content(None);
        content.metadata.insert(
            "tokenizer.ggml.model".to_string(),
            gguf_file::Value::String("bert".to_string()),
        );
        assert!(Tokenizer::from_gguf(&content).is_err());
    }

    #[test]
    fn llama3_pretokenizer_splits() {
        // Differs from qwen2 only in digit grouping: `\p{N}{1,3}` vs `\p{N}`.
        assert_eq!(
            splits("llama3", SAMPLE),
            [
                "Hello",
                "'Ve",
                "\u{120}world",
                "\u{120}",
                "123",
                "\u{10a}\u{10a}",
                "\u{120}",
                "\u{120}foo"
            ]
        );
    }
}
