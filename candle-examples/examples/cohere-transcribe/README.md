# candle-cohere-transcribe: speech recognition

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is a
speech recognition model. It has a Conformer encoder and a Transformer decoder, and a CTC
head that gives word-level timestamps.

## Running the example

```bash
cargo run --example cohere-transcribe --release --features symphonia,rubato,cuda
```

With no `--input`, the example transcribes a short clip of JFK's inaugural address:

```
And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

Name the language of other audio, and add `--timestamps` for per-word times. Audio longer
than 35 s is split at quiet points automatically.

```bash
cargo run --example cohere-transcribe --release --features symphonia,rubato,cuda -- \
    --input interview.mp3 --language ja --timestamps
```

```
[    0.32 -     0.56] And
[    0.56 -     0.96] so
[    0.96 -     1.28] my
[    1.28 -     1.60] fellow
[    1.60 -     2.32] Americans
...
```

Remove `cuda` (or pass `--cpu`) to run on the CPU. On the GPU the model runs in bf16, its
native precision. On the CPU it runs in f32.

## Command line options

- `--input`: Audio file to transcribe, in any format symphonia can read. Defaults to the JFK
  sample.
- `--language`: The spoken language, as a two-letter code (`en`, `ja`, `de`, `fr`, `zh`,
  ...). Defaults to `en`.
- `--timestamps`: Print the start and end time of each word or token.
- `--no-punctuation`: Output text without punctuation or capitalization.
- `--cpu`: Run on the CPU even if a GPU is available.
- `--model-id`: Defaults to `CohereLabs/cohere-transcribe-2.0`.

## Accuracy

Compared with the `transformers` implementation, the port decodes the same tokens and gives
the same timestamps in f32. Across 1000 Japanese clips and 24 minutes of long-form audio in
bf16, the character error rate differs by at most 0.17 points
([benchmark](https://github.com/nkavassalis/evul-subs/blob/main/bench/RESULTS.md)).
