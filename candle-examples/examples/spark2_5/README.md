## Spark2_5 (Spark-X2.5 / Spark-X2.6)

Spark-X2.5 and Spark-X2.6 are dense decoder-only models from iFlytek sharing the
`spark2_5` architecture (X2.6 keeps the X2.5 architecture; gains come from
post-training). The architecture combines grouped-query attention with a fused
q/k/v projection, a per-head sigmoid output gate, a 3:1 sliding-window (512) /
full-attention layer layout, and per-layer-type partial RoPE (full-attention
layers rotate 25% of the head dims with theta 5e6; sliding layers rotate all
dims with theta 1e4). Word embeddings are tied and the native context is 1M
tokens.

Checkpoints:

- [XHToken/Spark-X2.5-1.7B](https://huggingface.co/XHToken/Spark-X2.5-1.7B)
- [XHToken/Spark-X2.5-4B](https://huggingface.co/XHToken/Spark-X2.5-4B)
- [XHToken/Spark-X2.6-1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B)
- [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B)

### Running with CUDA

```bash
cargo run --example spark2_5 --release --features cuda -- --which spark-x2.6-1.7b --prompt "The capital of France is"
cargo run --example spark2_5 --release --features cuda -- --which spark-x2.5-1.7b --prompt "The capital of France is"
```

### Running with Metal

```bash
cargo run --example spark2_5 --release --features metal -- --which spark-x2.6-1.7b --prompt "The capital of France is"
```

### Running with CPU

```bash
cargo run --example spark2_5 --release -- --cpu --prompt "The capital of France is"
```

### Running with local weights

```bash
cargo run --example spark2_5 --release -- \
  --config-file /path/Spark-X2.6-1.7B/config.json \
  --tokenizer-file /path/Spark-X2.6-1.7B/tokenizer.json \
  --weight-files /path/Spark-X2.6-1.7B/model.safetensors \
  --prompt "The capital of France is"
```

### Chat template

The instruct checkpoints use the following turn markers (see the checkpoint's
`tokenizer_config.json` for the full template, including tool calling):

```
<｜start▁of▁sentence｜><|User|>{user_message}<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|>
```
