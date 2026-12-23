# candle-core

Candle's core crate provides tensors, automatic differentiation, and compute
backends. You can use the CPU backend without enabling any Cargo features.

## Quickstart

```sh
cargo new candle-quickstart
cd candle-quickstart
cargo add candle-core
```

Replace `src/main.rs` with the example below and run `cargo run`.

```rust
use candle_core::{Device, Result, Tensor};

fn main() -> Result<()> {
    let rows = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let columns = rows.t()?;

    assert_eq!(rows.dims(), &[2, 3]);
    assert_eq!(rows.stride(), &[3, 1]);
    assert_eq!(columns.dims(), &[3, 2]);
    assert_eq!(columns.stride(), &[1, 3]);
    assert!(!columns.is_contiguous());

    // Each output entry is the dot product of two input rows.
    let product = rows.matmul(&columns)?;
    assert_eq!(
        product.to_vec2::<f32>()?,
        vec![vec![14., 32.], vec![32., 77.]]
    );
    Ok(())
}
```

A stride is the number of storage elements skipped when an index advances by
one along an axis. Here, `t()` swaps the dimensions and strides while sharing the
same storage. Matrix multiplication can use this transposed view directly.
When an operation requires contiguous storage, `columns.contiguous()?`
copies the view into row-major order.

See the [`Tensor` API reference](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html)
for more operations and the [Candle book](https://huggingface.github.io/candle/)
for tutorials and backend setup.
