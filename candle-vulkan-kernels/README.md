# candle-vulkan-kernels

Slang compute shaders in `shaders/` compiled to SPIR-V at build time by
`slangc` (see `build.rs`) and executed through a direct `ash` +
`gpu-allocator` runtime (`src/runtime/`). There is no `vulkano` dependency:
the old `vulkano` runtime was replaced by the `ash` runtime in
`src/runtime/` while keeping the backend's batching and pooling behavior.

This crate's V1 scope is the Vulkan runtime, buffer/descriptor/pipeline
machinery, and the core/basic kernels: construction and transfer
(`zero_fill`, `const_fill_bytes`, `const_set*`, `copy2d*`), elementwise
(`unary*`, `binary*`, `cmp*`, `where*`, `affine*`), `reduce*`,
`gather_idx*`, `index_add*`, `scatter*`, and the `to_dtype*` conversions.

V2 adds the dense op family: convolution (`conv`, `conv_f16`, `conv_f64`,
`conv_bf16`), pooling (`pool2d*`), upsampling (`upsample*`), tiled and
cooperative-matrix GEMM (`gemm*`, `gemm_coopmat*`, `gemm_coopmat_wg*`,
`affine_coopmat*`, `affine_coopmat_wg*`, including the `-DCOOPMAT_CONVERT`
register-conversion variants and fused bias epilogues), `argsort`, the
fused norms (`rms_norm`, `layer_norm`, `add_rms_norm`,
`post_rms_norm_add`), `sigmoid`, `softmax`, rotary embeddings (`rope`,
`rope` batched/THD entries, `rotary_emb_int`), and `quantize_lhs_i8`.
Quantized/FP8 kernels and fused model paths are added in later PRs.

The cooperative-matrix and workgroup-scope GEMM/affine shaders are compiled
with the SPIR-V 1.4/1.6 cooperative-matrix capabilities (`COOPMAT_SHADERS`,
`WG_SHADERS`, `COOPMAT_CONVERT_SHADERS` in `build.rs`); `rms_norm` uses
`-fp-mode precise`; `conv_bf16` gets a native-`BFloat16` variant. Their
runtime selection is feature- and probe-gated in `candle-core`'s Vulkan
device.

## Shader modules

Code that is shared by many kernels lives in Slang module files — files with
a `module` declaration and no entry points of their own. Kernels pull the
shared code in with `import`:

- `bf16_type.slang`: bf16 <-> float encode/decode helpers.
- `f8e4m3_type.slang`: f8e4m3 <-> float encode/decode helpers.
- `sat_cast.slang`: saturating f32 -> integer conversions.
- `sat_cast_f64.slang`: saturating f64 -> integer conversions, kept in a
  separate module so non-f64 shaders do not require `shaderFloat64`.
- `common_*.slang`: the shared push-constant `Params` layouts for each kernel
  family (`common_affine`, `common_argsort`, `common_binary`, `common_cmp`,
  `common_const_fill_bytes`, `common_const_set`, `common_conv`,
  `common_copy2d`, `common_gather_idx`, `common_gemm`, `common_index_add`,
  `common_norm`, `common_pool2d`, `common_reduce`, `common_rope`,
  `common_rotary_emb_int`, `common_scatter`, `common_sigmoid`, `common_softmax`,
  `common_unary`, `common_upsample`, `common_where`, `common_zero_fill`).

Non-f64 shaders use `float` push-constant parameters and never declare
`double`; only the `*_f64.slang` shaders (and `sat_cast_f64.slang`) use
`double`. The host checks `VulkanDevice::supports_f64()` before dispatching
any f64 kernel and returns a clean error when the device lacks
`shaderFloat64`.

`build.rs` never compiles a module file standalone; it compiles every other
`.slang` file in `shaders/` and passes `shaders/` as an include path when
compiling the test shaders in `shaders/test/`.

## Build-time environment variables

The `slangc` used is the one built from source by the `shader-slang-dev`
build dependency (never a `slangc` from the `PATH`). Building the crate
therefore needs a C/C++ toolchain, `cmake`, and `git`.

`build.rs` honors the following environment variables when invoking
`slangc`:

- `SLANGCFLAGS`: extra flags, space-separated, appended to every slangc
  invocation.
- `CANDLE_VULKAN_SLANG_OPT`: override for the slangc optimization flag.
  The value is passed to slangc as-is (e.g. `-O2`); `none` (case
  insensitive) or an empty value disables the flag. Takes precedence
  over `CANDLE_VULKAN_SLANG_NO_OPT` and the `PROFILE` default below.
- `CANDLE_VULKAN_SLANG_NO_OPT`: set to any value other than `0` to
  disable the optimization flag even when the `PROFILE` default would
  add one.
- `PROFILE` (set by cargo): when it is `release` and neither override is
  set, slangc is invoked with `-O3`; other profiles use the slangc
  default.

## Dependency pins and upstreaming

The workspace pins two git dependencies because the required functionality
is not in a crates.io release yet:

- `ash` at `https://github.com/ash-rs/ash` rev
  `69caaf042f4a570e0a353ad6d5b72878fb0c77fa` (also in
  `[patch.crates-io]` at the workspace root). The needed headers and
  extensions (`VK_NV_cooperative_matrix2`, `VK_EXT_shader_float8`) are newer
  than the crates.io `0.38.0+1.3.281` release.
- `gpu-allocator` at `https://github.com/amejia1/gpu-allocator` rev
  `d43dc462b4a4754fd379ef8b517c8b7edf5f825d`, a fork of upstream `fc22df0`
  with one commit (`d43dc46`, "Use ash master's pNext builder API") adapting
  it to ash master.

Both are git dependencies without a `version`, plus the root
`[patch.crates-io]` entry. `cargo publish` will reject
`candle-vulkan-kernels`/`candle-core` with git dependencies until they are
replaced.

Release path / gate:

1. Upstream the single `gpu-allocator` commit (or pin a crates.io release
   once it exists).
2. Land/release an `ash` release containing the required headers and
   extensions, then replace both git pins with crates.io versions and delete
   `[patch.crates-io]`.
3. Add `cargo publish --dry-run` for `candle-vulkan-kernels` and
   `candle-core` to the release gate.

## Debugging shaders with `printf`

The validation-layer `printf` path is exercised by the `test_printf` test
shader (`shaders/test/test_printf.slang`). Install the Vulkan validation
layers (`.devops/Dockerfile` includes `vulkan-validationlayers`) and run:

```sh
VK_LAYER_PRINTF_ENABLE=1 VK_LAYER_PRINTF_TO_STDOUT=1 \
    cargo test --features vulkan --test vulkan_integration_tests \
    -- test_vulkan_shader_printf --exact
```

The test prints one line per supported scalar type (including f64; skipped
automatically on devices without `shaderFloat64`). Never run it on a
`PHYSICAL_DEVICE_TYPE_CPU` (llvmpipe) device. The `.devops` container and
its scripts are documented in [`.devops/README.md`](../.devops/README.md).
