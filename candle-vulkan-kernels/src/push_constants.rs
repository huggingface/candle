//! Push-constant parameter blocks for compute kernels.
//!
//! Kernels whose parameters are a handful of scalars receive them through
//! the pipeline's push constant block instead of a dedicated storage
//! buffer. This removes a per-dispatch parameter buffer upload (the
//! dominant `Buffer::from_iter` cost in profiling) and lets the parameter
//! mix carry the host types verbatim: `usize` as `uint64_t`, `f64` as
//! `double`.
//!
//! Non-f64 kernels use `float` parameters so their shaders never require
//! the `shaderFloat64` device feature; the f64 kernels have separate
//! `*F64` parameter blocks.
//!
//! Every struct below must byte-for-byte match the `layout(push_constant)`
//! block of the corresponding Slang shader (std430 layout).

use bytemuck::AnyBitPattern;

/// `to_dtype` shader: `layout(push_constant) uint64_t g_Count;`
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ToDtypeParams {
    /// Number of elements to convert.
    pub count: u64,
}

/// Non-f64 `affine` shaders: `Params { uint64_t total; float mul; float add; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct AffineParams {
    /// Number of elements.
    pub total: u64,
    /// Multiplicand.
    pub mul: f32,
    /// Addend.
    pub add: f32,
}

/// `affine_f64` shader: `F64Params { uint64_t total; double mul; double add; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct AffineParamsF64 {
    /// Number of elements.
    pub total: u64,
    /// Multiplicand, full `f64` precision.
    pub mul: f64,
    /// Addend, full `f64` precision.
    pub add: f64,
}

/// Non-f64 `unary` shader: `Params { uint64_t count; float extra; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct UnaryParams {
    /// Number of elements.
    pub count: u64,
    /// Op-specific extra parameter (`pow` exponent, `elu` alpha).
    pub extra: f32,
}

/// `unary_f64` shader: `F64Params { uint64_t count; double extra; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct UnaryParamsF64 {
    /// Number of elements.
    pub count: u64,
    /// Op-specific extra parameter (`pow` exponent, `elu` alpha),
    /// full `f64` precision.
    pub extra: f64,
}

/// `const_set` shader: `Params { uint64_t count; float value; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConstSetParams {
    /// Number of elements to fill.
    pub count: u64,
    /// Value to write.
    pub value: f32,
}

/// `const_set_i64` shader: `I64Params { uint64_t count; int64_t value; }`.
/// Native-width so `Tensor::full` with an i64 constant is not round-tripped
/// through an f32 (which only keeps 24 bits).
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConstSetI64Params {
    pub count: u64,
    pub value: i64,
}

/// `const_set_u32` shader: `U32Params { uint64_t count; uint32_t value; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConstSetU32Params {
    pub count: u64,
    pub value: u32,
}

/// `const_set_f64` shader: `F64Params { uint64_t count; double value; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConstSetF64Params {
    pub count: u64,
    pub value: f64,
}

/// `const_fill_bytes` shader: `Params { uint64_t count; uint32_t pattern; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConstFillBytesParams {
    /// Number of bytes to fill.
    pub count: u64,
    /// 4-byte pattern stamped byte-wise.
    pub pattern: u32,
}

/// `zero_fill` shader: `Params { uint64_t count; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ZeroFillParams {
    /// Number of elements to zero.
    pub count: u64,
}

/// `copy2d` shader:
/// `Params { uint64_t d1; uint64_t d2; uint64_t src_stride;
/// uint64_t dst_stride; uint64_t src_offset; uint64_t dst_offset; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct Copy2dParams {
    /// Number of rows.
    pub d1: u64,
    /// Row length (elements).
    pub d2: u64,
    /// Source row stride.
    pub src_stride: u64,
    /// Destination row stride.
    pub dst_stride: u64,
    /// Source first-element offset.
    pub src_offset: u64,
    /// Destination first-element offset.
    pub dst_offset: u64,
}

/// `scatter` shader:
/// `Params { uint64_t dst_dim_len; uint64_t dst_right_len;
/// uint64_t ids_dim_len; uint64_t ids_right_len; uint64_t ids_left_len; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ScatterParams {
    /// Length of the dst scatter dim.
    pub dst_dim_len: u64,
    /// Elements right of the scatter dim in dst.
    pub dst_right_len: u64,
    /// Length of the ids index dim.
    pub ids_dim_len: u64,
    /// Elements right of the index dim in ids.
    pub ids_right_len: u64,
    /// Elements left of the index dim in ids.
    pub ids_left_len: u64,
}

/// `index_add` shader:
/// `Params { uint64_t count; uint64_t post_dim; uint64_t nsrc;
/// uint64_t max_idx; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct IndexAddParams {
    /// Number of output elements.
    pub count: u64,
    /// Post-dim length.
    pub post_dim: u64,
    /// Number of sources.
    pub nsrc: u64,
    /// Maximum index.
    pub max_idx: u64,
}

/// `gather_idx` shader:
/// `Params { uint64_t count; uint64_t block_len; uint64_t emb_h;
/// uint64_t dst_offset; }`. The `main` entry reads only
/// `count`/`block_len`/`emb_h`; the gather-rows/index-select entries also
/// read `dst_offset`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct GatherIdxParams {
    /// Total number of output elements.
    pub count: u64,
    /// Block length.
    pub block_len: u64,
    /// Embedding row stride (output offset for the `main` entry).
    pub emb_h: u64,
    /// Destination offset.
    pub dst_offset: u64,
}

/// `reduce_ops` shader: `Params { uint64_t rows; uint64_t cols; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ReduceParams {
    /// Number of rows.
    pub rows: u64,
    /// Number of columns.
    pub cols: u64,
}

/// `cmp` shader:
/// `Params { uint64_t count; uint64_t lhs_ndim; uint64_t rhs_ndim;
/// uint64_t lhs_dims[4]; uint64_t rhs_dims[4]; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct CmpParams {
    /// Number of output elements.
    pub count: u64,
    /// LHS ndim.
    pub lhs_ndim: u64,
    /// RHS ndim.
    pub rhs_ndim: u64,
    /// LHS dims (rightmost first).
    pub lhs_dims: [u64; 4],
    /// RHS dims (rightmost first).
    pub rhs_dims: [u64; 4],
}

/// `where` shader:
/// `Params { uint64_t count; uint64_t ndim; uint64_t pred_dims[4];
/// uint64_t true_dims[4]; uint64_t false_dims[4]; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct WhereParams {
    /// Number of output elements.
    pub count: u64,
    /// Number of dims.
    pub ndim: u64,
    /// Pred dims (rightmost first).
    pub pred_dims: [u64; 4],
    /// True dims (rightmost first).
    pub true_dims: [u64; 4],
    /// False dims (rightmost first).
    pub false_dims: [u64; 4],
}

/// `binary` shader:
/// `Params { uint64_t count; uint64_t lhs_ndim; uint64_t rhs_ndim;
/// uint64_t lhs_dims[8]; uint64_t rhs_dims[8]; uint64_t lhs_data_ndim;
/// uint64_t lhs_data_dims[8]; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct BinaryParams {
    /// Number of output elements.
    pub count: u64,
    /// LHS ndim.
    pub lhs_ndim: u64,
    /// RHS ndim.
    pub rhs_ndim: u64,
    /// LHS dims (rightmost first).
    pub lhs_dims: [u64; 8],
    /// RHS dims (rightmost first).
    pub rhs_dims: [u64; 8],
    /// LHS data ndim (storage dims after broadcasting).
    pub lhs_data_ndim: u64,
    /// LHS data dims (rightmost first).
    pub lhs_data_dims: [u64; 8],
}

/// `rms_norm`/`layer_norm`/`add_rms_norm`/`post_rms_norm_add` shaders:
/// `Params { uint64_t n_rows; uint64_t n; float eps; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct NormParams {
    /// Number of rows.
    pub n_rows: u64,
    /// Row length (the normalized dim).
    pub n: u64,
    /// Epsilon; f32 so the non-f64 norm shaders do not require
    /// `shaderFloat64`.
    pub eps: f32,
}

/// `kv_row_copy` shader: layout `Params { uint64_t heads; uint64_t head_dim;
/// uint64_t row; uint64_t stride; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct KvRowCopyParams {
    /// Number of KV heads.
    pub heads: u64,
    /// Dimension of each head.
    pub head_dim: u64,
    /// Row index the new k/v rows are written to.
    pub row: u64,
    /// Head stride of the pre-allocated caches (in elements).
    pub stride: u64,
}

/// `upsample` shader:
/// `Params { uint64_t planes; uint64_t d0..d3; float scale_h; float scale_w;
/// uint64_t align; }`. The `dN` fields hold the src/dst extents; the
/// scale fields are only used by the bilinear entry point.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct UpsampleParams {
    /// Number of planes (batch x channels).
    pub planes: u64,
    /// First src/dst extent (nearest1d: src_sz).
    pub d0: u64,
    /// Second extent (nearest1d: dst_sz).
    pub d1: u64,
    /// Third extent (2d: dst_h).
    pub d2: u64,
    /// Fourth extent (2d: dst_w).
    pub d3: u64,
    /// Vertical scale factor (bilinear only), f32 so the non-f64 shaders do
    /// not require `shaderFloat64`.
    pub scale_h: f32,
    /// Horizontal scale factor (bilinear only).
    pub scale_w: f32,
    /// 1 if `align_corners` (bilinear only).
    pub align: u64,
}

/// `decode_attention` shader:
/// `Params { uint64_t num_heads; uint64_t num_kv_heads; uint64_t head_dim;
/// uint64_t kv_len; uint64_t kv_stride; float scale; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct DecodeAttentionParams {
    /// Number of query heads.
    pub num_heads: u64,
    /// Number of key/value heads.
    pub num_kv_heads: u64,
    /// Head dimension.
    pub head_dim: u64,
    /// Number of cached key/value positions.
    pub kv_len: u64,
    /// Element stride between consecutive kv heads (`>= kv_len *
    /// head_dim`; equal for a contiguous cache).
    pub kv_stride: u64,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// `decode_attention_graph` shader:
/// `Params { uint64_t num_heads; uint64_t num_kv_heads; uint64_t head_dim;
/// uint64_t kv_len; uint64_t kv_stride; float scale; uint64_t max_chunks; }`.
/// `kv_len` is ignored by the shader (read from the GraphParams buffer);
/// `max_chunks` is the fixed scratch layout/dispatch capacity.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct DecodeAttentionGraphParams {
    /// Number of query heads.
    pub num_heads: u64,
    /// Number of key/value heads.
    pub num_kv_heads: u64,
    /// Head dimension.
    pub head_dim: u64,
    /// Placeholder (unused; dynamic length comes from GraphParams).
    pub kv_len: u64,
    /// Element stride between consecutive kv heads.
    pub kv_stride: u64,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Fixed maximum number of CHUNK-sized KV chunks.
    pub max_chunks: u64,
}

/// `sigmoid` shader: `Params { uint64_t count; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct SigmoidParams {
    /// Number of elements.
    pub count: u64,
}

/// `softmax` shader: `Params { uint64_t n_rows; uint64_t n; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct SoftmaxParams {
    /// Number of rows.
    pub n_rows: u64,
    /// Row length.
    pub n: u64,
}

/// `pool2d` shader:
/// `Params { uint64_t planes; uint64_t h; uint64_t w; uint64_t k_h;
/// uint64_t k_w; uint64_t s_h; uint64_t s_w; uint64_t h_out;
/// uint64_t w_out; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct Pool2dParams {
    /// Number of planes (batch x channels).
    pub planes: u64,
    /// Input height.
    pub h: u64,
    /// Input width.
    pub w: u64,
    /// Kernel height.
    pub k_h: u64,
    /// Kernel width.
    pub k_w: u64,
    /// Stride height.
    pub s_h: u64,
    /// Stride width.
    pub s_w: u64,
    /// Output height.
    pub h_out: u64,
    /// Output width.
    pub w_out: u64,
}

/// `conv` shader:
/// `Params { uint64_t b; uint64_t c_in; uint64_t c_out; uint64_t k1;
/// uint64_t k2; uint64_t i1; uint64_t i2; uint64_t o1; uint64_t o2;
/// uint64_t padding; uint64_t stride; uint64_t dilation; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ConvParams {
    /// Batch size.
    pub b: u64,
    /// Input channels.
    pub c_in: u64,
    /// Output channels.
    pub c_out: u64,
    /// Kernel extent 1 (kernel size for 1D, k_h for 2D).
    pub k1: u64,
    /// Kernel extent 2 (k_w for 2D, 0 for 1D).
    pub k2: u64,
    /// Input extent 1 (length for 1D, height for 2D).
    pub i1: u64,
    /// Input extent 2 (width for 2D, 0 for 1D).
    pub i2: u64,
    /// Output extent 1.
    pub o1: u64,
    /// Output extent 2.
    pub o2: u64,
    /// Padding.
    pub padding: u64,
    /// Stride.
    pub stride: u64,
    /// Dilation.
    pub dilation: u64,
}

/// `qk_norm_rope_kv` shader: `Params { uint64_t head_dim; uint64_t q_heads;
/// uint64_t kv_heads; uint64_t cache_stride; uint64_t cache_row; float eps; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct QkNormRopeKvParams {
    /// Head dimension (last dim).
    pub head_dim: u64,
    /// Number of query heads.
    pub q_heads: u64,
    /// Number of key/value heads.
    pub kv_heads: u64,
    /// Element stride between consecutive cache heads.
    pub cache_stride: u64,
    /// Cache row written by the fused append.
    pub cache_row: u64,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// `rope` shader: `Params { uint64_t bh; uint64_t t; uint64_t d;
/// uint64_t h; uint64_t cs_stride; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct RopeParams {
    /// Batch x heads (batch for the THD layout).
    pub bh: u64,
    /// Sequence length.
    pub t: u64,
    /// Head dimension.
    pub d: u64,
    /// Number of heads (1 for the unbatched 2D entry).
    pub h: u64,
    /// Cos/sin batch stride (`t * d / 2` for batched cos/sin, else 0).
    pub cs_stride: u64,
}

/// `rotary_emb_int` shader:
/// `Params { uint64_t b; uint64_t h; uint64_t t; uint64_t d;
/// uint64_t unbatched; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct RotaryEmbIntParams {
    /// Batch size.
    pub b: u64,
    /// Number of heads.
    pub h: u64,
    /// Sequence length.
    pub t: u64,
    /// Head dimension.
    pub d: u64,
    /// 1 for the unbatched layout.
    pub unbatched: u64,
}

/// `argsort` shader: `Params { uint64_t rows; uint64_t cols; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ArgsortParams {
    /// Number of rows.
    pub rows: u64,
    /// Row length (the sorted dim).
    pub cols: u64,
}

/// `gemm` (tiled) shader:
/// `Params { uint64_t batch; uint64_t m; uint64_t n; uint64_t k;
/// uint64_t rhs_transposed; uint64_t sk; uint64_t sn; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct GemmParams {
    /// Number of batches.
    pub batch: u64,
    /// Output rows.
    pub m: u64,
    /// Output columns.
    pub n: u64,
    /// Reduction extent.
    pub k: u64,
    /// 1 if the RHS is stored transposed.
    pub rhs_transposed: u64,
    /// LHS stride over k.
    pub sk: u64,
    /// LHS stride over n (0 for the contiguous layout).
    pub sn: u64,
}

/// `dequant` shader: `Params { uint64_t num_blocks; uint64_t src_offset; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct DequantParams {
    /// Number of quantized blocks to dequantize.
    pub num_blocks: u64,
    /// Byte offset into `g_Src` where the first block starts.
    pub src_offset: u64,
}

/// FP8 GEMM shader:
/// `Params { uint m; uint n; uint k; uint rhs_transposed; float scale_a; float scale_b; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct Fp8GemmParams {
    /// Output rows.
    pub m: u32,
    /// Output columns.
    pub n: u32,
    /// Reduction extent.
    pub k: u32,
    /// 1 when the rhs is stored as `[n,k]` (transposed).
    pub rhs_transposed: u32,
    /// Scale applied to the lhs tensor.
    pub scale_a: f32,
    /// Scale applied to the rhs tensor.
    pub scale_b: f32,
}

/// fused quant GEMM shaders: `Params { uint64_t m; uint64_t n; uint64_t k; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct FusedQuantGemmParams {
    /// Output rows.
    pub m: u64,
    /// Output columns.
    pub n: u64,
    /// Reduction extent.
    pub k: u64,
}

/// fused routed-MoE GEMM shaders
/// (`Params { uint64_t n; uint64_t k; uint64_t weight_expert_bytes; }`):
/// the per-expert output/input dims and the byte size of one expert
/// (n, k) quantized slice, used to offset the weight buffer by the
/// route selected expert.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct FusedMoeGemmParams {
    /// Per-expert output dim.
    pub n: u64,
    /// Per-expert input dim.
    pub k: u64,
    /// Byte size of one expert (n, k) quantized slice.
    pub weight_expert_bytes: u64,
}

/// `argmax_reduce` shader: `layout(push_constant) uint64_t g_Params.n;`
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct ArgmaxReduceParams {
    /// Number of per-workgroup argmax partials.
    pub n: u64,
}

/// `kv_rows_copy` shader: `Params { uint64_t heads; uint64_t rows;
/// uint64_t head_dim; uint64_t dst_row; uint64_t dst_stride; }`.
#[repr(C)]
#[derive(Clone, Copy, AnyBitPattern)]
pub struct KvRowsCopyParams {
    /// Number of KV heads.
    pub heads: u64,
    /// Number of rows appended per head.
    pub rows: u64,
    /// Head dimension.
    pub head_dim: u64,
    /// First destination cache row written.
    pub dst_row: u64,
    /// Element stride between consecutive cache heads.
    pub dst_stride: u64,
}
