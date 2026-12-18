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
