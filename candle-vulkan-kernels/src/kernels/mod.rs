//! Compute kernel dispatch facades.

pub mod affine;
pub mod binary_slang;
pub mod cmp_slang;
pub mod const_fill_bytes;
pub mod const_set;
pub mod copy2d_slang;
pub mod dispatch;
pub mod gather_idx_slang;
pub mod index_add_slang;
pub mod reduce_slang;
pub mod scatter_slang;
pub mod test_printf;
pub mod to_dtype_slang;
pub mod unary_slang;
pub mod where_slang;
pub mod zero_fill;

pub use affine::call_affine_slang;
pub use binary_slang::call_binary_slang;
pub use cmp_slang::call_cmp_slang;
pub use const_fill_bytes::call_const_fill_bytes;
pub use const_set::{
    call_const_set_bf16, call_const_set_f16, call_const_set_f32, call_const_set_f64,
    call_const_set_f8e4m3, call_const_set_i64, call_const_set_u32, call_const_set_u8,
};
pub use copy2d_slang::call_copy2d_slang;
pub use gather_idx_slang::call_gather_idx_slang;
pub use index_add_slang::call_index_add_slang;
pub use reduce_slang::call_reduce_slang;
pub use scatter_slang::call_scatter_slang;
pub use test_printf::call_test_printf;
pub use to_dtype_slang::call_to_dtype_slang;
pub use unary_slang::call_unary_slang;
pub use where_slang::call_where_slang;
pub use zero_fill::call_zero_fill;
