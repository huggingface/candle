//! Compute kernel dispatch facades.

pub mod add_rms_norm_slang;
pub mod affine;
pub mod argmax_reduce_slang;
pub mod argsort_slang;
pub mod binary_slang;
pub mod cmp_slang;
pub mod const_fill_bytes;
pub mod const_set;
pub mod conv_slang;
pub mod copy2d_slang;
pub mod decode_attention_slang;
pub mod decode_token_select_slang;
pub mod dequant_slang;
pub mod dispatch;
pub mod dp4a_gemm_slang;
pub mod dp4a_probe_slang;
pub mod fused_moe_gemm_slang;
pub mod fused_quant_gemm_slang;
pub mod gather_idx_slang;
pub mod gemm;
pub mod index_add_slang;
pub mod kv_row_copy_slang;
pub mod layer_norm_slang;
pub mod pool2d_slang;
pub mod post_rms_norm_add_slang;
pub mod qk_norm_rope_kv_slang;
pub mod quantize_lhs_i8_slang;
pub mod reduce_slang;
pub mod rms_norm_slang;
pub mod rope_slang;
pub mod rotary_emb_int_slang;
pub mod scatter_slang;
pub mod sigmoid_slang;
pub mod softmax_slang;
pub mod test_printf;
pub mod to_dtype_slang;
pub mod unary_slang;
pub mod upsample_slang;
pub mod where_slang;
pub mod zero_fill;

pub use add_rms_norm_slang::call_add_rms_norm_slang;
pub use affine::{call_affine_coopmat_slang, call_affine_slang, call_affine_wg_coopmat_slang};
pub use argmax_reduce_slang::call_argmax_reduce_slang;
pub use argsort_slang::call_argsort_slang;
pub use binary_slang::call_binary_slang;
pub use cmp_slang::call_cmp_slang;
pub use const_fill_bytes::call_const_fill_bytes;
pub use const_set::{
    call_const_set_bf16, call_const_set_f16, call_const_set_f32, call_const_set_f64,
    call_const_set_f8e4m3, call_const_set_i64, call_const_set_u32, call_const_set_u8,
};
pub use conv_slang::call_conv_slang;
pub use copy2d_slang::call_copy2d_slang;
pub use decode_attention_slang::{
    call_decode_attention_graph_slang, call_decode_attention_slang, DECODE_ATTENTION_CHUNK,
};
pub use decode_token_select_slang::{call_copy_token_u32_slang, call_decode_token_select_slang};
pub use dequant_slang::call_dequantize_slang;
pub use dp4a_gemm_slang::{call_fused_q8_0_gemm_dp4a, call_fused_q8_0_gemm_dp4a_argmax};
pub use dp4a_probe_slang::call_dp4a_probe_slang;
pub use fused_moe_gemm_slang::call_fused_moe_gemm_slang;
pub use fused_quant_gemm_slang::{call_fused_quant_gemm_argmax_slang, call_fused_quant_gemm_slang};
pub use gather_idx_slang::call_gather_idx_slang;
pub use gemm::{
    call_gemm_coopmat_f32_out, call_gemm_fp8_coopmat, call_gemm_quant_coopmat, call_gemm_slang,
    call_gemm_wg_coopmat,
};
pub use index_add_slang::call_index_add_slang;
pub use kv_row_copy_slang::{call_kv_row_copy_slang, call_kv_rows_copy_slang};
pub use layer_norm_slang::call_layer_norm_slang;
pub use pool2d_slang::call_pool2d_slang;
pub use post_rms_norm_add_slang::call_post_rms_norm_add_slang;
pub use qk_norm_rope_kv_slang::{call_qk_norm_rope_kv_graph_slang, call_qk_norm_rope_kv_slang};
pub use quantize_lhs_i8_slang::call_quantize_lhs_i8;
pub use reduce_slang::call_reduce_slang;
pub use rms_norm_slang::call_rms_norm_slang;
pub use rope_slang::call_rope_slang;
pub use rotary_emb_int_slang::call_rotary_emb_int_slang;
pub use scatter_slang::call_scatter_slang;
pub use sigmoid_slang::call_sigmoid_slang;
pub use softmax_slang::call_softmax_slang;
pub use test_printf::call_test_printf;
pub use to_dtype_slang::call_to_dtype_slang;
pub use unary_slang::call_unary_slang;
pub use upsample_slang::call_upsample_slang;
pub use where_slang::call_where_slang;
pub use zero_fill::call_zero_fill;
