#![allow(clippy::too_many_arguments)]

pub mod err;
pub mod kernel;
pub mod kernel_ash;
pub mod kernels;
pub mod push_constants;
pub mod runtime;
pub mod source;

pub use err::VulkanKernelError;
#[cfg(feature = "vulkan-debug")]
pub use kernel::trace_counts;
pub use kernel::KernelName;
pub use kernel_ash::AshKernels;
pub use kernels::{
    call_add_rms_norm_slang, call_affine_coopmat_slang, call_affine_slang,
    call_affine_wg_coopmat_slang, call_argmax_reduce_slang, call_argsort_slang, call_binary_slang,
    call_cmp_slang, call_const_fill_bytes, call_const_set_bf16, call_const_set_f16,
    call_const_set_f32, call_const_set_f64, call_const_set_f8e4m3, call_const_set_i64,
    call_const_set_u32, call_const_set_u8, call_conv_slang, call_copy2d_slang,
    call_copy_token_u32_slang, call_decode_attention_graph_slang, call_decode_attention_slang,
    call_decode_token_select_slang, call_dequantize_slang, call_dp4a_probe_slang,
    call_fused_moe_gemm_slang, call_fused_q8_0_gemm_dp4a, call_fused_q8_0_gemm_dp4a_argmax,
    call_fused_quant_gemm_argmax_slang, call_fused_quant_gemm_slang, call_gather_idx_slang,
    call_gemm_coopmat_f32_out, call_gemm_fp8_coopmat, call_gemm_quant_coopmat, call_gemm_slang,
    call_gemm_wg_coopmat, call_index_add_slang, call_kv_row_copy_slang, call_kv_rows_copy_slang,
    call_layer_norm_slang, call_pool2d_slang, call_post_rms_norm_add_slang,
    call_qk_norm_rope_kv_graph_slang, call_qk_norm_rope_kv_slang, call_quantize_lhs_i8,
    call_reduce_slang, call_rms_norm_slang, call_rope_slang, call_rotary_emb_int_slang,
    call_scatter_slang, call_sigmoid_slang, call_softmax_slang, call_test_printf,
    call_to_dtype_slang, call_unary_slang, call_upsample_slang, call_where_slang, call_zero_fill,
    DECODE_ATTENTION_CHUNK,
};
pub use push_constants::{
    AffineParams, AffineParamsF64, ArgmaxReduceParams, ArgsortParams, BinaryParams, CmpParams,
    ConstFillBytesParams, ConstSetF64Params, ConstSetI64Params, ConstSetParams, ConstSetU32Params,
    ConvParams, Copy2dParams, DecodeAttentionGraphParams, DecodeAttentionParams, DequantParams,
    Fp8GemmParams, FusedMoeGemmParams, FusedQuantGemmParams, GatherIdxParams, GemmParams,
    IndexAddParams, KvRowCopyParams, KvRowsCopyParams, NormParams, Pool2dParams,
    QkNormRopeKvParams, ReduceParams, RopeParams, RotaryEmbIntParams, ScatterParams, SigmoidParams,
    SoftmaxParams, ToDtypeParams, UnaryParams, UnaryParamsF64, UpsampleParams, WhereParams,
    ZeroFillParams,
};
pub use runtime::{
    buffer_usage, BufferView, CommandPoolRing, CommandRecorder, DescriptorBufferDevice,
    DescriptorBufferRing, DescriptorCacheStats, DescriptorPoolRing, DescriptorResources,
    DescriptorSetRef, FenceRing, GpuAllocator, GpuBuffer, Graph, GraphArena, GraphArenaLocation,
    GraphArenaRegion, GraphBuffer, GraphCaptureContext, GraphConfig, GraphDescriptorStats,
    GraphParams, GraphReplay, GraphSyncMode, RecordStats, VulkanContext, VulkanContextOptions,
    GRAPH_PARAM_BLOCK_BYTES,
};
pub use source::Source;
