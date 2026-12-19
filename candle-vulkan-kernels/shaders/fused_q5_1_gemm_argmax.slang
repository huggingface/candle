// Standalone decode GEMM + greedy argmax partial kernel for fused_q5_1_gemm.
// Kept in a separate SPIR-V module from fused_q5_1_gemm.slang so adding the argmax
// entry point does not perturb the existing GEMM kernel's codegen/perf.
// Fused Q5_1 decode GEMM: out[n] = lhs[k] @ dequant(W[n, k]).
import dequant_helpers;
import common_fused_gemm;

[[vk::binding(0)]] StructuredBuffer<float> g_Lhs; // (k,) f32
[[vk::binding(2)]] StructuredBuffer<uint8_t> g_W; // raw quantized bytes, (n, k)
[[vk::binding(3)]] RWStructuredBuffer<float> g_PartialVal; // (ceil(n/32),) argmax partial values
[[vk::binding(4)]] RWStructuredBuffer<uint> g_PartialIdx; // (ceil(n/32),) argmax partial indices
layout(push_constant) Params g_Params;

static groupshared float argmax_v[32];
static groupshared uint argmax_i[32];

// Fused quantized lm_head GEMM + greedy argmax epilogue: computes the same
// per-column logit as `main` for the workgroup's 32 columns and reduces it to
// one (value, index) partial. The -FLT_MAX sentinel and strict NaN-ignoring
// comparison match reduce_ops.slang's argmax; argmax_reduce.slang performs
// the final reduction.
[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint64_t n = g_Params.n;
    uint64_t k = g_Params.k;
    uint local = localID.x;
    uint col = groupID.y * 32u + local;
    bool in_range = col < n;
    float a0 = 0.0f, a1 = 0.0f;
    if (in_range)
    {
        uint kblocks = k / 32u;
        for (uint bb = 0u; bb < kblocks; ++bb)
        {
            uint off = (col * kblocks + bb) * 24u;
            float d =
                f16_bits_to_f32(uint16_t(g_W[off]) | (uint16_t(g_W[off + 1u]) << 8u));
            float m =
                f16_bits_to_f32(uint16_t(g_W[off + 2u]) | (uint16_t(g_W[off + 3u]) << 8u));
            uint32_t qh = uint32_t(g_W[off + 4u]) | (uint32_t(g_W[off + 5u]) << 8)
                | (uint32_t(g_W[off + 6u]) << 16) | (uint32_t(g_W[off + 7u]) << 24);
            for (uint j = 0u; j < 16u; ++j)
            {
                uint q = g_W[off + 8u + j];
                uint xh0 = ((qh >> j) << 4u) & 0x10u;
                uint xh1 = (qh >> (j + 12u)) & 0x10u;
                float x0 = float(int((q & 0x0Fu) | xh0));
                float x1 = float(int(((q >> 4u) & 0x0Fu) | xh1));
                a0 += g_Lhs[bb * 32u + j] * (x0 * d + m);
                a1 += g_Lhs[bb * 32u + 16u + j] * (x1 * d + m);
            }
        }
    }
    float value = a0 + a1;
    float bestv = -3.402823466e+38f;
    uint besti = 0u;
    if (in_range && value > bestv)
    {
        bestv = value;
        besti = col;
    }
    argmax_v[local] = bestv;
    argmax_i[local] = besti;
    GroupMemoryBarrierWithGroupSync();
    if (local == 0u)
    {
        float bv = argmax_v[0];
        uint bi = argmax_i[0];
        for (uint t = 1u; t < 32u; ++t)
        {
            if (argmax_v[t] > bv)
            {
                bv = argmax_v[t];
                bi = argmax_i[t];
            }
        }
        g_PartialVal[groupID.y] = bv;
        g_PartialIdx[groupID.y] = bi;
    }
}
