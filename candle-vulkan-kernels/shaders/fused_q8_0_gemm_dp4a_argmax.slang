// Standalone DP4A Q8_0 decode GEMM + greedy argmax partial kernel.
// Kept in a separate SPIR-V module from fused_q8_0_gemm_dp4a.slang so adding
// the argmax entry point does not perturb the existing GEMM kernel's codegen.
// Fused Q8_0 decode GEMM via DP4A (V_DOT4C_I32_I8):
import dequant_helpers;
import common_fused_gemm;

[[vk::binding(0)]] StructuredBuffer<uint8_t> g_LhsQ; // (k,) i8 activation
[[vk::binding(1)]] StructuredBuffer<uint8_t> g_W; // raw Q8_0 bytes, (n, k)
[[vk::binding(2)]] StructuredBuffer<float> g_Scale; // (1,) f32 dequant scale
[[vk::binding(4)]] RWStructuredBuffer<float> g_PartialVal; // (ceil(n/32),) argmax partial values
[[vk::binding(5)]] RWStructuredBuffer<uint> g_PartialIdx; // (ceil(n/32),) argmax partial indices
layout(push_constant) Params g_Params;

// Pack four signed i8 into a u32 (little-endian bytes) for `dot4add_i8packed`.
uint pack4i8(int v0, int v1, int v2, int v3)
{
    return (uint(v0) & 0xFFu)
        | ((uint(v1) & 0xFFu) << 8u)
        | ((uint(v2) & 0xFFu) << 16u)
        | ((uint(v3) & 0xFFu) << 24u);
}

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
    float facc = 0.0f;
    if (in_range)
    {
        uint kblocks = uint(k / 32u);
        float s = g_Scale[0];
        for (uint bb = 0u; bb < kblocks; ++bb)
        {
            uint off = (col * kblocks + bb) * 34u;
            float d =
                f16_bits_to_f32(uint16_t(g_W[off]) | (uint16_t(g_W[off + 1u]) << 8u));
            int bacc = 0;
            for (uint j = 0u; j < 32u; j += 4u)
            {
                uint qp = pack4i8(
                    sbyte(g_W[off + 2u + j]),
                    sbyte(g_W[off + 2u + j + 1u]),
                    sbyte(g_W[off + 2u + j + 2u]),
                    sbyte(g_W[off + 2u + j + 3u]));
                uint lp = pack4i8(
                    sbyte(g_LhsQ[bb * 32u + j]),
                    sbyte(g_LhsQ[bb * 32u + j + 1u]),
                    sbyte(g_LhsQ[bb * 32u + j + 2u]),
                    sbyte(g_LhsQ[bb * 32u + j + 3u]));
                bacc = dot4add_i8packed(lp, qp, bacc);
            }
            facc += d * float(bacc);
        }
        facc = s * facc;
    }
    float value = facc;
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
