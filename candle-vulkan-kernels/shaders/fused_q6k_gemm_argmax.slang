// Standalone decode GEMM + greedy argmax partial kernel for fused_q6k_gemm.
// Kept in a separate SPIR-V module from fused_q6k_gemm.slang so adding the argmax
// entry point does not perturb the existing GEMM kernel's codegen/perf.
// Fused Q6_K decode GEMM: out[n] = lhs[k] @ dequant(W[n, k]).
import dequant_helpers;
import common_fused_gemm;

[[vk::binding(0)]] StructuredBuffer<float> g_Lhs; // (k,) f32
[[vk::binding(2)]] StructuredBuffer<uint8_t> g_W; // raw quantized bytes, (n, k)
[[vk::binding(3)]] RWStructuredBuffer<float> g_PartialVal; // (ceil(n/32),) argmax partial values
[[vk::binding(4)]] RWStructuredBuffer<uint> g_PartialIdx; // (ceil(n/32),) argmax partial indices
layout(push_constant) Params g_Params;
static groupshared float lhs_l2s[256];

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
    uint kblocks = k / 256u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint bb = 0u; bb < kblocks; ++bb)
    {
        uint lbase = bb * 256u;
        for (uint j = 0u; j < 8u; ++j)
        {
            uint gidx = lbase + local * 8u + j;
            lhs_l2s[local * 8u + j] = (gidx < k) ? g_Lhs[gidx] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        if (in_range)
        {
            uint off = (col * kblocks + bb) * 210u;
            float d =
                f16_bits_to_f32(uint16_t(g_W[off + 208u]) | (uint16_t(g_W[off + 209u]) << 8u));
            for (uint idx = 0u; idx < 2u; ++idx)
            {
                for (uint l = 0u; l < 32u; ++l)
                {
                    uint is = l / 16u;
                    uint ql1 = g_W[off + 64u * idx + l];
                    uint ql2 = g_W[off + 64u * idx + l + 32u];
                    uint qh = g_W[off + 128u + 32u * idx + l];
                    int q1 = int((ql1 & 0xFu) | ((qh & 3u) << 4)) - 32;
                    int q2 = int((ql2 & 0xFu) | (((qh >> 2u) & 3u) << 4)) - 32;
                    int q3 = int((ql1 >> 4u) | (((qh >> 4u) & 3u) << 4)) - 32;
                    int q4 = int((ql2 >> 4u) | (((qh >> 6u) & 3u) << 4)) - 32;
                    uint sc = off + 192u + 8u * idx + is;
                    float s1 = d * float(sbyte(g_W[sc]));
                    float s2 = d * float(sbyte(g_W[sc + 2u]));
                    float s3 = d * float(sbyte(g_W[sc + 4u]));
                    float s4 = d * float(sbyte(g_W[sc + 6u]));
                    uint k0 = 128u * idx + l;
                    a0 += lhs_l2s[k0] * (s1 * float(q1));
                    a1 += lhs_l2s[k0 + 32u] * (s2 * float(q2));
                    a2 += lhs_l2s[k0 + 64u] * (s3 * float(q3));
                    a3 += lhs_l2s[k0 + 96u] * (s4 * float(q4));
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float value = a0 + a1 + a2 + a3;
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
