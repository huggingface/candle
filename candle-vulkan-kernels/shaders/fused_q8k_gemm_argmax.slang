// Standalone decode GEMM + greedy argmax partial kernel for fused_q8k_gemm.
// Kept in a separate SPIR-V module from fused_q8k_gemm.slang so adding the argmax
// entry point does not perturb the existing GEMM kernel's codegen/perf.
// Fused Q8_K decode GEMM: out[n] = lhs[k] @ dequant(W[n, k]).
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
            uint off = (col * kblocks + bb) * 292u;
            uint32_t dbits = uint32_t(g_W[off]) | (uint32_t(g_W[off + 1u]) << 8)
                | (uint32_t(g_W[off + 2u]) << 16) | (uint32_t(g_W[off + 3u]) << 24);
            float d = asfloat(dbits);
            for (uint j = 0u; j < 256u; ++j)
            {
                int q = sbyte(g_W[off + 4u + j]);
                float val = lhs_l2s[j] * (float(q) * d);
                uint r = j & 3u;
                if (r == 0u) { a0 += val; }
                else if (r == 1u) { a1 += val; }
                else if (r == 2u) { a2 += val; }
                else { a3 += val; }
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
