// Standalone decode GEMM + greedy argmax partial kernel for fused_q5k_gemm.
// Kept in a separate SPIR-V module from fused_q5k_gemm.slang so adding the argmax
// entry point does not perturb the existing GEMM kernel's codegen/perf.
// Fused Q5_K decode GEMM: out[n] = lhs[k] @ dequant(W[n, k]).
import dequant_helpers;
import common_fused_gemm;

[[vk::binding(0)]] StructuredBuffer<float> g_Lhs; // (k,) f32
[[vk::binding(2)]] StructuredBuffer<uint8_t> g_W; // raw quantized bytes, (n, k)
[[vk::binding(3)]] RWStructuredBuffer<float> g_PartialVal; // (ceil(n/32),) argmax partial values
[[vk::binding(4)]] RWStructuredBuffer<uint> g_PartialIdx; // (ceil(n/32),) argmax partial indices
layout(push_constant) Params g_Params;
static groupshared float lhs_l2s[256];

// Q4K/Q5K scale-min decoder (from candle quantized/utils.rs::get_scale_min_k4).
// `off` is the block base offset in g_W; `soff` is the scale-array offset.
uint2 get_scale_min_k4(uint j, uint off, uint soff)
{
    if (j < 4u)
    {
        uint d = g_W[off + soff + j] & 63u;
        uint m = g_W[off + soff + j + 4u] & 63u;
        return uint2(d, m);
    }
    else
    {
        uint d = (g_W[off + soff + j + 4u] & 0xFu) | ((g_W[off + soff + j - 4u] >> 6) << 4);
        uint m = (g_W[off + soff + j + 4u] >> 4) | ((g_W[off + soff + j] >> 6) << 4);
        return uint2(d, m);
    }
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
            uint off = (col * kblocks + bb) * 176u;
            float d =
                f16_bits_to_f32(uint16_t(g_W[off]) | (uint16_t(g_W[off + 1u]) << 8u));
            float mn =
                f16_bits_to_f32(uint16_t(g_W[off + 2u]) | (uint16_t(g_W[off + 3u]) << 8u));
            for (uint s = 0u; s < 8u; ++s)
            {
                uint2 sm = get_scale_min_k4(s, off, 4u);
                float d1 = d * float(sm.x);
                float m1 = mn * float(sm.y);
                uint ql0 = off + 48u + 32u * (s / 2u);
                uint k0 = s * 32u;
                uint bit = 1u << s;
                if ((s & 1u) == 0u)
                {
                    for (uint i = 0u; i < 32u; ++i)
                    {
                        uint qv = g_W[ql0 + i] & 0xFu;
                        uint to_add = (g_W[off + 16u + i] & bit) != 0u ? 16u : 0u;
                        float val = lhs_l2s[k0 + i] * (d1 * float(qv + to_add) - m1);
                        uint r = i & 3u;
                        if (r == 0u) { a0 += val; }
                        else if (r == 1u) { a1 += val; }
                        else if (r == 2u) { a2 += val; }
                        else { a3 += val; }
                    }
                }
                else
                {
                    for (uint i = 0u; i < 32u; ++i)
                    {
                        uint qv = (g_W[ql0 + i] >> 4u) & 0xFu;
                        uint to_add = (g_W[off + 16u + i] & bit) != 0u ? 16u : 0u;
                        float val = lhs_l2s[k0 + i] * (d1 * float(qv + to_add) - m1);
                        uint r = i & 3u;
                        if (r == 0u) { a0 += val; }
                        else if (r == 1u) { a1 += val; }
                        else if (r == 2u) { a2 += val; }
                        else { a3 += val; }
                    }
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
