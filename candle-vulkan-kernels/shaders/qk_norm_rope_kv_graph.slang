// qk_norm_rope_kv_graph.slang
// Graph-parameter variant of qk_norm_rope_kv.slang: fused decode Q/K
// per-head RMSNorm + rotary embedding and F16 KV-cache row write where the
// cache row and the RoPE position come from the per-slot GraphParams control
// buffer instead of push constants / a host-selected cos/sin row.
//
// Q: [q_heads, d] f32, K/V: [kv_heads, d] f32 (decode rows, contiguous);
// q_alpha/k_alpha: [d] f32 RMSNorm weights; g_Cos/g_Sin are the full
// (max_pos, d/2) f32 tables at binding 11's GraphParams word index 5 selects
// the RoPE row, and word index 3 (kv_offset) selects the cache row written.
// q_out: [q_heads, d] f32, k_out: [kv_heads, d] f32, k_cache/v_cache:
// F16 [kv_heads, max_len, d] with contiguous rows and a uniform head stride
// (`cache_stride` elements, >= max_len * d).
//
// One 256-thread workgroup per row (dispatched along Y):
//   [0, q_heads)                     -> Q norm+rope to q_out
//   [q_heads, q_heads + kv_heads)    -> K norm+rope to k_out and k_cache[row]
//   [q_heads + kv_heads, +kv_heads)  -> V copy to v_cache[row] as f16
// Each branch is uniform across its workgroup, so the reduction barriers are
// uniform control flow. This shader is compiled with `-fp-mode precise` (see
// PRECISE_FP_SHADERS in build.rs) and mirrors rms_norm.slang + rope.slang.
struct Params
{
    uint64_t head_dim;
    uint64_t q_heads;
    uint64_t kv_heads;
    uint64_t cache_stride;
    uint64_t cache_row;
    float eps;
};
layout(push_constant) Params g_Params;

[[vk::binding(0)]] StructuredBuffer<float> g_Q;
[[vk::binding(1)]] StructuredBuffer<float> g_K;
[[vk::binding(2)]] StructuredBuffer<float> g_V;
[[vk::binding(3)]] StructuredBuffer<float> g_QAlpha;
[[vk::binding(4)]] StructuredBuffer<float> g_KAlpha;
[[vk::binding(5)]] StructuredBuffer<float> g_Cos;
[[vk::binding(6)]] StructuredBuffer<float> g_Sin;
[[vk::binding(7)]] RWStructuredBuffer<float> g_QOut;
[[vk::binding(8)]] RWStructuredBuffer<float> g_KOut;
[[vk::binding(9)]] RWStructuredBuffer<half> g_KC;
[[vk::binding(10)]] RWStructuredBuffer<half> g_VC;
[[vk::binding(11)]] StructuredBuffer<uint> g_Ctrl;

static groupshared float gRed[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 groupThreadID : SV_GroupThreadID, uint3 groupID : SV_GroupID)
{
    uint64_t i = uint64_t(groupID.y);
    uint tid = groupThreadID.x;
    uint64_t d = g_Params.head_dim;
    uint64_t q_heads = g_Params.q_heads;
    uint64_t kv_heads = g_Params.kv_heads;
    uint64_t half_d = d / 2u;
    uint64_t cache_row = uint64_t(g_Ctrl[3]);
    uint64_t rope_base = uint64_t(g_Ctrl[5]) * half_d;
    if (i < q_heads)
    {
        uint64_t base = i * d;
        float ps = 0.0f;
        for (uint64_t j = tid; j < d; j += 256u)
        {
            float v = g_Q[base + j];
            float sq = v * v;
            ps += sq;
        }
        gRed[tid] = ps;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            for (uint t = 1u; t < 256u; ++t)
            {
                gRed[0] = gRed[0] + gRed[t];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        float m = sqrt(gRed[0] / float(d) + g_Params.eps);
        for (uint64_t j = tid; j < half_d; j += 256u)
        {
            float x1 = (g_Q[base + j] / m) * g_QAlpha[j];
            float x2 = (g_Q[base + j + half_d] / m) * g_QAlpha[j + half_d];
            float c = g_Cos[rope_base + j];
            float s = g_Sin[rope_base + j];
            g_QOut[base + j] = x1 * c - x2 * s;
            g_QOut[base + j + half_d] = x1 * s + x2 * c;
        }
    }
    else if (i < q_heads + kv_heads)
    {
        uint64_t head = i - q_heads;
        uint64_t base = head * d;
        float ps = 0.0f;
        for (uint64_t j = tid; j < d; j += 256u)
        {
            float v = g_K[base + j];
            float sq = v * v;
            ps += sq;
        }
        gRed[tid] = ps;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            for (uint t = 1u; t < 256u; ++t)
            {
                gRed[0] = gRed[0] + gRed[t];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        float m = sqrt(gRed[0] / float(d) + g_Params.eps);
        uint64_t cache_base =
            head * g_Params.cache_stride + cache_row * d;
        for (uint64_t j = tid; j < half_d; j += 256u)
        {
            float x1 = (g_K[base + j] / m) * g_KAlpha[j];
            float x2 = (g_K[base + j + half_d] / m) * g_KAlpha[j + half_d];
            float c = g_Cos[rope_base + j];
            float s = g_Sin[rope_base + j];
            float y1 = x1 * c - x2 * s;
            float y2 = x1 * s + x2 * c;
            g_KOut[base + j] = y1;
            g_KOut[base + j + half_d] = y2;
            g_KC[cache_base + j] = (half)y1;
            g_KC[cache_base + j + half_d] = (half)y2;
        }
    }
    else if (i < q_heads + 2u * kv_heads)
    {
        uint64_t head = i - q_heads - kv_heads;
        uint64_t base = head * d;
        uint64_t cache_base =
            head * g_Params.cache_stride + cache_row * d;
        for (uint64_t j = tid; j < d; j += 256u)
        {
            g_VC[cache_base + j] = (half)g_V[base + j];
        }
    }
}
