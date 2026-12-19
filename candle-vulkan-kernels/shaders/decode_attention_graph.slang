// decode_attention_graph.slang
// Graph-parameter variant of decode_attention.slang. The KV length is read
// from the per-slot GraphParams control buffer (word 4 = kv_seqlen) instead
// of a baked push constant, and the scratch layout uses the fixed maximum
// number of chunks (`g_Params.max_chunks`) so a captured command buffer can
// dispatch a constant number of chunks while the active length grows by one
// each replay. Workgroups for chunks at or beyond the active `kv_len` return
// immediately; the combine pass only walks the active chunks.
//
// Q: [num_heads, head_dim] f32, K/V: [num_kv_heads, max_len, head_dim] f16
// with contiguous rows and uniform head stride `kv_stride` (>= max_len *
// head_dim). Scratch: [num_heads][max_chunks][2 + head_dim] f32. Out:
// [num_heads, head_dim] f32. head_dim <= MAX_D (512).
//
// NOTE: heads are assigned from groupID.y (dispatch [1, num_heads,
// max_chunks]) because RADV miscompiles multi-workgroup X-axis dispatches.
// All strided loops are uniform in iteration count (guarded inside) because
// RADV miscompiles barriers reached from divergent control flow.
struct Params
{
    uint64_t num_heads;
    uint64_t num_kv_heads;
    uint64_t head_dim;
    uint64_t kv_len;
    uint64_t kv_stride;
    float scale;
    uint64_t max_chunks;
};
layout(push_constant) Params g_Params;

[[vk::binding(0)]] StructuredBuffer<float> g_Q;
[[vk::binding(1)]] StructuredBuffer<half> g_K;
[[vk::binding(2)]] StructuredBuffer<half> g_V;
[[vk::binding(3)]] RWStructuredBuffer<float> g_Scratch;
[[vk::binding(4)]] RWStructuredBuffer<float> g_Out;
[[vk::binding(5)]] StructuredBuffer<uint> g_Ctrl;

static const uint CHUNK = 128u;
static const uint MAX_D = 512u;

static groupshared float red[32];
static groupshared float g_s[128];

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID)
{
    uint h = groupID.y;
    uint c = groupID.z;
    uint D = uint(g_Params.head_dim);
    if (h >= uint(g_Params.num_heads))
    {
        return;
    }
    uint kv_len = g_Ctrl[4];
    uint max_chunks = uint(g_Params.max_chunks);
    uint kv_stride = uint(g_Params.kv_stride);
    uint num_chunks = (kv_len + CHUNK - 1u) / CHUNK;
    if (c >= num_chunks)
    {
        return;
    }
    uint g = h * uint(g_Params.num_kv_heads) / uint(g_Params.num_heads);
    float scale = g_Params.scale;
    uint tid = dispatchThreadID.x;
    uint chunk = (D + 31u) / 32u;
    uint d0 = tid * chunk;

    uint j0 = c * CHUNK;
    uint jend = min(kv_len, j0 + CHUNK);
    uint qbase = h * D;
    uint khead = g * kv_stride;

    for (uint slot = 0u; slot < 4u; ++slot)
    {
        uint j = j0 + tid + 32u * slot;
        float s = -3.402823466e+38f;
        if (j < jend)
        {
            uint base = khead + j * D;
            float dot = 0.0f;
            for (uint d = 0u; d < D; ++d)
            {
                dot += g_Q[qbase + d] * (float)g_K[base + d];
            }
            s = dot * scale;
        }
        g_s[tid * 4u + slot] = s;
    }
    GroupMemoryBarrierWithGroupSync();

    float lm = -3.402823466e+38f;
    for (uint slot = 0u; slot < 4u; ++slot)
    {
        lm = max(lm, g_s[tid * 4u + slot]);
    }
    red[tid] = lm;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        for (uint i = 1u; i < 32u; ++i)
        {
            red[0] = max(red[0], red[i]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float m_c = red[0];

    float ls = 0.0f;
    for (uint slot = 0u; slot < 4u; ++slot)
    {
        float e = exp(g_s[tid * 4u + slot] - m_c);
        g_s[tid * 4u + slot] = e;
        ls += e;
    }
    red[tid] = ls;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        for (uint i = 1u; i < 32u; ++i)
        {
            red[0] += red[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float S_c = red[0];

    float acc[16];
    for (uint i = 0u; i < chunk; ++i)
    {
        acc[i] = 0.0f;
    }
    for (uint t = 0u; t < 32u; ++t)
    {
        for (uint slot = 0u; slot < 4u; ++slot)
        {
            uint j = j0 + t + 32u * slot;
            if (j < jend)
            {
                float w = g_s[t * 4u + slot];
                uint vbase = khead + j * D;
                for (uint i = 0u; i < chunk; ++i)
                {
                    if (d0 + i < D)
                    {
                        acc[i] += (float)g_V[vbase + d0 + i] * w;
                    }
                }
            }
        }
    }

    uint pbase = (h * max_chunks + c) * (2u + D);
    g_Scratch[pbase] = m_c;
    g_Scratch[pbase + 1u] = S_c;
    for (uint i = 0u; i < chunk; ++i)
    {
        if (d0 + i < D)
        {
            g_Scratch[pbase + 2u + d0 + i] = acc[i];
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void decode_attention_combine(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID)
{
    uint h = groupID.y;
    uint D = uint(g_Params.head_dim);
    if (h >= uint(g_Params.num_heads))
    {
        return;
    }
    uint kv_len = g_Ctrl[4];
    uint max_chunks = uint(g_Params.max_chunks);
    uint num_chunks = (kv_len + CHUNK - 1u) / CHUNK;
    uint tid = dispatchThreadID.x;
    uint chunk = (D + 31u) / 32u;
    uint d0 = tid * chunk;

    float m_g = -3.402823466e+38f;
    for (uint c = 0u; c < num_chunks; ++c)
    {
        m_g = max(m_g, g_Scratch[(h * max_chunks + c) * (2u + D)]);
    }
    float S_g = 0.0f;
    for (uint c = 0u; c < num_chunks; ++c)
    {
        uint pbase = (h * max_chunks + c) * (2u + D);
        S_g += g_Scratch[pbase + 1u] * exp(g_Scratch[pbase] - m_g);
    }
    float inv = (S_g > 0.0f) ? 1.0f / S_g : 0.0f;

    float acc[16];
    for (uint i = 0u; i < chunk; ++i)
    {
        acc[i] = 0.0f;
    }
    for (uint c = 0u; c < num_chunks; ++c)
    {
        uint pbase = (h * max_chunks + c) * (2u + D);
        float a = exp(g_Scratch[pbase] - m_g);
        uint off = d0;
        for (uint i = 0u; i < chunk; ++i)
        {
            if (off + i < D)
            {
                acc[i] += g_Scratch[pbase + 2u + off + i] * a;
            }
        }
    }

    uint off = d0;
    for (uint i = 0u; i < chunk; ++i)
    {
        if (off + i < D)
        {
            g_Out[h * D + off + i] = acc[i] * inv;
        }
    }
}
