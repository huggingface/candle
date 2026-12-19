// Fused Q4_0 decode GEMM: out[n] = lhs[k] @ dequant(W[n, k]).
//
// Single-row lhs (decode): each thread owns one output column and
// dequantizes its Q4_0 column in registers while accumulating the dot
// product, so no shared memory or barriers are needed and every thread
// does useful work. W holds raw Q4_0 blocks (32 elements per 18 bytes:
// 2-byte f16 scale, then 16 bytes holding 32 4-bit quants — byte j holds
// element j in its low nibble and element 16+j in its high nibble (the
// pre-2024 llama.cpp Q4_0 layout used by candle's BlockQ4_0) — stored
// (n, k)-contiguous. m must be 1 and k a multiple of 32; n need not be a
// multiple of 32 (out-of-range columns early-exit).
//
// Params: [0]=m (must be 1), [1]=n, [2]=k.
import dequant_helpers;
import common_fused_gemm;

StructuredBuffer<float> g_Lhs; // (k,) f32
RWStructuredBuffer<float> g_Out; // (n,) f32
StructuredBuffer<uint8_t> g_W; // raw Q4_0 bytes, (n, k)
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID)
{
    uint64_t n = g_Params.n;
    uint64_t k = g_Params.k;
    uint col = groupID.y * 32u + dispatchThreadID.x;
    if (col >= n)
    {
        return;
    }
    uint kblocks = k / 32u;
    // Two independent accumulators break the serial FMA chain (ILP).
    float a0 = 0.0f, a1 = 0.0f;
    for (uint bb = 0u; bb < kblocks; ++bb)
    {
        uint off = (col * kblocks + bb) * 18u;
        float d =
            f16_bits_to_f32(uint16_t(g_W[off]) | (uint16_t(g_W[off + 1u]) << 8u));
        uint k0 = bb * 32u;
        for (uint j = 0u; j < 16u; ++j)
        {
            uint q = g_W[off + 2u + j];
            float x0 = float(int(q & 0x0Fu)) - 8.0;
            float x1 = float(int((q >> 4u) & 0x0Fu)) - 8.0;
            a0 += g_Lhs[k0 + j] * (x0 * d);
            a1 += g_Lhs[k0 + 16u + j] * (x1 * d);
        }
    }
    g_Out[col] = a0 + a1;
}

static groupshared float gate_up_res[32];

// Fused gate/up Q4_0 decode GEMM with SiLU*mul epilogue:
// out[col] = silu(gate[col]) * up[col], where gate uses weight row col and
// up uses weight row col + n (n = gate/up output columns). The workgroup's
// two 16-lane halves compute the gate rows (lanes 0..15) and the up rows
// (lanes 16..31) for the same 16 output columns, so each half accesses
// consecutive weight rows; a groupshared barrier combines them.
[shader("compute")]
[numthreads(32, 1, 1)]
void main_gate_up(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint64_t n = g_Params.n;
    uint64_t k = g_Params.k;
    uint local = localID.x;
    uint is_up = (local >> 4u) & 1u;
    uint col = groupID.y * 16u + (local & 15u);
    bool in_range = col < n;
    uint kblocks = k / 32u;
    float a0 = 0.0f, a1 = 0.0f;
    if (in_range)
    {
        uint row = col + is_up * uint(n);
        uint row_base = row * kblocks * 18u;
        for (uint bb = 0u; bb < kblocks; ++bb)
        {
            uint off = row_base + bb * 18u;
            float d =
                f16_bits_to_f32(uint16_t(g_W[off]) | (uint16_t(g_W[off + 1u]) << 8u));
            uint k0 = bb * 32u;
            for (uint j = 0u; j < 16u; ++j)
            {
                uint q = g_W[off + 2u + j];
                float x0 = float(int(q & 0x0Fu)) - 8.0;
                float x1 = float(int((q >> 4u) & 0x0Fu)) - 8.0;
                a0 += g_Lhs[k0 + j] * (x0 * d);
                a1 += g_Lhs[k0 + 16u + j] * (x1 * d);
            }
        }
    }
    gate_up_res[local] = a0 + a1;
    GroupMemoryBarrierWithGroupSync();
    if ((is_up == 0u) && in_range)
    {
        g_Out[col] = silu(gate_up_res[local]) * gate_up_res[local + 16u];
    }
}
