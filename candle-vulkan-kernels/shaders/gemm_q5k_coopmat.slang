//! Q5_K weight GEMM using VK_NV_cooperative_matrix2 block loads.
//!
//! `out[b, m, n] = lhs[b, m, k] @ dequant(W[n, k])`, where W is stored as
//! raw GGUF Q5_K blocks (176 bytes per 256 values: 2 f16 super scale/min,
//! 12 bytes of 6-bit scale/min pairs, 32 bytes of high bits, 128 bytes of
//! 4-bit quants). The decode function reconstructs the f16 values in
//! registers, so the weights are never materialized as f16/f32 in VRAM.
//! m need not be a multiple of 16: the A layout clamps rows past m (its tail
//! rows are discarded) while the output layout covers the padded row count
//! `m_pad = round_up_16(m)`. The output buffer must hold `m_pad * n` f16
//! elements.

import common_gemm;

typealias MatA_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias MatB_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
typealias MatC_t =
    linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
typealias MatOut_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;

StructuredBuffer<half> g_Lhs;
ByteAddressBuffer g_W;
RWStructuredBuffer<half> g_Out;
layout(push_constant) Params g_Params;

uint byteAt(uint16_t* encoded, uint idx)
{
    return (uint(encoded[idx >> 1u]) >> (8u * (idx & 1u))) & 0xffu;
}

half decodeQ5K(uint16_t* encoded, uint32_t blockCoord[2], uint32_t coordInBlock[2])
{
    uint e = coordInBlock[1];
    uint j = e >> 5u;
    uint i = e & 31u;
    float d = float(bit_cast<half>(encoded[0]));
    float mn = float(bit_cast<half>(encoded[1]));
    uint d6;
    uint m6;
    if (j < 4u)
    {
        d6 = byteAt(encoded, 4u + j) & 63u;
        m6 = byteAt(encoded, 8u + j) & 63u;
    }
    else
    {
        uint jj = j - 4u;
        d6 = (byteAt(encoded, 12u + jj) & 0xfu)
            | ((byteAt(encoded, 4u + jj) >> 6u) << 4u);
        m6 = (byteAt(encoded, 12u + jj) >> 4u)
            | ((byteAt(encoded, 8u + jj) >> 6u) << 4u);
    }
    uint qb = byteAt(encoded, 48u + 32u * (j >> 1u) + i);
    uint q = ((j & 1u) == 0u) ? (qb & 0xfu) : (qb >> 4u);
    uint high = (byteAt(encoded, 16u + i) >> j) & 1u;
    float d1 = d * float(d6);
    float m1 = mn * float(m6);
    return half(d1 * float(q | (high << 4u)) - m1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main_gemm(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint localId : SV_GroupThreadID)
{
    uint lanes = WaveGetLaneCount();
    uint tiles_per_workgroup = 64u / lanes;
    uint subgroup = localId / lanes;
    if (subgroup >= tiles_per_workgroup)
    {
        return;
    }
    uint batch = groupID.z;
    uint m = (uint)g_Params.m;
    uint n = (uint)g_Params.n;
    uint k = (uint)g_Params.k;
    uint row = groupID.x * 16u;
    uint col = (groupID.y * tiles_per_workgroup + subgroup) * 16u;
    if (row >= m || col >= n)
    {
        return;
    }

    linalg.TensorLayout<2, linalg.CoopMatClampMode.ClampToEdge> tlAb;
    let tlA = tlAb.Dimension(m, k).Stride(k, 1);
    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined> tl;
    // Q5_K: 176 bytes (88 uint16) per 256 values.
    let tlW = tl.Dimension(n, k).Stride((k / 256u) * 88u, 88);
    uint m_pad = ((m + 15u) / 16u) * 16u;
    let tlC = tl.Dimension(m_pad, n).Stride(n, 1);
    linalg.TensorView<2, false, 1, 0> tvW;

    MatC_t matC;
    matC.fill(0.0f);
    for (uint k0 = 0u; k0 < k; k0 += 32u)
    {
        MatA_t matA0 = MatA_t.Load(g_Lhs, batch * m * k, tlA.Slice(row, 16, k0, 16));
        MatA_t matA1 = MatA_t.Load(g_Lhs, batch * m * k, tlA.Slice(row, 16, k0 + 16u, 16));
        MatB_t matB0 = MatB_t.Load<uint16_t>(
            g_W, 0, tlW.Slice(col, 16, k0, 16).BlockSize(1, 256), tvW, decodeQ5K);
        MatB_t matB1 = MatB_t.Load<uint16_t>(
            g_W, 0, tlW.Slice(col, 16, k0 + 16u, 16).BlockSize(1, 256), tvW, decodeQ5K);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA0, matB0, matC);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA1, matB1, matC);
    }
    MatOut_t matOut = MatOut_t(matC);
    matOut.Store(g_Out, batch * m_pad * n, tlC.Slice(row, 16, col, 16));
}
