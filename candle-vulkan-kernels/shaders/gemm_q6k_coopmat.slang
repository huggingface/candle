//! Q6_K weight GEMM using VK_NV_cooperative_matrix2 block loads.
//!
//! `out[b, m, n] = lhs[b, m, k] @ dequant(W[n, k])`, where W is stored as
//! raw GGUF Q6_K blocks (210 bytes per 256 values: 128 bytes of 4-bit low
//! quants, 64 bytes of 2-bit high quants, 16 i8 scales, and an f16
//! super-scale). The decode function reconstructs the f16 values in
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

half decodeQ6K(uint16_t* encoded, uint32_t blockCoord[2], uint32_t coordInBlock[2])
{
    uint e = coordInBlock[1];
    uint idx = e / 128u;
    uint l = e % 32u;
    uint group = (e % 128u) / 32u;
    uint is = l / 16u;
    uint sc_idx = 8u * idx + is + 2u * group;
    uint ql_byte = 64u * idx + l + 32u * (group % 2u);
    uint qh_byte = 128u + 32u * idx + l;
    uint qlv = byteAt(encoded, ql_byte);
    uint qhv = byteAt(encoded, qh_byte);
    uint low4 = (group < 2u) ? (qlv & 0xfu) : (qlv >> 4u);
    uint high2 = (qhv >> (2u * group)) & 3u;
    int q6 = int(low4 | (high2 << 4u)) - 32;
    int scv = int(byteAt(encoded, 192u + sc_idx));
    if (scv >= 128)
    {
        scv -= 256;
    }
    float d = float(bit_cast<half>(encoded[104u]));
    return half(d * float(scv) * float(q6));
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
    // Q6_K: 210 bytes (105 uint16) per 256 values.
    let tlW = tl.Dimension(n, k).Stride((k / 256u) * 105u, 105);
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
            g_W, 0, tlW.Slice(col, 16, k0, 16).BlockSize(1, 256), tvW, decodeQ6K);
        MatB_t matB1 = MatB_t.Load<uint16_t>(
            g_W, 0, tlW.Slice(col, 16, k0 + 16u, 16).BlockSize(1, 256), tvW, decodeQ6K);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA0, matB0, matC);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA1, matB1, matC);
    }
    MatOut_t matOut = MatOut_t(matC);
    matOut.Store(g_Out, batch * m_pad * n, tlC.Slice(row, 16, col, 16));
}
