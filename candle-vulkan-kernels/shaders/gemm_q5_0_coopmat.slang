//! Q5_0 weight GEMM using VK_NV_cooperative_matrix2 block loads.
//!
//! `out[b, m, n] = lhs[b, m, k] @ dequant(W[n, k])`, where W is stored as
//! raw GGUF Q4_0 blocks (22 bytes per 32 values: f16 scale + 4 high-bit bytes + 16 nibble bytes). The decode function reads one block per invocation group and
//! reconstructs the f16 values in registers, so the weights are never
//! materialized as f16/f32 in VRAM.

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

half decodeQ5_0(uint16_t* encoded, uint32_t blockCoord[2], uint32_t coordInBlock[2])
{
    uint e = coordInBlock[1];
    float d = float(bit_cast<half>(encoded[0]));
    uint qh = uint(encoded[1]) | (uint(encoded[2]) << 16);
    uint word = encoded[3u + (e & 15u) / 2u];
    uint byte = (word >> (8u * ((e & 15u) & 1u))) & 0xffu;
    uint nibble = (e < 16u) ? (byte & 0xfu) : (byte >> 4);
    uint q = nibble | (((qh >> e) & 1u) << 4);
    return half(d * (float(q) - 16.0));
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
    // Q5_0: 22 bytes (11 uint16) per 32 values.
    let tlW = tl.Dimension(n, k).Stride((k / 32u) * 11u, 11);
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
            g_W, 0, tlW.Slice(col, 16, k0, 16).BlockSize(1, 32), tvW, decodeQ5_0);
        MatB_t matB1 = MatB_t.Load<uint16_t>(
            g_W, 0, tlW.Slice(col, 16, k0 + 16u, 16).BlockSize(1, 32), tvW, decodeQ5_0);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA0, matB0, matC);
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA1, matB1, matC);
    }
    MatOut_t matOut = MatOut_t(matC);
    matOut.Store(g_Out, batch * m_pad * n, tlC.Slice(row, 16, col, 16));
}
