// Tiled bf16 GEMM via cooperative matrices:
// out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n].
//
// One 64-thread workgroup (one subgroup) computes a 16x16 output tile;
// the K dimension is reduced in 16-wide slabs. The product is
// accumulated in the f16 accumulator matrix (the device reports f16
// output for the 16-bit input cooperative-matrix shapes); each output
// tile is converted to BFloat16 element by element on the way to the
// output buffer. The tile row strides (k for lhs, n for rhs/out) must
// satisfy the cooperative-matrix load/store alignment: a multiple of 8
// elements (16 bytes) for the 16-bit element types. m, n and k must be
// multiples of 16 (the caller gates cooperative-matrix dispatch on it):
// the load/store has no bounds check, so out-of-range elements are
// neither zero-filled nor dropped.
//
// The rhs may be stored transposed as (b, n, k); params[4]
// (rhs_transposed, 0/1) selects the load layout.
//
// The cooperative-matrix load base and stride are computed in 32-bit
// unsigned arithmetic: some drivers (RADV) miscompile the load when
// the base/stride are passed as 64-bit values.
//
// Params: [0]=batch, [1]=m, [2]=n, [3]=k, [4]=rhs_transposed (0/1),
// [5]=k (cooperative-matrix stride copy), [6]=n (cooperative-matrix
// stride copy).
//
// Some drivers (RADV) miscompile the cooperative-matrix load when the
// Stride operand is the same value as one feeding the k loop
// condition: the stride is read from dedicated params slots
// (params[5]=k, params[6]=n) so it is a distinct SSA value.
import common_gemm;
typealias MatA_t =
    linalg.CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixA>;
typealias MatB_t =
    linalg.CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixB>;
#ifdef COOPMAT_CONVERT
typealias MatC_t =
    linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
typealias MatOut_t =
    linalg.CoopMat<BFloat16, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
#else
typealias MatC_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
#endif

StructuredBuffer<BFloat16> g_Lhs;
StructuredBuffer<BFloat16> g_Rhs;
RWStructuredBuffer<BFloat16> g_Out;
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(64, 1, 1)]
void main_gemm(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID,
               uint3 localID : SV_GroupThreadID)
{
    // The 64-thread workgroup runs one subgroup per tile: one tile on
    // wave64 (AMD), two on wave32 (NVIDIA). Each subgroup computes a
    // different column tile, so no lane is idle and no tile is duplicated.
    uint lanes = WaveGetLaneCount();
    uint tiles_per_workgroup = 64u / lanes;
    uint subgroup = localID.x / lanes;
    if (subgroup >= tiles_per_workgroup)
    {
        return;
    }
    uint batch = groupID.z;
    uint m = (uint)g_Params.m;
    uint n = (uint)g_Params.n;
    uint row = groupID.x * 16u;
    uint col = (groupID.y * tiles_per_workgroup + subgroup) * 16u;
    if (row >= m || col >= n)
    {
        return;
    }
    uint k = (uint)g_Params.k;
    uint rt = (uint)g_Params.rhs_transposed;
    uint sk = (uint)g_Params.sk;
    uint sn = (uint)g_Params.sn;

#ifdef COOPMAT_CONVERT
    linalg.TensorLayout<2, linalg.CoopMatClampMode.Undefined> tl;
    let tlA = tl.Dimension(m, k).Stride(k, 1);
    let tlB = tl.Dimension(k, n).Stride(n, 1);
    let tlBt = tl.Dimension(n, k).Stride(k, 1);
    let tlC = tl.Dimension(m, n).Stride(n, 1);
    linalg.TensorView<2, false, 1, 0> tvBt;
#endif

    MatC_t matC;
#ifdef COOPMAT_CONVERT
    matC.fill(0.0f);
#else
    matC.fill(0.0h);
#endif
    for (uint k0 = 0u; k0 < k; k0 += 16u)
    {
#ifdef COOPMAT_CONVERT
        if (k >= 64u)
        {
            MatA_t matA = MatA_t.Load(g_Lhs, batch * m * k, tlA.Slice(row, 16, k0, 16));
            MatB_t matB;
            if (rt == 1u)
            {
                matB = MatB_t.Load(
                    g_Rhs, batch * n * k, tlBt.Slice(col, 16, k0, 16), tvBt);
            }
            else
            {
                matB = MatB_t.Load(g_Rhs, batch * k * n, tlB.Slice(k0, 16, col, 16));
            }
            matC = linalg.coopMatMulAdd<float, false, BFloat16, BFloat16, float,
                MemoryScope.Subgroup, 16, 16, 16>(matA, matB, matC);
        }
        else
        {
            MatA_t matA = MatA_t.Load<linalg.CoopMatMatrixLayout.RowMajor>(
                g_Lhs, batch * m * k + row * k + k0, sk);
            MatB_t matB;
            if (rt == 1u)
            {
                matB = MatB_t.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(
                    g_Rhs, batch * n * k + col * k + k0, sk);
            }
            else
            {
                matB = MatB_t.Load<linalg.CoopMatMatrixLayout.RowMajor>(
                    g_Rhs, batch * k * n + k0 * n + col, sn);
            }
            matC = linalg.coopMatMulAdd<float, false, BFloat16, BFloat16, float,
                MemoryScope.Subgroup, 16, 16, 16>(matA, matB, matC);
        }
#else
        MatA_t matA = MatA_t.Load<linalg.CoopMatMatrixLayout.RowMajor>(
            g_Lhs, batch * m * k + row * k + k0, sk);
        MatB_t matB;
        if (rt == 1u)
        {
            matB = MatB_t.Load<linalg.CoopMatMatrixLayout.ColumnMajor>(
                g_Rhs, batch * n * k + col * k + k0, sk);
        }
        else
        {
            matB = MatB_t.Load<linalg.CoopMatMatrixLayout.RowMajor>(
                g_Rhs, batch * k * n + k0 * n + col, sn);
        }
        matC = linalg.coopMatMulAdd<half, false, BFloat16, BFloat16, half,
            MemoryScope.Subgroup, 16, 16, 16>(matA, matB, matC);
#endif
    }
#ifdef COOPMAT_CONVERT
    // NVIDIA's BF16 cooperative-matrix shapes only support an f32
    // accumulator/result. Convert to bf16 in registers and store the tile.
    MatOut_t matOut = MatOut_t(matC);
    if (k >= 64u)
    {
        matOut.Store(g_Out, batch * m * n, tlC.Slice(row, 16, col, 16));
    }
    else
    {
        matOut.Store<linalg.CoopMatMatrixLayout.RowMajor>(
            g_Out, batch * m * n + row * n + col, sn);
    }
#else
    // Convert the f16 accumulator tile to BFloat16 and store it; the
    // accumulator's Store requires an f16 buffer, so the conversion
    // happens here instead.
    uint outBase = batch * m * n + row * n + col;
    for (uint i = localID.x; i < 256u; i += 64u)
    {
        uint r = i / 16u;
        uint c = i % 16u;
        if (row + r < m && col + c < n)
        {
            g_Out[outBase + r * n + c] = BFloat16(matC[i]);
        }
    }
#endif
}
