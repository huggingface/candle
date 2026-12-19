// Tiled f16 affine (matrix product + bias) via cooperative matrices:
// out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n] + bias[n].
//
// One 64-thread workgroup computes 16x16 output tiles: one tile on
// wave64 (AMD), two on wave32 (NVIDIA). Each subgroup handles a
// different column tile. The K dimension is reduced in 16-wide slabs.
//
// The COOPMAT_CONVERT variant accumulates in f32, adds the bias with a
// MapElement epilogue, and converts to f16 in registers. The fallback
// variant keeps the f16 accumulator and seeds it with a zero-row-stride
// bias load.
//
// The tile row strides (k for lhs, n for rhs/out) must satisfy the
// cooperative-matrix load/store alignment: a multiple of 8 elements
// (16 bytes) for f16. m, n and k must be multiples of 16 (the caller
// gates cooperative-matrix dispatch on it): the load/store has no
// bounds check. The bias access is in range because the bias has n
// elements and n is a multiple of 16.
//
// The rhs may be stored transposed as (b, n, k); params[4]
// (rhs_transposed, 0/1) selects the load layout.
//
// Params: [0]=batch, [1]=m, [2]=n, [3]=k, [4]=rhs_transposed (0/1)
import common_gemm;
typealias MatA_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias MatB_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixB>;
#ifdef COOPMAT_CONVERT
typealias MatC_t =
    linalg.CoopMat<float, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
typealias MatOut_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
#else
typealias MatC_t =
    linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
#endif

StructuredBuffer<half> g_Lhs;
StructuredBuffer<half> g_Rhs;
StructuredBuffer<half> g_Bias;
RWStructuredBuffer<half> g_Out;
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(64, 1, 1)]
void main_affine(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint localId : SV_GroupThreadID)
{
    uint lanes = WaveGetLaneCount();
    uint tiles_per_workgroup = 64u / lanes;
    uint subgroup = localId / lanes;
    uint m = (uint)g_Params.m;
    uint n = (uint)g_Params.n;
    uint k = (uint)g_Params.k;
    // With a single column tile, keep the second wave32 subgroup out of
    // the cooperative-matrix operations entirely; returning after the
    // tile-column computation is not equivalent on all drivers.
    if (n <= 16u)
    {
        if (localId >= lanes)
        {
            return;
        }
    }
    else if (subgroup >= tiles_per_workgroup)
    {
        return;
    }
    uint batch = groupID.z;
    uint row = groupID.x * 16u;
    uint col = (groupID.y * tiles_per_workgroup + subgroup) * 16u;
    uint rt = (uint)g_Params.rhs_transposed;
    uint sk = (uint)g_Params.sk;
    uint sn = (uint)g_Params.sn;

#ifdef COOPMAT_CONVERT
    MatC_t matC;
    matC.fill(0.0f);
#else
    // Zero row-stride load: bias[col..col+16] replicated across all
    // 16 rows of the tile.
    MatC_t matC = MatC_t.Load<linalg.CoopMatMatrixLayout.RowMajor>(
        g_Bias, col, 0);
#endif
    for (uint k0 = 0u; k0 < k; k0 += 16u)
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
#ifdef COOPMAT_CONVERT
        matC = linalg.coopMatMulAdd<float, false, half, half, float,
            MemoryScope.Subgroup, 16, 16, 16>(matA, matB, matC);
#else
        matC = linalg.coopMatMulAdd<half, false, half, half, half,
            MemoryScope.Subgroup, 16, 16, 16>(matA, matB, matC);
#endif
    }
#ifdef COOPMAT_CONVERT
    // MapElement epilogue: add the bias in f32, then convert to f16.
    matC = matC.MapElement((uint r, uint c, float e) => e + float(g_Bias[col + c]));
    MatOut_t matOut = MatOut_t(matC);
    matOut.Store<linalg.CoopMatMatrixLayout.RowMajor>(
        g_Out, batch * m * n + row * n + col, sn);
#else
    matC.Store<linalg.CoopMatMatrixLayout.RowMajor>(
        g_Out, batch * m * n + row * n + col, sn);
#endif
}
