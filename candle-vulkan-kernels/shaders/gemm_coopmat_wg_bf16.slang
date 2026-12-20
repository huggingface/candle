// Workgroup-scope bf16 GEMM: one 64-thread workgroup computes a 32x32
// output tile. The two wave32 subgroups share the A/B tiles through
// workgroup-scope cooperative matrices, reducing global loads compared
// with two independent 16x16 subgroup tiles.
//
// out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n]. The f32 accumulator is
// converted to bf16 in registers. m and n must be multiples of 32 and k
// a multiple of 16 (the caller gates dispatch).
import common_gemm;
typealias MatA_t =
    linalg.CoopMat<BFloat16, MemoryScope.Workgroup, 32, 16,
                   linalg.CoopMatMatrixUse.MatrixA>;
typealias MatB_t =
    linalg.CoopMat<BFloat16, MemoryScope.Workgroup, 16, 32,
                   linalg.CoopMatMatrixUse.MatrixB>;
typealias MatC_t =
    linalg.CoopMat<float, MemoryScope.Workgroup, 32, 32,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;
typealias MatOut_t =
    linalg.CoopMat<BFloat16, MemoryScope.Workgroup, 32, 32,
                   linalg.CoopMatMatrixUse.MatrixAccumulator>;

StructuredBuffer<BFloat16> g_Lhs;
StructuredBuffer<BFloat16> g_Rhs;
RWStructuredBuffer<BFloat16> g_Out;
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(64, 1, 1)]
void main_gemm(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint localId : SV_GroupThreadID)
{
    uint batch = groupID.z;
    uint m = (uint)g_Params.m;
    uint n = (uint)g_Params.n;
    uint k = (uint)g_Params.k;
    uint row = groupID.x * 32u;
    uint col = groupID.y * 32u;
    if (row >= m || col >= n)
    {
        return;
    }
    uint rt = (uint)g_Params.rhs_transposed;
    uint sk = (uint)g_Params.sk;
    uint sn = (uint)g_Params.sn;

    MatC_t matC;
    matC.fill(0.0f);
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
        matC = linalg.coopMatMulAdd<float, false>(matA, matB, matC);
    }
    MatOut_t matOut = MatOut_t(matC);
    matOut.Store<linalg.CoopMatMatrixLayout.RowMajor>(
        g_Out, batch * m * n + row * n + col, sn);
}