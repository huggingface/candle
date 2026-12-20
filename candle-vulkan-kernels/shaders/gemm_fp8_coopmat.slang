//! FP8 (E4M3) GEMM using 16x16x32 cooperative matrices with an f32
//! accumulator. A is row-major [m,k], B is row-major [n,k] (transposed
//! via a column-major load), C is row-major f32 [m,n]. The per-tensor
//! scales are applied to the f32 accumulator before the store.

struct PushConstants
{
    uint m;
    uint n;
    uint k;
    uint rhs_transposed;
    float scale_a;
    float scale_b;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> params;

[[vk::binding(0, 0)]]
ByteAddressBuffer g_A;
[[vk::binding(1, 0)]]
ByteAddressBuffer g_B;
[[vk::binding(2, 0)]]
RWByteAddressBuffer g_C;

using namespace linalg;

typealias FP8MatA = CoopMat<FloatE4M3, MemoryScope.Subgroup, 16, 32, CoopMatMatrixUse.MatrixA>;
typealias FP8MatB = CoopMat<FloatE4M3, MemoryScope.Subgroup, 32, 16, CoopMatMatrixUse.MatrixB>;
typealias F32MatC = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint lanes = WaveGetLaneCount();
    uint tiles_per_workgroup = 64u / lanes;
    uint subgroup = localID.x / lanes;
    uint row = groupID.x * 16u;
    uint col = (groupID.y * tiles_per_workgroup + subgroup) * 16u;
    if (row >= params.m || col >= params.n)
        return;

    F32MatC acc = F32MatC(0.0f);
    for (uint k0 = 0; k0 < params.k; k0 += 32u)
    {
        let a = FP8MatA.Load<CoopMatMatrixLayout::RowMajor>(
            g_A, row * params.k + k0, params.k);
        FP8MatB b;
        if (params.rhs_transposed != 0)
            b = FP8MatB.Load<CoopMatMatrixLayout::ColumnMajor>(
                g_B, col * params.k + k0, params.k);
        else
            b = FP8MatB.Load<CoopMatMatrixLayout::RowMajor>(
                g_B, k0 * params.n + col, params.n);
        acc = coopMatMulAdd<float, false>(a, b, acc);
    }
    float scale = params.scale_a * params.scale_b;
    acc = acc.MapElement((uint r, uint c, float e) => e * scale);
    acc.Store<CoopMatMatrixLayout::RowMajor>(g_C, row * params.n + col, params.n);
}
