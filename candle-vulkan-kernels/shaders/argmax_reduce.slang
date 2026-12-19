// argmax_reduce.slang
// Second stage of the fused quantized GEMM + greedy argmax path: reduces the
// per-workgroup (value, index) partials written by a `main_argmax` entry
// point into the winning vocabulary index.
//
// The tie key `(index % 256, index)` reproduces the Vulkan `reduce_ops.slang`
// argmax kernel's thread-strided selection (thread t owns columns t,
// t+256, ... and thread 0 combines in ascending thread order), and the
// -FLT_MAX sentinel / strict `>` comparison ignores NaN values and maps an
// all-NaN or all-sentinel row to index 0 exactly like that kernel.
struct Params
{
    uint64_t n;
};
layout(push_constant) Params g_Params;

[[vk::binding(0)]] StructuredBuffer<float> g_PartialVal;
[[vk::binding(1)]] StructuredBuffer<uint> g_PartialIdx;
[[vk::binding(2)]] RWStructuredBuffer<uint> g_OutIdx;

static groupshared float gRedV[256];
static groupshared uint gRedI[256];

bool better(float v, uint i, float bv, uint bi)
{
    if (v > bv)
    {
        return true;
    }
    if (v == bv && v > -3.402823466e+38f)
    {
        uint ki = i & 255u;
        uint kb = bi & 255u;
        if (ki < kb)
        {
            return true;
        }
        if (ki == kb && i < bi)
        {
            return true;
        }
    }
    return false;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;
    uint64_t n = g_Params.n;
    float bv = -3.402823466e+38f;
    uint bi = 0u;
    for (uint64_t c = tid; c < n; c += 256u)
    {
        float v = g_PartialVal[c];
        uint i = g_PartialIdx[c];
        if (better(v, i, bv, bi))
        {
            bv = v;
            bi = i;
        }
    }
    gRedV[tid] = bv;
    gRedI[tid] = bi;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        float fv = gRedV[0];
        uint fi = gRedI[0];
        for (uint t = 1u; t < 256u; ++t)
        {
            if (better(gRedV[t], gRedI[t], fv, fi))
            {
                fv = gRedV[t];
                fi = gRedI[t];
            }
        }
        g_OutIdx[0] = fi;
    }
}
