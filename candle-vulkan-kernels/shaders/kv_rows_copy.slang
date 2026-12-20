// kv_rows_copy.slang
// Fused multi-row KV cache append: copies `rows` new key rows and value rows
// from contiguous f32 `(heads, rows, head_dim)` activations into pre-allocated
// f16 `(heads, max_len, head_dim)` caches in a single dispatch, converting to
// f16 on store. Rows are written starting at `dst_row`; `dst_stride` is the
// element stride between consecutive heads (max_len * head_dim for a dense
// pre-allocated cache).
struct Params
{
    uint64_t heads;
    uint64_t rows;
    uint64_t head_dim;
    uint64_t dst_row;
    uint64_t dst_stride;
};
layout(push_constant) Params g_Params;

StructuredBuffer<float> g_SrcK;
StructuredBuffer<float> g_SrcV;
RWStructuredBuffer<half> g_DstK;
RWStructuredBuffer<half> g_DstV;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint64_t d = g_Params.head_dim;
    uint64_t rows = g_Params.rows;
    uint64_t per_cache = g_Params.heads * rows * d;
    uint64_t e = dispatchThreadID.x;
    if (e >= 2u * per_cache)
    {
        return;
    }
    bool is_v = e >= per_cache;
    uint64_t i = is_v ? e - per_cache : e;
    uint64_t row_stride = rows * d;
    uint64_t head = i / row_stride;
    uint64_t rem = i - head * row_stride;
    uint64_t r = rem / d;
    uint64_t col = rem - r * d;
    uint64_t dst = head * g_Params.dst_stride + (g_Params.dst_row + r) * d + col;
    if (is_v)
    {
        g_DstV[dst] = (half)g_SrcV[i];
    }
    else
    {
        g_DstK[dst] = (half)g_SrcK[i];
    }
}
