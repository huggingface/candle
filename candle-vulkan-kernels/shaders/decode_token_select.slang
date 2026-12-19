// decode_token_select.slang
// Graph-decode token plumbing (one thread):
//   main:       g_Dst[0] = (g_Ctrl[6] & 1) ? g_Ctrl[2] : g_Src[0]
//   copy_token: g_Dst[0] = g_Src[0]
//
// g_Ctrl is the first 32 bytes of GraphParams viewed as uint32 words:
// [0]=scalar0, [1]=scalar1, [2]=token_id, [3]=kv_offset, [4]=kv_seqlen,
// [5]=rope_offset, [6]=flags, [7]=reserved. Bit 0 of flags selects the
// host-written token_id; otherwise the previous slot's sampled token (in
// g_Src) is used, so pipelined replay never needs a host round trip.
//
// The copy entry is a compute copy (not a transfer command) so the captured
// command buffer stays free of transfer commands, matching the RADV Q6_K
// command-buffer isolation workaround.
[[vk::binding(0)]] StructuredBuffer<uint> g_Ctrl;
[[vk::binding(1)]] StructuredBuffer<uint> g_Src;
[[vk::binding(2)]] RWStructuredBuffer<uint> g_Dst;

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    uint flags = g_Ctrl[6];
    uint token = ((flags & 1u) != 0u) ? g_Ctrl[2] : g_Src[0];
    g_Dst[0] = token;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void copy_token()
{
    g_Dst[0] = g_Src[0];
}
