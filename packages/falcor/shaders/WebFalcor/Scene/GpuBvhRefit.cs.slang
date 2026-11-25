/** Refit the packed software-ray-tracing tree in level order, with one lane per node. */
cbuffer CB
{
    uint gFirst;
    uint gCount;
    uint gTriangleOffset;
};
StructuredBuffer<uint> gLevelNodes;
StructuredBuffer<uint4> gTriangles; // vertex indices + mesh instance
StructuredBuffer<float4> gVertices;
StructuredBuffer<float4> gMatrices;
RWStructuredBuffer<uint4> gTree;

float3 positionW(uint vertex, uint instance)
{
    // Three float4s per packed static vertex; the first xyz contain the position.
    const float4 p = float4(gVertices[3u * vertex].xyz, 1.f);
    return float3(dot(gMatrices[4u * instance], p),
        dot(gMatrices[4u * instance + 1u], p), dot(gMatrices[4u * instance + 2u], p));
}

[numthreads(64, 1, 1)]
void refit(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x >= gCount) return;
    const uint node = gLevelNodes[gFirst + thread.x];
    const uint slot = 2u * node;
    const uint first = gTree[slot].w;
    const uint count = gTree[slot + 1u].w;
    float3 low, high;
    if (count == 0u)
    {
        const uint left = 2u * (node + 1u);
        const uint right = 2u * first;
        low = min(asfloat(gTree[left].xyz), asfloat(gTree[right].xyz));
        high = max(asfloat(gTree[left + 1u].xyz), asfloat(gTree[right + 1u].xyz));
    }
    else
    {
        low = 3.402823e38f;
        high = -3.402823e38f;
        for (uint i = first; i < first + count; ++i)
        {
            const uint4 triangle = gTriangles[i];
            const float3 a = positionW(triangle.x, triangle.w);
            const float3 b = positionW(triangle.y, triangle.w);
            const float3 c = positionW(triangle.z, triangle.w);
            const uint address = gTriangleOffset + i * 3u;
            gTree[address] = uint4(asuint(a), gTree[address].w);
            gTree[address + 1u] = uint4(asuint(b - a), gTree[address + 1u].w);
            gTree[address + 2u] = uint4(asuint(c - a), gTree[address + 2u].w);
            low = min(low, min(a, min(b, c)));
            high = max(high, max(a, max(b, c)));
        }
    }
    gTree[slot] = uint4(asuint(low), first);
    gTree[slot + 1u] = uint4(asuint(high), count);
}
