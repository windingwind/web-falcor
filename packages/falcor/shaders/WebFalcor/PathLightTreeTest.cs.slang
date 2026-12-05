import WebFalcor.PathLightDistribution;

RWStructuredBuffer<float4> gResults;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint count = 4096;
    if (id.x >= count) return;
    const bool upper = id.y != 1;
    const bool lower = id.y != 0;
    const PathLightReceiver receiver = PathLightReceiver(
        float3(id.y == 0 ? 0.f : 14.f, 0.f, 0.f), float3(0.f, 1.f, 0.f), upper, lower);
    const float u = (float(id.x) + 0.5f) / float(count);
    uint index;
    float pmf;
    const float3 category = pathLightCategoryProbabilities();
    const bool valid = samplePathAnalyticLight(receiver, u, index, pmf) && category.z == 1.f;
    gResults[id.y * count + id.x] = float4(float(index), pmf, pathAnalyticLightPMF(receiver, index), float(valid));
}
