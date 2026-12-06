import Scene.RaytracingInline;

RWStructuredBuffer<float4> gResults;

[numthreads(1, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    SceneRayQuery<1> query;
    const Ray shadow = Ray(float3(0.25f, 0.25f, 0.f), float3(0.f, 0.f, 1.f), 0.f, 2.f);
    const uint2 emitter = uint2(1u, 1u);
    gResults[0] = float4(
        query.traceAlphaTransmittance(shadow, 1u, kNoEmissiveVisibilityEndpoint),
        query.traceAlphaTransmittance(shadow, 1u, emitter),
        query.traceAlphaTransmittance(shadow, 1u, uint2(emitter.x, 0u)),
        query.traceAlphaTransmittance(shadow, 1u, uint2(0u, emitter.y)));

    // The test geometry gives exact, dyadic distances along +Z.
    Ray edge = Ray(float3(2.25f, 0.25f, 0.f), shadow.dir, 1.f, 2.f);
    float hitT;
    HitInfo atBoundary = query.traceRay(edge, hitT);
    const float atBoundaryT = atBoundary.isValid() ? hitT : -1.f;
    edge.tMin = afterAlphaBlendHit(1.f);
    HitInfo afterBoundary = query.traceRay(edge, hitT);
    const float afterBoundaryT = afterBoundary.isValid() ? hitT : -1.f;

    edge.origin.x = 4.25f;
    HitInfo afterSingleLayer = query.traceRay(edge, hitT);
    gResults[1] = float4(atBoundaryT, afterBoundaryT, afterSingleLayer.isValid() ? hitT : -1.f,
                         query.traceAlphaTransmittance(shadow, 0u, emitter));
}
