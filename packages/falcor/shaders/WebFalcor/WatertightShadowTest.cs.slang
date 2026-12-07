import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;
#if defined(A366_RTXDI_ENDPOINT)
import Rendering.RTXDI.RTXDI;
import Rendering.RTXDI.PackedTypes;
#endif
#if defined(A209_FMA_WITNESS)
import Utils.Geometry.IntersectionHelpers;
#endif
#if !defined(A209_TEST_PARENT)
import WebFalcor.Scene.BoundedRayOrigin;
import WebFalcor.Scene.ShadowTerminator;
#endif

cbuffer CB
{
    uint gRayCount;
    uint gShadowSegments;
}

StructuredBuffer<float4> gRays; // origin + tMin, direction + tMax
RWStructuredBuffer<float4> gResults;

bool findTriangle(const Ray ray, out TriangleHit hit, out float distance)
{
    uint instance, primitive;
    float2 weights;
    const bool found = traverseBvh(ray, false, false, instance, primitive, weights, distance, defaultFrameMotionTime());
    hit.instanceID.index = instance;
    hit.primitiveIndex = primitive;
    hit.barycentrics = weights;
    return found;
}

float4 traceShadowSegment(const Ray probe, const float3 target, const bool surfaceTarget)
{
    TriangleHit receiver;
    float receiverDistance;
    if (!findTriangle(probe, receiver, receiverDistance)) return float4(-1.f);
    const VertexData vertex = gScene.getVertexData(receiver);
    const float3 toLight = target - vertex.posW;
    const float3 direction = normalize(toLight);
    const float3 normal = dot(vertex.faceNormalW, direction) >= 0.f ? vertex.faceNormalW : -vertex.faceNormalW;
    Ray shadow;
    float3 expectedEnd = target;
    if (surfaceTarget)
    {
        const Ray emitterProbe = Ray(target + float3(0.f, 0.f, 0.125f), float3(0.f, 0.f, -1.f), 0.f, 0.1875f);
        TriangleHit emitter;
        float emitterDistance;
        if (!findTriangle(emitterProbe, emitter, emitterDistance)) return float4(-2.f);

        const VertexData lightVertex = gScene.getVertexData(emitter);
#if defined(A209_TEST_PARENT)
        const float3 origin = computeRayOrigin(vertex.posW, normal);
        const float3 end = computeRayOrigin(lightVertex.posW, -lightVertex.faceNormalW);
#else
        const float3 origin = offsetBoundedRayOrigin(vertex.posW, normal, direction, trianglePositionError(HitInfo(receiver)));
        const float3 end = offsetBoundedRayOrigin(lightVertex.posW, lightVertex.faceNormalW, -direction, trianglePositionError(HitInfo(emitter)));
#endif
        const float3 delta = end - origin;
        shadow = Ray(origin, normalize(delta), 0.f, length(delta));
        expectedEnd = end;
    }
    else
    {
#if defined(A209_TEST_PARENT)
        shadow = Ray(computeRayOrigin(vertex.posW, normal), direction, 0.f, length(toLight));
#else
        shadow = boundedAnalyticShadowRay(vertex.posW, normal, direction, length(toLight), trianglePositionError(HitInfo(receiver)));
#endif
    }

    TriangleHit blocker;
    float distance;
    const bool blocked = findTriangle(shadow, blocker, distance);
    const float advance = dot(shadow.origin - vertex.posW, normal);
    const float endpointError = length(shadow.origin + shadow.tMax * shadow.dir - expectedEnd);
    return float4(blocked ? 1.f : 0.f, advance, endpointError, expectedEnd.z - target.z);
}

[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x >= gRayCount) return;
#if defined(A209_FMA_WITNESS)
    // The pair is loaded at runtime. Multiplying the rounded product by one
    // leaves it exact, so either order isolates a production DoP residual.
    const float2 pair = gRays[thread.x].xy;
    const float rounded = pair.x * pair.y;
    gResults[thread.x] = float4(rounded,
        webfalcorDiffOfProducts(pair.x, pair.y, rounded, 1.f),
        webfalcorDiffOfProducts(rounded, 1.f, pair.x, pair.y), 0.f);
#else
    const float4 origin = gRays[thread.x * 2u];
    const float4 direction = gRays[thread.x * 2u + 1u];
    const Ray ray = Ray(origin.xyz, direction.xyz, origin.w, direction.w);
#if !defined(A209_TEST_PARENT)
    if (gShadowSegments == 3u)
    {
        if (thread.x >= 4u)
        {
            gResults[thread.x] = float4(shadowTerminatorDiffuseWeight(origin.x, origin.y), 0.f, 0.f, 0.f);
            return;
        }
        StaticVertexData vertices[3];
        vertices[0].position = float3(0.f);
        vertices[1].position = float3(1.f, 0.f, 0.f);
        vertices[2].position = float3(0.f, 1.f, 0.f);
        vertices[0].normal = thread.x == 0u ? float3(0.f, 0.f, 1.f) : float3(-0.6f, 0.f, 0.8f);
        vertices[1].normal = thread.x == 0u ? float3(0.f, 0.f, 1.f) : float3(0.6f, 0.f, 0.8f);
        vertices[2].normal = float3(0.f, 0.f, 1.f);
        const float3 lift = shadowTerminatorLift(vertices, float3(0.5f, 0.25f, 0.25f), 1.f);
        gResults[thread.x] = float4(lift, shadowTerminatorGeometryWeight(origin.x, origin.y, origin.z));
        return;
    }
    if (gShadowSegments == 2u)
    {
        const float4 target = gRays[2u * gRayCount + thread.x];
        const uint lightTriangle = uint(target.x);
#if defined(A366_RTXDI_ENDPOINT)
        PackedPolymorphicLight packed = {};
        const PolymorphicLightType type = target.y == 1.f ? PolymorphicLightType::Analytic
            : (target.y == 2.f ? PolymorphicLightType::Env : PolymorphicLightType::Emissive);
        packed.setHeader(type, lightTriangle);
        RAB_LightSample sample = {};
        sample.emissiveTrianglePlusOne = RAB_GetEmissiveTrianglePlusOne(PolymorphicLight(packed));
        const uint2 endpoint = sample.getVisibilityEndpoint();
#else
        const MeshLightData mesh = gScene.lightCollection.getMeshData(lightTriangle);
        const uint2 endpoint = uint2(mesh.instanceID, lightTriangle - mesh.triangleOffset);
#endif
        SceneRayQuery<0> query;
        const bool normalVisible = query.traceVisibilityRay(ray);
        const bool terminalVisible = query.traceVisibilityRayTo(ray, endpoint);
        gResults[thread.x] = float4(float(normalVisible), float(terminalVisible), float(endpoint.x), float(endpoint.y));
        return;
    }
#endif
    if (gShadowSegments != 0u)
    {
        gResults[thread.x] = traceShadowSegment(ray, float3(8.f, origin.y, origin.z + 0.375f), thread.x == 3u);
        return;
    }
    uint instance, primitive;
    float2 weights;
    float t;
    const bool found = traverseBvh(ray, false, false, instance, primitive, weights, t, defaultFrameMotionTime());
    uint shadowInstance, shadowPrimitive;
    float2 shadowWeights;
    float shadowT;
    const bool blocked = traverseBvh(ray, true, false, shadowInstance, shadowPrimitive, shadowWeights, shadowT, defaultFrameMotionTime());
    gResults[thread.x] = float4(found ? t : -1.f, found ? float(primitive) : -1.f, blocked ? 1.f : 0.f, 0.f);
#endif
}
