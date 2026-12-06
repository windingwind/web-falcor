// Public furnace probes. The same renderer includes trace against the real scene BVH.
#include "Utils/Math/MathConstants.slangh"
import Scene.Shading;
import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Lights.LightHelpers;

cbuffer CB
{
    uint gSkySpecularSamples;
    uint gSkySpecularSeed;
    uint gSkyUnitVisibility;
    uint gBatchCount;
};
#include "RenderPasses/RasterLighting/SampledSkyGGX.slangh"

RWStructuredBuffer<float4> gMeasures;

[numthreads(32,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint i = id.x;
    const bool batch = gBatchCount > 0;
    if (i >= (batch ? gBatchCount : 512u)) return;
    const uint k = batch ? 0u : i % 32u;
    const float p = batch ? 0.3f : 0.3f + 0.1f * float((i / 32u) % 4u);
    const float theta = !batch && (i / 128u) % 2u != 0u ? M_PI * 0.25f : 0.f;
    const float turn = float(k) * M_2PI / 32.f;
    const bool coat = !batch && i >= 256u;
    const float3 N = coat ? normalize(float3(0.f, 1.f, 2.f)) : float3(0.f,0.f,1.f);
    const float3 T0 = float3(1.f,0.f,0.f), B0 = cross(N,T0);
    const float3 T = cos(turn)*T0 - sin(turn)*B0;
    const float3 V = cos(theta)*N + sin(theta)*B0;
    // The wall bisects this aligned anisotropic lobe as well. Rotating an
    // anisotropic NDF independently of the wall would change that reference.
    const float2 alpha = coat ? p*p*float2(2.f,0.5f) : float2(p*p);
    const float3 tangent = coat ? T0 : T;
    const float2 shift = skySampleShift(uint2(0), batch ? i : gSkySpecularSeed, coat ? 1u : 0u, 0u, 0u, 0u);
    const SkyIntegral result = sampledSkyGGX(float3(0.f),float3(0,0,1),N,tangent,cross(N,tangent),
                                              V,alpha,float3(.04f),1.f,gSkySpecularSamples,shift);
    gMeasures[2*i] = float4(result.visibility,result.clampEvents);
    gMeasures[2*i+1] = float4(result.numerator.g,result.denominator.g,result.zeroDenominators,result.nonfiniteValues);
}
