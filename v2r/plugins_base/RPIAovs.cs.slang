/** RPIAovs: live versions of the RPI v1 AOVs (rpi/scripts/export_aovs.py definitions) from the scene, per frame,
 *  with progressive accumulation of the stochastic terms (sky AO and sky specular) over frames.
 *  shading = clip((E*cos*Vsun/pi + lum(sky)*AO) * shadingK)   (white-diffuse direct, sun + constant sky)
 *  ao      = (1/pi) * integral cos * V                         (sky-only white diffuse)
 *  shadow  = Vsun if n.l > 0.05 else 0;   depth = |p - cam| / far;   normal = camera-space shading normal
 *  diffuse = albedo * (E*cos*Vsun/pi + sky*AO) * exposureK;   specular = (E*f_s*cos*Vsun + sky * int f_s cos V) * exposureK
 *  non-hit pixels: shading/ao/shadow/depth = 1, normal/diffuse/specular = 0. */
#include "Utils/Math/MathConstants.slangh"
import Scene.RaytracingInline;
import Scene.Intersection;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Sampling.SampleGenerator;

cbuffer CB
{
    uint2 gFrameDim;
    uint gFrameCount;     // frames accumulated so far (0 = reset)
    uint gRays;           // sky rays per pixel per frame
    float3 gSunDir;       // direction light travels
    float gSunE;
    float3 gSky;
    float gFar;
    float3 gCamPos;
    float gShadingK;
    float3 gCamRight;
    float gExposureK;
    float3 gCamUp;
    float gSunScale;   // 1 = physical; ~3.9 reproduces RPI v1 (its direct-integrator AOVs over-weight the sun)
    float3 gCamFwd;
    float gSkyScale;   // 1 = physical; ~1.1 for RPI v1
}
Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gAlbedo;    // GBuffer diffuseOpacity
Texture2D<float4> gSpecRough; // GBuffer specRough (F0 rgb, linear roughness)
Texture2D<float4> gAccIn;     // running means: x = AO, y = sky-specular integral (grey F0 = 1), w = n
RWTexture2D<float4> gAccOut;
RWTexture2D<float4> gShading;
RWTexture2D<float4> gAo;
RWTexture2D<float4> gShadow;
RWTexture2D<float4> gDepth;
RWTexture2D<float4> gNormal;
RWTexture2D<float4> gDiffuse;
RWTexture2D<float4> gSpecular;

float lum(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

bool visible(float3 origin, float3 dir)
{
    SceneRayQuery<1> q;
    return q.traceVisibilityRay(Ray(origin, dir, 0.f, FLT_MAX), RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xff);
}

/** GGX specular BRDF value (without cos), Smith height-correlated G, Schlick F. alpha = roughness^2. */
float ggxSpec(float3 n, float3 v, float3 l, float alpha)
{
    float nl = dot(n, l), nv = dot(n, v);
    if (nl <= 0.f || nv <= 0.f) return 0.f;
    float3 h = normalize(v + l);
    float nh = saturate(dot(n, h));
    float a2 = max(alpha * alpha, 1e-6f);
    float d = nh * nh * (a2 - 1.f) + 1.f;
    float D = a2 / (M_PI * d * d);
    float gv = nl * sqrt(nv * nv * (1.f - a2) + a2), gl = nv * sqrt(nl * nl * (1.f - a2) + a2);
    float Vis = 0.5f / max(gv + gl, 1e-6f);
    return D * Vis; // F applied by caller (scalar F0 per channel)
}

[numthreads(16, 16, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    const uint2 p = tid.xy;
    if (any(p >= gFrameDim)) return;
    const HitInfo hit = HitInfo(gVBuffer[p]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle)
    {
        gShading[p] = float4(1.f); gAo[p] = float4(1.f); gShadow[p] = float4(1.f); gDepth[p] = float4(1.f);
        gNormal[p] = float4(0.f); gDiffuse[p] = float4(0.f); gSpecular[p] = float4(0.f); gAccOut[p] = float4(0.f);
        return;
    }
    const TriangleHit th = hit.getTriangleHit();
    VertexData vd = gScene.getVertexData(th);
    const float3 rayDir = normalize(vd.posW - gCamPos);
    ShadingData sd = gScene.materials.prepareShadingData(vd, gScene.getMaterialID(th.instanceID), -rayDir);
    float3 n = sd.frame.N;
    if (dot(n, sd.V) < 0.f) n = -n;
    const float3 org = sd.computeRayOrigin();
    const float3 fN = sd.getOrientedFaceNormal();

    // sun (delta light): hard visibility
    const float3 L = -gSunDir;
    const float ndl = max(0.f, dot(n, L));
    const float vsun = (ndl > 0.f && dot(fN, L) > 0.f && visible(org, L)) ? 1.f : 0.f;

    // sky: cosine-weighted visibility (AO) and the sky-specular integral, progressive mean over frames
    const float4 sr = gSpecRough[p];
    const float alpha = sr.w * sr.w;
    SampleGenerator sg = SampleGenerator(p, gFrameCount);
    float ao = 0.f, ss = 0.f;
    for (uint i = 0; i < gRays; i++)
    {
        float pdf;
        const float3 dl = sample_cosine_hemisphere_concentric(sampleNext2D(sg), pdf);
        const float3 d = sd.frame.fromLocal(dl) * (dot(sd.frame.N, n) < 0.f ? float3(-1.f, -1.f, -1.f) : float3(1.f));
        if (dot(fN, d) <= 0.f) continue;
        if (visible(org, d)) { ao += 1.f; ss += ggxSpec(n, sd.V, d, alpha) * M_PI; } // f*cos/pdf = f*pi
    }
    ao /= max(1u, gRays); ss /= max(1u, gRays);
    const float4 prev = gFrameCount == 0 ? float4(0.f) : gAccIn[p];
    const float k = prev.w;
    const float4 acc = float4((prev.x * k + ao) / (k + 1.f), (prev.y * k + ss) / (k + 1.f), 0.f, k + 1.f);
    gAccOut[p] = acc;

    const float sunTerm = gSunScale * gSunE * ndl * vsun / M_PI;
    gShading[p] = float4(float3(saturate((sunTerm + gSkyScale * lum(gSky) * acc.x) * gShadingK)), 1.f);
    gAo[p] = float4(float3(saturate(acc.x)), 1.f);
    gShadow[p] = float4(float3(ndl > 0.05f ? vsun : 0.f), 1.f);
    gDepth[p] = float4(float3(saturate(length(sd.posW - gCamPos) / gFar)), 1.f);
    gNormal[p] = float4(dot(n, gCamRight), dot(n, gCamUp), -dot(n, gCamFwd), 1.f);
    const float3 alb = gAlbedo[p].rgb;
    gDiffuse[p] = float4(alb * (sunTerm + gSkyScale * gSky * acc.x) * gExposureK, 1.f);
    const float3 F0 = sr.rgb;
    const float specSun = gSunScale * gSunE * ggxSpec(n, sd.V, L, alpha) * ndl * vsun;
    gSpecular[p] = float4(F0 * (specSun + gSkyScale * gSky * acc.y) * gExposureK, 1.f);
}
