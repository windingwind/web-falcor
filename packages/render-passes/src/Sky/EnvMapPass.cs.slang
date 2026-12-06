/**
 * EnvMapPass kernel (A369 / A212): first-class HDRI / environment graph node.
 *
 * Samples an incoming lat-long Texture2D (`envIn`) or `Scene.envMap.texture`, applies graph-driven
 * rotation (XYZ Euler, matching EnvMap.setRotation), intensity, and tint (or `backgroundColor` fallback),
 * and writes:
 *   - gMode == 0: camera-view background `dst` (passing `color` through where `posW.w != 0`).
 *   - gMode == 1: equirectangular lat-long `env` (Falcor `latlong_map_to_world` / `world_to_latlong_map`),
 *                 ready for `EnvPrefilterPass.envMap`, `DeferredLighting.envMap`, or `ProceduralNightSky.envIn`.
 */

import Utils.Math.MathHelpers;

cbuffer CB
{
    uint2 gFrameDim;
    uint gHasColor;
    uint gHasPos;
    uint gHasEnv;       ///< 1 = sample gEnvTex, 0 = constant gBgColor
    uint gMode;         ///< 0 = camera background (dst), 1 = equirectangular lat-long (env)
    uint _pad0;
    uint _pad1;
    float4 gCamRight;   ///< xyz = right * tan(fovY/2) * aspect
    float4 gCamUp;      ///< xyz = up * tan(fovY/2)
    float4 gCamFwd;     ///< xyz = forward
    float4 gInvRow0;    ///< row 0 of world -> env-local 3x3 rotation matrix
    float4 gInvRow1;    ///< row 1 of world -> env-local 3x3 rotation matrix
    float4 gInvRow2;    ///< row 2 of world -> env-local 3x3 rotation matrix
    float4 gScaleTint;  ///< rgb = intensity * tint
    float4 gBgColor;    ///< rgb = fallback constant radiance when gHasEnv == 0
};

Texture2D<float4> gColor;
Texture2D<float4> gPosW;
Texture2D<float4> gEnvTex;
SamplerState gEnvSampler;
RWTexture2D<float4> gDst;

float3 evalEnvironment(const float3 dirW)
{
    if (gHasEnv == 0u) return max(gBgColor.rgb * gScaleTint.rgb, float3(0.f));
    const float3 dirL = normalize(float3(dot(gInvRow0.xyz, dirW), dot(gInvRow1.xyz, dirW), dot(gInvRow2.xyz, dirW)));
    const float2 uv = world_to_latlong_map(dirL);
    return max(gEnvTex.SampleLevel(gEnvSampler, uv, 0.f).rgb * gScaleTint.rgb, float3(0.f));
}

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (any(pix >= gFrameDim)) return;

    if (gMode != 0u)
    {
        const float2 uv = (float2(pix) + 0.5f) / float2(gFrameDim);
        const float3 dirW = latlong_map_to_world(uv);
        gDst[pix] = float4(evalEnvironment(dirW), 1.f);
        return;
    }

    if (gHasPos != 0u && gPosW[pix].w != 0.f)
    {
        gDst[pix] = gHasColor != 0u ? gColor[pix] : float4(0.f, 0.f, 0.f, 1.f);
        return;
    }

    const float2 ndc = (float2(pix) + 0.5f) / float2(gFrameDim) * 2.f - 1.f;
    const float3 dirW = normalize(gCamFwd.xyz + ndc.x * gCamRight.xyz - ndc.y * gCamUp.xyz);
    gDst[pix] = float4(evalEnvironment(dirW), 1.f);
}
