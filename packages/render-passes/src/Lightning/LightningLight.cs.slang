/** Direct lightning illumination; the shared flash signal carries event timing. */
#include "Scene/SceneDefines.slangh"
import Scene.Shading;
#include "RenderPasses/RasterLighting/Visibility.slangh"

cbuffer CB
{
    uint2 gFrameDim;
    float3 gLightPosition;
    float3 gLightColour;
    float gIntensity;
    float gRadius;
};
Texture2D<float4> gColor;
Texture2D<float4> gPosW;
Texture2D<float4> gNormW;
Texture2D<float4> gAlbedo;
Texture2D<float4> gFlash;
RWTexture2D<float4> gDst;
RWTexture2D<float4> gIllumination;

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 original = gColor[pixel];
    const float4 position = gPosW[pixel];
    const float flash = gFlash[pixel].x;
    float3 illumination = float3(0.f);
    if (position.w != 0.f && flash > 0.f && gIntensity > 0.f)
    {
        const float3 delta = gLightPosition - position.xyz;
        const float distance = max(length(delta), 0.001f);
        const float3 direction = delta / distance;
        const float3 normal = normalize(gNormW[pixel].xyz);
        const float cosine = saturate(dot(normal, direction));
        const float radius2 = max(gRadius * gRadius, 0.001f);
        const float attenuation = radius2 / (radius2 + distance * distance);
        const float visible = cosine > 0.f ? visibility(position.xyz, normal, direction, max(distance - 0.01f, 0.f)) : 0.f;
        illumination = max(gAlbedo[pixel].rgb, float3(0.f)) * gLightColour
            * (flash * gIntensity * attenuation * cosine * visible / 3.14159265f);
    }
    gDst[pixel] = float4(original.rgb + illumination, original.a);
    gIllumination[pixel] = float4(illumination, flash);
}
