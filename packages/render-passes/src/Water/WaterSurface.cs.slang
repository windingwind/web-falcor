/**
 * WaterSurface kernel: a horizontal water plane shaded per pixel by intersecting the pixel's camera ray with the plane
 * (no geometry), depth-tested against the scene's posW. See WaterSurface.ts for the model; per water pixel:
 *  1. hit      : ray vs the plane at level + wave height (fixed-point refinement), inside the extent, in front of the
 *                scene point of the pixel;
 *  2. normal   : Gerstner wave normal (WaterWaves.slang), then the optional Ripples slopes (same formula as Ripples);
 *  3. reflect  : sky colour or the scene env map in the reflected direction, under the optional screen-space reflection;
 *  4. refract  : the scene colour of a pixel shifted by the normal's screen-space tilt, attenuated by Beer-Lambert over
 *                the water path below the surface, plus the deep colour scattered in;
 *  5. combine  : Schlick Fresnel between 3 and 4, foam near the shore, faded in with the vertical water depth, x opacity.
 * Pixels without water copy `color` bit for bit.
 *
 * Host defines:
 *  WATER_ENV_MAP  1 = reflections read the scene env map (gScene is bound); 0 = the constant sky colour.
 */
#if WATER_ENV_MAP
import Scene.Shading;
#endif
import RenderPasses.Water.WaterWaves;

// Fixed-point steps of the ray / displaced-surface intersection. Each step moves the hit to the plane at the wave
// height of the previous estimate; three steps converge where the wave slope x tan(view angle) is well below 1, and a
// fixed count keeps the result deterministic and the cost bounded.
static const uint kSurfaceRefinementSteps = 3;
// Distance and depth written where there is no scene geometry or no water: the r channel convention of
// DepthComposite (3.4e38, finite, so absorption x distance stays finite or +inf but never NaN).
static const float kNoDepth = 3.4e38f;

cbuffer CB
{
    uint2 gFrameDim;
    uint gHasCamera;               ///< 0 = no scene camera: every pixel copies `color`
    uint gHasRipples;
    float3 gCameraPosition;
    uint gHasReflection;
    float3 gCameraU;               ///< Falcor camera ray basis: pixel ray = ndc.x U + ndc.y V + W
    float gReflectanceAtNormal;    ///< Schlick F0 from the IOR
    float3 gCameraV;
    float gRefractionOffset;       ///< pixels per unit of normal tilt
    float3 gCameraW;
    float gRippleStrength;
    float3 gSkyColour;
    float gShoreFadeDepth;
    float3 gAbsorption;            ///< Beer-Lambert coefficients per world unit
    float gFoamDepth;
    float3 gShallowTint;
    float gFoamIntensity;
    float3 gDeepColour;
    float gOpacity;
    float3 gFoamColour;
    float2 gCenter;                ///< planar centre of the extent
    float2 gHalfExtent;
    WaterPlaneFrame gFrame;
    WaterWaveSet gWaves;
};

Texture2D<float4> gColor;          ///< scene colour (linear)
Texture2D<float4> gPosW;           ///< scene world position; w = 0 without geometry
Texture2D<float4> gRipples;        ///< Ripples.height: h, weight, dh/dt1, dh/dt2 (optional)
Texture2D<float4> gReflection;     ///< reflected radiance x confidence (rgb), confidence (a) (optional)

RWTexture2D<float4> gOutput;
// The scalar outputs are declared float4: Slang emits RWTexture2D<float> as a read_write r32float storage texture,
// which WebGPU cannot rebind to the r8unorm mask; a write-only float4 binding takes the bound texture's format.
RWTexture2D<float4> gMask;         ///< r8unorm: water coverage (shore fade), before opacity
RWTexture2D<float4> gViewDepth;    ///< r32float: view depth of the water surface
RWTexture2D<float4> gWaterNormal;  ///< normal (xyz), wave height (w)
RWTexture2D<float4> gWaterPosition; ///< hit position (xyz), 1 on water (w), GBuffer posW convention

/** World-space distance from the camera to the scene point of a pixel; kNoDepth without geometry. */
float sceneDistance(uint2 pixel)
{
    const float4 position = gPosW[pixel];
    return position.w == 0.f ? kNoDepth : length(position.xyz - gCameraPosition);
}

float2 planarCoordinates(float3 position)
{
    return float2(dot(position, gFrame.tangent), dot(position, gFrame.bitangent));
}

/**
 * Distance along the unit ray to the displaced surface, or a negative value when the ray does not reach the plane
 * from above. Starts on the mean plane, then moves to the plane at the wave height under the previous estimate.
 */
float intersectSurface(float3 direction)
{
    const float rise = dot(direction, gFrame.up);
    const float cameraHeight = dot(gCameraPosition, gFrame.up);
    // The camera must be above the mean level and the ray must point down: the pass draws the upper side only.
    if (rise >= 0.f || cameraHeight <= gFrame.level) return -1.f;
    float distance = (gFrame.level - cameraHeight) / rise;
    for (uint step = 0; step < kSurfaceRefinementSteps; step++)
    {
        const float waveHeight = waterWaveHeight(gWaves, planarCoordinates(gCameraPosition + distance * direction));
        distance = (gFrame.level + waveHeight - cameraHeight) / rise;
    }
    return distance;
}

/** Radiance arriving along a reflected direction: env map or sky colour, under the screen-space reflection. */
float3 reflectedRadiance(uint2 pixel, float3 reflected)
{
    float3 radiance = gSkyColour;
#if WATER_ENV_MAP
    // A wave normal can tilt the reflection below the horizon; mirror it back up instead of reading the lower
    // hemisphere of the sky, which the water itself would hide.
    const float below = min(dot(reflected, gFrame.up), 0.f);
    radiance = gScene.envMap.eval(reflected - 2.f * below * gFrame.up);
#endif
    if (gHasReflection != 0)
    {
        const float4 screenSpace = gReflection[pixel];
        radiance = screenSpace.rgb + (1.f - saturate(screenSpace.a)) * radiance;
    }
    return radiance;
}

/**
 * The pixel whose scene colour is seen through the surface: shifted by the normal's tilt projected onto the screen,
 * unless that pixel lies outside the frame or shows something above the water, which would leak into the refraction.
 */
uint2 refractedPixel(uint2 pixel, float3 normal)
{
    if (gRefractionOffset == 0.f) return pixel;
    const float3 tilt = normal - dot(normal, gFrame.up) * gFrame.up;
    // Screen x follows U; screen y runs down while V points up.
    const float2 shift = gRefractionOffset * float2(dot(tilt, normalize(gCameraU)), -dot(tilt, normalize(gCameraV)));
    const int2 shifted = int2(floor(float2(pixel) + 0.5f + shift));
    if (any(shifted < 0) || any(shifted >= int2(gFrameDim))) return pixel;
    const float4 position = gPosW[shifted];
    if (position.w != 0.f && dot(position.xyz, gFrame.up) > gFrame.level) return pixel;
    return uint2(shifted);
}

void writeNoWater(uint2 pixel)
{
    gOutput[pixel] = gColor[pixel];
    gMask[pixel] = float4(0.f);
    gViewDepth[pixel] = float4(kNoDepth, 0.f, 0.f, 0.f);
    gWaterNormal[pixel] = float4(0.f);
    gWaterPosition[pixel] = float4(0.f);
}

[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID)
{
    const uint2 pixel = threadId.xy;
    if (any(pixel >= gFrameDim)) return;
    if (gHasCamera == 0)
    {
        writeNoWater(pixel);
        return;
    }

    // 1. Hit: the pixel-centre ray, as GBufferRaster's centre sample pattern rasterises it.
    const float2 uv = (float2(pixel) + 0.5f) / float2(gFrameDim);
    const float2 ndc = float2(2.f * uv.x - 1.f, 1.f - 2.f * uv.y);
    const float3 direction = normalize(ndc.x * gCameraU + ndc.y * gCameraV + gCameraW);
    const float distance = intersectSurface(direction);
    const float sceneDepth = sceneDistance(pixel);
    if (!(distance > 0.f) || distance >= sceneDepth)
    {
        writeNoWater(pixel);
        return;
    }
    const float3 hit = gCameraPosition + distance * direction;
    const float2 planar = planarCoordinates(hit);
    if (any(abs(planar - gCenter) > gHalfExtent))
    {
        writeNoWater(pixel);
        return;
    }

    // 2. Normal: waves, then ripples.
    const WaterWaveSample surface = evaluateWaterWaves(gWaves, gFrame, planar);
    float3 normal = surface.normal;
    if (gHasRipples != 0)
    {
        const float4 ripple = gRipples[pixel];
        if (ripple.y > 0.f && (ripple.z != 0.f || ripple.w != 0.f))
            normal = normalize(normal - gRippleStrength * ripple.y * (ripple.z * gFrame.tangent + ripple.w * gFrame.bitangent));
    }

    // Vertical water depth over the scene point (shore fade, foam) and the water path along the ray (absorption).
    const float4 scenePosition = gPosW[pixel];
    const float surfaceLevel = gFrame.level + surface.height;
    const float verticalDepth = scenePosition.w == 0.f ? kNoDepth : surfaceLevel - dot(scenePosition.xyz, gFrame.up);
    const float pathLength = sceneDepth - distance;

    // 3 + 4. Reflection and refraction.
    const float3 toCamera = -direction;
    const float cosine = saturate(dot(normal, toCamera));
    const float fresnel = gReflectanceAtNormal + (1.f - gReflectanceAtNormal) * pow(1.f - cosine, 5.f);
    const float3 reflection = reflectedRadiance(pixel, reflect(direction, normal));
    const float3 transmittance = exp(-gAbsorption * pathLength);
    const float3 seenThrough = gColor[refractedPixel(pixel, normal)].rgb;
    const float3 refraction = gShallowTint * seenThrough * transmittance + gDeepColour * (1.f - transmittance);

    // 5. Combine, foam, shore fade.
    float3 water = fresnel * reflection + (1.f - fresnel) * refraction;
    const float foam = gFoamDepth > 0.f ? gFoamIntensity * (1.f - saturate(verticalDepth / gFoamDepth)) : 0.f;
    water = lerp(water, gFoamColour, foam);
    const float coverage = gShoreFadeDepth > 0.f ? saturate(verticalDepth / gShoreFadeDepth) : (verticalDepth > 0.f ? 1.f : 0.f);
    const float alpha = gOpacity * coverage;
    const float4 color = gColor[pixel];
    // alpha = 0 keeps the scene colour bit for bit (the blend below would only be equal up to rounding).
    gOutput[pixel] = alpha > 0.f ? float4(color.rgb * (1.f - alpha) + water * alpha, color.a) : color;
    gMask[pixel] = float4(coverage, 0.f, 0.f, 0.f);
    gViewDepth[pixel] = float4(dot(hit - gCameraPosition, normalize(gCameraW)), 0.f, 0.f, 0.f);
    gWaterNormal[pixel] = float4(normal, surface.height);
    gWaterPosition[pixel] = float4(hit, 1.f);
}
