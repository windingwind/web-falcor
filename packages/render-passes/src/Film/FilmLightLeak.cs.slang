/** Original film-edge illumination; no source coordinates are displaced. */
import WebFalcor.SeededNoise;
cbuffer CB
{
    uint2 gDimensions;
    float gIntensity;
    float gRadius;
    float gTime;
    uint gSeed;
    uint gEdge;
    float3 gColor;
};
Texture2D<float4> gSource;
RWTexture2D<float4> gDestination;
// Broad and narrow edge lobes are art controls, not calibrated film chemistry.
static const float kSecondaryFraction = 0.35f;
static const float kEdgeOffset = -0.08f;
static const float kAlongStretch = 2.2f;
static const float kDriftAmplitude = 0.2f;
// Keep seeded lobe centres away from the top and bottom corners.
static const float2 kAnchorRange = float2(0.15f, 0.85f);
static const uint kRight = 1;
static const uint kTop = 2;
static const uint kBottom = 3;

[numthreads(16, 16, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    const uint2 pixel = thread.xy;
    if (any(pixel >= gDimensions)) return;
    const float4 source = gSource[pixel];
    if (gIntensity == 0.f) { gDestination[pixel] = source; return; }
    const float2 uv = (float2(pixel) + 0.5f) / float2(gDimensions);
    float2 edgeCoordinates = uv;
    if (gEdge == kRight) edgeCoordinates.x = 1.f - uv.x;
    else if (gEdge == kTop) edgeCoordinates = uv.yx;
    else if (gEdge == kBottom) edgeCoordinates = float2(1.f - uv.y, uv.x);
    const float anchor = lerp(kAnchorRange.x, kAnchorRange.y, seededUniform(gSeed, 0, 0));
    const float drift = (seededValueNoise1D(gTime, gSeed, 1) - 0.5f) * kDriftAmplitude;
    const float2 delta = float2(edgeCoordinates.x - kEdgeOffset, (edgeCoordinates.y - anchor - drift) / kAlongStretch);
    const float distanceSquared = dot(delta, delta) / (gRadius * gRadius);
    const float broad = exp(-0.5f * distanceSquared);
    const float narrow = exp(-2.f * distanceSquared);
    const float light = lerp(broad, narrow, kSecondaryFraction);
    gDestination[pixel] = float4(source.rgb + gColor * (gIntensity * light), source.a);
}
