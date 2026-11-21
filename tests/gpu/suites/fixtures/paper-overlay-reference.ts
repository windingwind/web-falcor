/**
 * FROZEN stack/3.1 reference of the PaperOverlay pass, kept only for the relief test (paper-overlay-relief.gpu.test.ts).
 * Do not edit: the kernel text is byte-identical to packages/render-passes/src/Stylize/PaperOverlay.cs.slang at
 * v2r-stack/3.1 commit 116c372b (git blob kept in kPaperOverlayReferenceBlob, which the test re-hashes), and
 * referenceConstants() repeats that commit's TypeScript clamping. With the default relief of 1 the pass must reproduce
 * both bit for bit, so items built on stack/3.1 replay unchanged.
 */

/** Git blob id of PaperOverlay.cs.slang at 116c372b (`git rev-parse 116c372b:<path>`). */
export const kPaperOverlayReferenceBlob = "cdb6ef9d9759dc4c5f69248361a145cba912a0ac";

/** The stack/3.1 kernel, verbatim. */
export const kPaperOverlayReferenceShader = String.raw`
/** Clean-room paper texture: correlated horizontal fibres and fine grain. */
cbuffer CB
{
    uint2 gFrameDim;
    float gStrength;
    float gScale;
    uint gSeed;
    float3 gTint;
};
Texture2D<float4> gSrc;
RWTexture2D<float4> gDst;

float hashPaper(uint2 pixel)
{
    uint value = pixel.x * 1973u + pixel.y * 9277u + gSeed * 26699u;
    value = (value ^ (value >> 16)) * 2246822519u;
    return float(value >> 8) * (1.f / 16777216.f);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= gFrameDim)) return;
    const float4 source = gSrc[pixel];
    const uint2 fine = uint2(floor(float2(pixel) / gScale));
    const uint2 fibres = uint2(floor(float2(pixel) / (float2(9.f, 1.8f) * gScale)));
    const float relief = 0.16f * (hashPaper(fine) - 0.5f) + 0.12f * (hashPaper(fibres) - 0.5f);
    const float3 paper = max(float3(0.f), gTint * (1.f + relief));
    gDst[pixel] = float4(lerp(source.rgb, source.rgb * paper, gStrength), source.a);
}
`.slice(1);

/** PaperOverlay properties as the stack/3.1 pass read them. */
export interface ReferencePaperOverlayProperties {
    strength: number;
    scale: number;
    seed: number;
    tint: [number, number, number];
}

/** The stack/3.1 pass's defaults. */
export const kReferenceDefaults: Readonly<ReferencePaperOverlayProperties> = Object.freeze<ReferencePaperOverlayProperties>({
    strength: 0.25,
    scale: 1,
    seed: 73,
    tint: [0.98, 0.95, 0.86],
});

/** Constant-buffer values of the stack/3.1 kernel, computed exactly as PaperOverlay.execute() did at 116c372b. */
export interface ReferenceConstants {
    gStrength: number;
    gScale: number;
    gSeed: number;
    gTint: [number, number, number];
}

/** The stack/3.1 PaperOverlay.execute() arithmetic, verbatim. */
export function referenceConstants(parameters: ReferencePaperOverlayProperties): ReferenceConstants {
    return {
        gStrength: Math.min(Math.max(parameters.strength, 0), 1),
        gScale: Math.max(parameters.scale, 0.1),
        gSeed: Math.max(0, Math.round(parameters.seed)),
        gTint: parameters.tint,
    };
}
