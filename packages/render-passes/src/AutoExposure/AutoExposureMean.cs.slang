/**
 * AutoExposureMeanPass resolve (AutoExposureMeanPass.ts): Falcor's ToneMapper auto exposure, out of the display shader.
 * Upstream ToneMapping.ps.slang samples the log2-luminance mip chain at LOD 16 (its 1x1 top level) and scales the colour
 * by kExposureKey / exp2(mean); this writes that scale once into the 1x1 'exposure' output.
 */

static const float kExposureKey = 0.042;  // upstream ToneMapping.ps.slang
static const float kLuminanceLod = 16.0;  // upstream: "Lookup highest mip level to get average luminance"
static const float kLensAttenuation = 1.2;

Texture2D<float> gLuminanceTex;
SamplerState gLuminanceTexSampler;
RWTexture2D<float4> gExposure; ///< (exposure, equivalent EV100, mean luminance, 0)

[numthreads(1, 1, 1)]
void main()
{
    const float meanLuminance = exp2(gLuminanceTex.SampleLevel(gLuminanceTexSampler, float2(0.5f, 0.5f), kLuminanceLod));
    const float exposure = kExposureKey / meanLuminance;
    gExposure[uint2(0, 0)] = float4(exposure, log2(1.f / (kLensAttenuation * exposure)), meanLuminance, 0.f);
}
