/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/

/**
 * Web-Falcor ToneMapper display shader (ToneMapper.ts).
 *
 * Derived from Falcor's Source/RenderPasses/ToneMapper/ToneMapping.ps.slang (BSD-3-Clause, notice above). Changes:
 *  - The hidden log-luminance auto-exposure is gone: with _TONE_MAPPER_EXPOSURE_EDGE the linear exposure comes from
 *    the 1x1 'exposure' graph edge (AutoExposureHistogramPass or AutoExposureMeanPass, texel .r).
 *  - Operators 6..8: AgX and AgX Punchy as the AgX (Filament analytic approximation; not Blender-identical, Apache-2.0) and Khronos PBR Neutral (Apache-2.0); see the notices at
 *    the functions and THIRD-PARTY-NOTICES.md.
 * Operators 0..5 are byte-identical to upstream.
 */
import RenderPasses.ToneMapper.ToneMapperParams;

SamplerState gColorSampler;

Texture2D gColorTex;
#ifdef _TONE_MAPPER_EXPOSURE_EDGE
Texture2D<float4> gExposureTex; ///< 1x1, .r = linear exposure.
#endif

static const uint kOperator = _TONE_MAPPER_OPERATOR;

// Web-Falcor operators after upstream's ToneMapperOperator::Aces (ToneMapper.ts ToneMapOperator).
static const uint kOperatorAgX = 6;
static const uint kOperatorAgXPunchy = 7;
static const uint kOperatorPBRNeutral = 8;

cbuffer PerImageCB
{
    ToneMapperParams gParams;
};

float calcLuminance(float3 color)
{
    return dot(color, float3(0.299, 0.587, 0.114));
}

// Linear
float3 toneMapLinear(float3 color)
{
    return color;
}

// Reinhard
float3 toneMapReinhard(float3 color)
{
    float luminance = calcLuminance(color);
    float reinhard = luminance / (luminance + 1);
    return color * (reinhard / luminance);
}

// Reinhard with maximum luminance
float3 toneMapReinhardModified(float3 color)
{
    float luminance = calcLuminance(color);
    float reinhard = luminance * (1 + luminance / (gParams.whiteMaxLuminance * gParams.whiteMaxLuminance)) * (1 + luminance);
    return color * (reinhard / luminance);
}

// John Hable's ALU approximation of Jim Heji's operator
// http://filmicgames.com/archives/75
float3 toneMapHejiHableAlu(float3 color)
{
    color = max(float(0).rrr, color - 0.004);
    color = (color * (6.2 * color + 0.5)) / (color * (6.2 * color + 1.7) + 0.06);

    // Result includes sRGB conversion
    return pow(color, float3(2.2));
}

// John Hable's Uncharted 2 filmic tone map
// http://filmicgames.com/archives/75
float3 applyUc2Curve(float3 color)
{
    float A = 0.22; // Shoulder Strength
    float B = 0.3;  // Linear Strength
    float C = 0.1;  // Linear Angle
    float D = 0.2;  // Toe Strength
    float E = 0.01; // Toe Numerator
    float F = 0.3;  // Toe Denominator

    color = ((color * (A * color + C * B) + D * E) / (color * (A * color + B) + D * F)) - (E / F);
    return color;
}

float3 toneMapHableUc2(float3 color)
{
    float exposureBias = 2.0f;
    color = applyUc2Curve(exposureBias * color);
    float whiteScale = 1 / applyUc2Curve(float3(gParams.whiteScale)).x;
    color = color * whiteScale;

    return color;
}

float3 toneMapAces(float3 color)
{
    // Cancel out the pre-exposure mentioned in
    // https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
    color *= 0.6;

    float A = 2.51;
    float B = 0.03;
    float C = 2.43;
    float D = 0.59;
    float E = 0.14;

    color = saturate((color * (A * color + B)) / (color * (C * color + D) + E));
    return color;
}

// ---------------------------------------------------------------------------------------------------------------------
// AgX (Filament analytic approximation; not Blender-identical). Ported from Filament's filament/src/ToneMapper.cpp (AgxToneMapper) at google/filament@91f3ea0f.
// Copyright (C) 2021 The Android Open Source Project. Licensed under the Apache License, Version 2.0
// (licenses/Apache-2.0.txt). Filament takes the matrices from Blender's AgX (EaryChow/AgX_LUT_Gen, AgXBaseRec2020.py)
// and the sigmoid fit from https://iolite-engine.com/blog_posts/minimal_agx_implementation.
// Changes: Filament runs it on linear Rec.2020; this pass works in linear Rec.709, so the colour is converted to Rec.2020
// first and back afterwards (out-of-gamut results clip at the output). The sigmoid output is display-encoded; Filament
// linearises it with a 2.2 power, here it is 2.4 because Blender 4.4's "AgX Base sRGB" encodes with ExponentTransform 2.4
// before the sRGB display transform (measured against Blender: 33.4 dB vs 29.7 dB with 2.2).
// The matrices below are row-major (mul(M, v)); Filament lists the same matrices column by column.
// ---------------------------------------------------------------------------------------------------------------------

static const float3x3 kRec709ToRec2020 = float3x3(
    0.6274040, 0.3292820, 0.0433136,
    0.0690970, 0.9195400, 0.0113612,
    0.0163916, 0.0880132, 0.8955950);
static const float3x3 kRec2020ToRec709 = float3x3(
    1.660490295801, -0.587639105750, -0.072851598175,
    -0.124549970069, 1.132899922013, -0.008347964214,
    -0.018151118873, -0.100578723921, 1.118729878238);
static const float3x3 kAgXInset = float3x3(
    0.856627153315983, 0.0951212405381588, 0.0482516061458583,
    0.137318972929847, 0.761241990602591, 0.101439036467562,
    0.11189821299995, 0.0767994186031903, 0.811302368396859);
// inverse(AgXOutsetMatrixInv)
static const float3x3 kAgXOutset = float3x3(
    1.127100581814, -0.110606643097, -0.016493938718,
    -0.141329763498, 1.157823702216, -0.016493938718,
    -0.141329763498, -0.110606643097, 1.251936406595);
static const float kAgXMinEv = -12.47393; // log2(2^-10 * 0.18)
static const float kAgXMaxEv = 4.026069;  // log2(2^6.5 * 0.18)

float3 agxDefaultContrastApprox(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    float3 x6 = x4 * x2;
    return -17.86 * x6 * x + 78.01 * x6 - 126.7 * x4 * x + 92.06 * x4 - 28.72 * x2 * x + 4.361 * x2 - 0.1718 * x + 0.002857;
}

// Filament's agxLook PUNCHY (ASC CDL: slope 1, power 1.35, saturation 1.4).
float3 agxLookPunchy(float3 val)
{
    float luma = dot(val, float3(0.2126, 0.7152, 0.0722));
    val = pow(val, float3(1.35));
    return luma + 1.4 * (val - luma);
}

float3 toneMapAgX(float3 color, bool punchy)
{
    float3 v = mul(kRec709ToRec2020, color);
    v = max(float3(0.0), v);
    v = mul(kAgXInset, v);
    v = max(v, float3(1e-10));
    v = log2(v);
    v = (v - kAgXMinEv) / (kAgXMaxEv - kAgXMinEv);
    v = saturate(v);
    v = agxDefaultContrastApprox(v);
    if (punchy) v = agxLookPunchy(v);
    v = mul(kAgXOutset, v);
    v = pow(max(float3(0.0), v), float3(2.4));
    return mul(kRec2020ToRec709, v);
}

// ---------------------------------------------------------------------------------------------------------------------
// Khronos PBR Neutral. Ported from KhronosGroup/ToneMapping PBR_Neutral/pbrNeutral.glsl at
// KhronosGroup/ToneMapping@180b1a7b. Copyright The Khronos Group Inc. Licensed under the Apache License, Version 2.0
// (licenses/Apache-2.0.txt). Input and output are linear Rec.709; unchanged apart from GLSL -> Slang syntax.
// ---------------------------------------------------------------------------------------------------------------------

float3 toneMapPBRNeutral(float3 color)
{
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;

    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return color;

    const float d = 1. - startCompression;
    float newPeak = 1. - d * d / (peak + d - startCompression);
    color *= newPeak / peak;

    float g = 1. - 1. / (desaturation * (peak - newPeak) + 1.);
    return lerp(color, newPeak * float3(1, 1, 1), g);
}

float3 toneMap(float3 color)
{
    switch (kOperator)
    {
    case (uint)ToneMapperOperator::Linear:
        return toneMapLinear(color);
    case (uint)ToneMapperOperator::Reinhard:
        return toneMapReinhard(color);
    case (uint)ToneMapperOperator::ReinhardModified:
        return toneMapReinhardModified(color);
    case (uint)ToneMapperOperator::HejiHableAlu:
        return toneMapHejiHableAlu(color);
    case (uint)ToneMapperOperator::HableUc2:
        return toneMapHableUc2(color);
    case (uint)ToneMapperOperator::Aces:
        return toneMapAces(color);
    case kOperatorAgX:
        return toneMapAgX(color, false);
    case kOperatorAgXPunchy:
        return toneMapAgX(color, true);
    case kOperatorPBRNeutral:
        return toneMapPBRNeutral(color);
    default:
        return color;
    }
}

float4 main(float2 texC: TEXCOORD) : SV_TARGET0
{
    float4 color = gColorTex.Sample(gColorSampler, texC);
    float3 finalColor = color.rgb;

#ifdef _TONE_MAPPER_EXPOSURE_EDGE
    // Linear exposure metered by the auto-exposure node.
    finalColor *= gExposureTex.Load(int3(0, 0, 0)).r;
#endif

    // apply color grading
    finalColor = mul((float3x3)gParams.colorTransform, finalColor);

    // apply tone mapping
    finalColor = toneMap(finalColor);

#ifdef _TONE_MAPPER_CLAMP
    finalColor = saturate(finalColor);
#endif

    return float4(finalColor, color.a);
}
