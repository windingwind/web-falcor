/*
 * Copyright (C) 2015 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// SPDX-License-Identifier: Apache-2.0
// GGX PMREM specular cubemap prefilter using Filament's filtered importance sampling
// (K = 4, omegaP / omegaS mip selection after Krivanek & Colbert 2007).
// Adapted from Google Filament libs/ibl/src/CubemapIBL.cpp and libs/iblprefilter (Apache-2.0);
// see THIRD-PARTY-NOTICES.md and licenses/Filament-Apache-2.0.txt.
#include "Utils/Math/MathConstants.slangh"
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"

cbuffer CB
{
    uint gDstSize;
    uint gBaseSize;
    uint gSampleCount;
    float gLinearRoughness;
    float gSrcMaxLod;
    uint gZeroFill;
    uint2 _pad;
};

TextureCube<float4> gSrcCube;
SamplerState gLinearSampler;
RWTexture2DArray<float4> gDstMip;

float radicalInverseVdC(uint bits)
{
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f; // 2^-32
}

float2 hammersley(const uint i, const uint count)
{
    return float2((float(i) + 0.5f) / float(count), radicalInverseVdC(i));
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint x = tid.x;
    const uint y = tid.y;
    const uint face = tid.z;
    if (x >= gDstSize || y >= gDstSize || face >= 6u) return;

    if (gZeroFill != 0u)
    {
        gDstMip[uint3(x, y, face)] = float4(0.f, 0.f, 0.f, 1.f);
        return;
    }

    const float2 uv = 2.f * (float2(float(x) + 0.5f, float(y) + 0.5f) / float(gDstSize)) - 1.f;
    const float3 N = envCubeFaceUvToDir(face, uv);
    const float3 up = abs(N.y) < 0.999f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f);
    const float3 T = normalize(cross(up, N));
    const float3 B = cross(N, T);

    const float alpha = max(gLinearRoughness, 1e-4f);
    const float a2 = alpha * alpha;
    // Solid angle of a base-level cubemap texel (Filament CubemapIBL.cpp).
    const float omegaP = (4.f * M_PI) / (6.f * float(gBaseSize) * float(gBaseSize));
    const float invSampleCount = 1.f / float(gSampleCount);
    const float kFilterFactor = 4.f;

    float3 sumRadiance = float3(0.f);
    float sumWeight = 0.f;

    for (uint i = 0u; i < gSampleCount; ++i)
    {
        const float2 xi = hammersley(i, gSampleCount);
        const float phi = M_2PI * xi.x;
        const float cosTheta2 = (1.f - xi.y) / (1.f + (a2 - 1.f) * xi.y);
        const float cosTheta = sqrt(saturate(cosTheta2));
        const float sinTheta = sqrt(saturate(1.f - cosTheta2));

        const float3 H = T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + N * cosTheta;
        const float3 L = 2.f * dot(N, H) * H - N;
        const float NoL = dot(N, L);
        if (NoL <= 0.f) continue;

        // V == N => VoH == NoH == cosTheta, so pdf(L) = D(NoH) * NoH / (4 * VoH) = D(NoH) / 4.
        const float d = cosTheta2 * (a2 - 1.f) + 1.f;
        const float D = a2 / (M_PI * d * d);
        const float pdf = max(D * 0.25f, 1e-8f);

        // Filtered importance sampling mip level (Filament CubemapIBL.cpp / surface_light_indirect.fs),
        // bounded near NoL -> 0 so coarse source cubemap mips cannot bleed opposite-hemisphere texels across the horizon.
        const float omegaS = invSampleCount / pdf;
        const float fisLod = 0.5f * log2(kFilterFactor * omegaS / omegaP);
        const float horizonMaxLod = max(0.f, log2(max(float(gBaseSize) * NoL * 0.25f, 1.f)));
        const float srcLod = clamp(min(fisLod, horizonMaxLod), 0.f, gSrcMaxLod);

        const float3 radiance = max(gSrcCube.SampleLevel(gLinearSampler, L, srcLod).rgb, float3(0.f));
        sumRadiance += radiance * NoL;
        sumWeight += NoL;
    }

    const float3 outRgb = sumWeight > 0.f ? sumRadiance / sumWeight : float3(0.f);
    gDstMip[uint3(x, y, face)] = float4(outRgb, 1.f);
}
