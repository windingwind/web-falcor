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
// Captures the scene EnvMap (or an optional lat-long Texture2D input) into cubemap mip 0
// with solid-angle footprint LOD and 2x2 sub-texel averaging to preserve bright HDR features.
// Adapted from Google Filament libs/ibl/src/Cubemap.cpp & IBLPrefilterContext (Apache-2.0);
// see THIRD-PARTY-NOTICES.md and licenses/Filament-Apache-2.0.txt.
#include "Utils/Math/MathConstants.slangh"
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"

import Utils.Math.MathHelpers;
#if !USE_ENV_INPUT
import Scene.Shading;
#endif

cbuffer CB
{
    uint gFaceSize;
    uint gEnvWidth;
    uint gEnvHeight;
    float gEnvMaxLod;
};

#if USE_ENV_INPUT
Texture2D<float4> gEnvMapInput;
SamplerState gEnvSampler;
#endif

RWTexture2DArray<float4> gSrcCubeMip0;
RWTexture2DArray<float4> gPrefilteredMip0;

float3 sampleSourceEnv(const float3 dir, const float lod)
{
#if USE_ENV_INPUT
    const float2 uv = world_to_latlong_map(dir);
    return max(gEnvMapInput.SampleLevel(gEnvSampler, uv, lod).rgb, float3(0.f));
#else
    return max(gScene.envMap.eval(dir, lod), float3(0.f));
#endif
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint x = tid.x;
    const uint y = tid.y;
    const uint face = tid.z;
    if (x >= gFaceSize || y >= gFaceSize || face >= 6u) return;

    float3 radiance = float3(0.f);
    const float invSize = 1.f / float(gFaceSize);
    // 2x2 stratified sub-texel samples with exact solid-angle footprint LOD into the mipmapped lat-long source.
    const float envTexels = max(1.f, float(gEnvWidth) * float(gEnvHeight));
    const float cubeSubTexelOmega = envCubeTexelSolidAngle(x, y, gFaceSize) * 0.25f;
    [unroll]
    for (uint sy = 0u; sy < 2u; ++sy)
    {
        [unroll]
        for (uint sx = 0u; sx < 2u; ++sx)
        {
            const float2 uv = 2.f * float2((float(x) + 0.25f + 0.5f * float(sx)) * invSize,
                                           (float(y) + 0.25f + 0.5f * float(sy)) * invSize) - 1.f;
            const float3 dir = envCubeFaceUvToDir(face, uv);
            const float sinTheta = max(sqrt(max(0.f, 1.f - dir.y * dir.y)), 1e-4f);
            const float llTexelOmega = (2.f * M_PI * M_PI / envTexels) * sinTheta;
            const float lod = clamp(0.5f * log2(max(cubeSubTexelOmega / llTexelOmega, 1.f)), 0.f, gEnvMaxLod);
            radiance += sampleSourceEnv(dir, lod);
        }
    }
    radiance *= 0.25f;

    const float4 outVal = float4(radiance, 1.f);
    gSrcCubeMip0[uint3(x, y, face)] = outVal;
    gPrefilteredMip0[uint3(x, y, face)] = outVal;
}
