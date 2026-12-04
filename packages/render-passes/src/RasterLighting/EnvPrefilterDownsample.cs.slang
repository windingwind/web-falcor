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
// Solid-angle-weighted 2x2 downsample of the internal source cubemap for Filament filtered
// importance sampling. Adapted from Google Filament libs/ibl/src/Cubemap.cpp (Apache-2.0);
// see THIRD-PARTY-NOTICES.md and licenses/Filament-Apache-2.0.txt.
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"

cbuffer CB
{
    uint gSrcSize;
    uint gDstSize;
    uint2 _pad;
};

Texture2DArray<float4> gSrcMip;
RWTexture2DArray<float4> gDstMip;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint x = tid.x;
    const uint y = tid.y;
    const uint face = tid.z;
    if (x >= gDstSize || y >= gDstSize || face >= 6u) return;

    const uint sx0 = min(x * 2u, gSrcSize - 1u);
    const uint sy0 = min(y * 2u, gSrcSize - 1u);
    const uint sx1 = min(sx0 + 1u, gSrcSize - 1u);
    const uint sy1 = min(sy0 + 1u, gSrcSize - 1u);

    const float w00 = envCubeTexelSolidAngle(sx0, sy0, gSrcSize);
    const float w10 = envCubeTexelSolidAngle(sx1, sy0, gSrcSize);
    const float w01 = envCubeTexelSolidAngle(sx0, sy1, gSrcSize);
    const float w11 = envCubeTexelSolidAngle(sx1, sy1, gSrcSize);
    const float wSum = w00 + w10 + w01 + w11;

    const float3 c00 = gSrcMip.Load(int4(int(sx0), int(sy0), int(face), 0)).rgb;
    const float3 c10 = gSrcMip.Load(int4(int(sx1), int(sy0), int(face), 0)).rgb;
    const float3 c01 = gSrcMip.Load(int4(int(sx0), int(sy1), int(face), 0)).rgb;
    const float3 c11 = gSrcMip.Load(int4(int(sx1), int(sy1), int(face), 0)).rgb;

    const float3 avg = (c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / max(wSum, 1e-12f);
    gDstMip[uint3(x, y, face)] = float4(avg, 1.f);
}
