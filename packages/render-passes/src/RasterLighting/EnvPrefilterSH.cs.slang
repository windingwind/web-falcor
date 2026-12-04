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
// Projects the source cubemap onto L2 (9-coefficient) spherical harmonics using exact
// spherical cubemap texel solid angles (Filament libs/ibl/src/CubemapSH.cpp & Cubemap.cpp).
// See THIRD-PARTY-NOTICES.md and licenses/Filament-Apache-2.0.txt.
#include "Utils/Math/MathConstants.slangh"
#include "RenderPasses/RasterLighting/EnvPrefilter.slangh"

cbuffer CB
{
    uint gFaceSize;
    uint gZeroFill;
    uint2 _pad;
};

Texture2DArray<float4> gSrcCubeMip;
RWStructuredBuffer<float4> gSH; ///< 9 entries: rgb = L2 SH radiance coefficients L_lm.

static const uint kThreads = 64u;
groupshared float3 sAcc[kThreads * 9u];

void evalSHBasis(const float3 d, out float Y[9])
{
    Y[0] = 0.282095f;
    Y[1] = 0.488603f * d.y;
    Y[2] = 0.488603f * d.z;
    Y[3] = 0.488603f * d.x;
    Y[4] = 1.092548f * d.x * d.y;
    Y[5] = 1.092548f * d.y * d.z;
    Y[6] = 0.315392f * (3.f * d.z * d.z - 1.f);
    Y[7] = 1.092548f * d.x * d.z;
    Y[8] = 0.546274f * (d.x * d.x - d.y * d.y);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_GroupThreadID)
{
    float3 acc[9];
    [unroll]
    for (uint k = 0u; k < 9u; ++k) acc[k] = float3(0.f);

    if (gZeroFill == 0u)
    {
        const uint facePixels = gFaceSize * gFaceSize;
        const uint totalPixels = 6u * facePixels;
        const float invSize = 1.f / float(gFaceSize);

        for (uint idx = tid.x; idx < totalPixels; idx += kThreads)
        {
            const uint face = idx / facePixels;
            const uint rem = idx - face * facePixels;
            const uint y = rem / gFaceSize;
            const uint x = rem - y * gFaceSize;

            const float2 uv = 2.f * float2((float(x) + 0.5f) * invSize, (float(y) + 0.5f) * invSize) - 1.f;
            const float3 dir = envCubeFaceUvToDir(face, uv);
            const float dOmega = envCubeTexelSolidAngle(x, y, gFaceSize);
            const float3 L = max(gSrcCubeMip.Load(int4(int(x), int(y), int(face), 0)).rgb, float3(0.f));

            float Y[9];
            evalSHBasis(dir, Y);
            [unroll]
            for (uint k = 0u; k < 9u; ++k) acc[k] += L * (Y[k] * dOmega);
        }
    }

    [unroll]
    for (uint k = 0u; k < 9u; ++k) sAcc[tid.x * 9u + k] = acc[k];
    GroupMemoryBarrierWithGroupSync();

    if (tid.x < 9u)
    {
        float3 sum = float3(0.f);
        for (uint t = 0u; t < kThreads; ++t) sum += sAcc[t * 9u + tid.x];
        gSH[tid.x] = float4(sum, 0.f);
    }
}
