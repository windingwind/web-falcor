/**
 * WebFalcor override of Tests/Scene/Material/HairChiang16Tests.cs.slang.
 *
 * Diff vs upstream: the three 300,000-sample integration kernels
 * (testWhiteFurnaceUniform, testWhiteFurnaceImportanceSampling, and
 * testSamplingConsistency) accept chunkOffset/chunkCount in TestCB and persist
 * per-thread PRNG + accumulator state in gChunkState across sequential chunks.
 * Running 300,000 serial HairChiang16 BCSDF evaluations per thread on 25
 * threads in a single Vulkan compute submission takes ~4.8-5.4 s on RTX A6000,
 * exceeding the Linux NVIDIA ~4.5 s RmCtxSwTimeout (NVRM Xid 109) whenever a
 * concurrent GPU context switch arrives early in the dispatch. Chunking into
 * 10,000-sample submissions (~180 ms each) keeps every dispatch well below
 * RmCtxSwTimeout while preserving the exact PRNG stream, sample count, and
 * left-to-right float3 summation order (bit-identical result buffer).
 */
/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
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
#include "Utils/Math/MathConstants.slangh"
#include "Utils/Sampling/SampleGeneratorType.slangh"

import Utils.Math.MathHelpers;
import Utils.Color.ColorHelpers;
import Utils.Sampling.SampleGenerator;
import Rendering.Materials.HairChiang16;

StructuredBuffer<float> gBetaM;
StructuredBuffer<float> gBetaN;
StructuredBuffer<float> gAlpha;
StructuredBuffer<float> gIoR;
StructuredBuffer<float3> gSigmaA;
StructuredBuffer<float> gH;
StructuredBuffer<float3> gWi;
StructuredBuffer<float3> gWo;
RWStructuredBuffer<float3> gResultOurs;

StructuredBuffer<float2> roughness;
RWStructuredBuffer<float> result;

struct HairTestChunkState
{
    uint4 rngState;
    float3 wi;
    float alpha;
    float3 sigmaA;
    float pad0;
    float3 sumA;
    float pad1;
    float3 sumB;
    float pad2;
};

RWStructuredBuffer<HairTestChunkState> gChunkState;

cbuffer TestCB
{
    uint resultSize;
    uint sampleCount;
    uint chunkOffset;
    uint chunkCount;
};

uint resolveChunkCount()
{
    if (chunkOffset >= sampleCount)
        return 0;
    return min(chunkCount, sampleCount - chunkOffset);
}

uint4 packRngState(SampleGenerator sg)
{
#if SAMPLE_GENERATOR_TYPE == SAMPLE_GENERATOR_UNIFORM
    return uint4(sg.rng.state[0], sg.rng.state[1], sg.rng.state[2], sg.rng.state[3]);
#elif SAMPLE_GENERATOR_TYPE == SAMPLE_GENERATOR_TINY_UNIFORM
    return uint4(sg.rng.state, 0, 0, 0);
#else
#error "HairChiang16Tests.cs.slang: unsupported SAMPLE_GENERATOR_TYPE for chunk state persistence"
#endif
}

void restoreRngState(inout SampleGenerator sg, uint4 s)
{
#if SAMPLE_GENERATOR_TYPE == SAMPLE_GENERATOR_UNIFORM
    sg.rng.state[0] = s.x;
    sg.rng.state[1] = s.y;
    sg.rng.state[2] = s.z;
    sg.rng.state[3] = s.w;
#elif SAMPLE_GENERATOR_TYPE == SAMPLE_GENERATOR_TINY_UNIFORM
    sg.rng.state = s.x;
#else
#error "HairChiang16Tests.cs.slang: unsupported SAMPLE_GENERATOR_TYPE for chunk state persistence"
#endif
}

[numthreads(1024, 1, 1)]
void testPbrtReference(uint3 threadId: SV_DispatchThreadID)
{
    uint idx = threadId.x;
    if (idx >= resultSize)
        return;

    // Setup BCSDF.
    HairChiang16 bcsdf;
    bcsdf.betaM = gBetaM[idx];
    bcsdf.betaN = gBetaN[idx];
    bcsdf.alpha = gAlpha[idx];
    bcsdf.IoR = gIoR[idx];
    bcsdf.eta = 1.f / bcsdf.IoR;
    bcsdf.sigmaA = gSigmaA[idx];
    bcsdf.h = gH[idx];
    bcsdf.precompute();

    SampleGenerator sg = SampleGenerator(threadId.xy, 0);

    gResultOurs[idx] = bcsdf.eval(gWi[idx], gWo[idx], sg, BSDFContext());
}

[numthreads(16, 1, 1)]
void testWhiteFurnaceUniform(uint3 threadId: SV_DispatchThreadID)
{
    uint idx = threadId.x;
    if (idx >= resultSize)
        return;

    if (chunkCount == 0)
    {
        result[idx] = asfloat(0x7fc00000u ^ chunkCount);
        return;
    }
    uint count = resolveChunkCount();
    if (count == 0)
        return;

    // Setup BCSDF.
    float betaM = roughness[idx].x;
    float betaN = roughness[idx].y;

    HairChiang16 bcsdf;
    bcsdf.betaM = betaM;
    bcsdf.betaN = betaN;
    bcsdf.alpha = 0.f;
    bcsdf.IoR = 1.55f;
    bcsdf.eta = 1.f / bcsdf.IoR;
    bcsdf.sigmaA = float3(0.f);

    SampleGenerator sg = SampleGenerator(threadId.xy, threadId.z);
    float3 wi;
    float3 sum;
    if (chunkOffset == 0)
    {
        wi = sample_sphere(sampleNext2D(sg));
        sum = float3(0.f);
    }
    else
    {
        HairTestChunkState st = gChunkState[idx];
        restoreRngState(sg, st.rngState);
        wi = st.wi;
        sum = st.sumA;
    }

    for (uint i = 0; i < count; i++)
    {
        bcsdf.h = -1.f + 2.f * sampleNext1D(sg);
        bcsdf.precompute();

        float3 wo = sample_sphere(sampleNext2D(sg));
        sum += bcsdf.eval(wi, wo, sg, BSDFContext());
    }

    if (chunkOffset + count < sampleCount)
    {
        HairTestChunkState st;
        st.rngState = packRngState(sg);
        st.wi = wi;
        st.alpha = 0.f;
        st.sigmaA = float3(0.f);
        st.pad0 = 0.f;
        st.sumA = sum;
        st.pad1 = 0.f;
        st.sumB = float3(0.f);
        st.pad2 = 0.f;
        gChunkState[idx] = st;
    }
    else
    {
        result[idx] = luminance(sum) / sampleCount * M_4PI;
    }
}

[numthreads(16, 1, 1)]
void testWhiteFurnaceImportanceSampling(uint3 threadId: SV_DispatchThreadID)
{
    uint idx = threadId.x;
    if (idx >= resultSize)
        return;

    if (chunkCount == 0)
    {
        result[idx] = asfloat(0x7fc00000u ^ chunkCount);
        return;
    }
    uint count = resolveChunkCount();
    if (count == 0)
        return;

    // Setup BCSDF.
    float betaM = roughness[idx].x;
    float betaN = roughness[idx].y;

    HairChiang16 bcsdf;
    bcsdf.betaM = betaM;
    bcsdf.betaN = betaN;
    bcsdf.alpha = 0.f;
    bcsdf.IoR = 1.55f;
    bcsdf.eta = 1.f / bcsdf.IoR;
    bcsdf.sigmaA = float3(0.f);

    SampleGenerator sg = SampleGenerator(threadId.xy, threadId.z);
    float3 wi;
    float3 sum;
    if (chunkOffset == 0)
    {
        wi = sample_sphere(sampleNext2D(sg));
        sum = float3(0.f);
    }
    else
    {
        HairTestChunkState st = gChunkState[idx];
        restoreRngState(sg, st.rngState);
        wi = st.wi;
        sum = st.sumA;
    }

    for (uint i = 0; i < count; i++)
    {
        bcsdf.h = -1.f + 2.f * sampleNext1D(sg);
        bcsdf.precompute();

        float3 wo, weight;
        float pdf;
        uint lobeType;

        if (bcsdf.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext()))
        {
            sum += weight;
        }
    }

    if (chunkOffset + count < sampleCount)
    {
        HairTestChunkState st;
        st.rngState = packRngState(sg);
        st.wi = wi;
        st.alpha = 0.f;
        st.sigmaA = float3(0.f);
        st.pad0 = 0.f;
        st.sumA = sum;
        st.pad1 = 0.f;
        st.sumB = float3(0.f);
        st.pad2 = 0.f;
        gChunkState[idx] = st;
    }
    else
    {
        result[idx] = luminance(sum) / sampleCount;
    }
}

[numthreads(16, 16, 1)]
void testImportanceSamplingWeights(uint3 threadId: SV_DispatchThreadID)
{
    if (threadId.x >= resultSize || threadId.y >= sampleCount)
        return;

    // Setup BCSDF.
    float betaM = roughness[threadId.x].x;
    float betaN = roughness[threadId.x].y;

    HairChiang16 bcsdf;
    bcsdf.betaM = betaM;
    bcsdf.betaN = betaN;
    bcsdf.alpha = 0.f;
    bcsdf.IoR = 1.55f;
    bcsdf.eta = 1.f / bcsdf.IoR;
    bcsdf.sigmaA = float3(0.f);

    // Create sample generator.
    SampleGenerator sg = SampleGenerator(threadId.xy, threadId.z);

    bcsdf.h = -1.f + 2.f * sampleNext1D(sg);
    bcsdf.precompute();

    float3 wi = sample_sphere(sampleNext2D(sg));
    float3 wo, weight;
    float pdf;
    uint lobeType;
    if (bcsdf.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext()))
    {
        result[threadId.x * sampleCount + threadId.y] = luminance(weight);
    }
    else
    {
        result[threadId.x * sampleCount + threadId.y] = -1.f;
    }
}

[numthreads(16, 1, 1)]
void testSamplingConsistency(uint3 threadId: SV_DispatchThreadID)
{
    uint idx = threadId.x;
    if (idx >= resultSize)
        return;

    if (chunkCount == 0)
    {
        result[idx] = asfloat(0x7fc00000u ^ chunkCount);
        return;
    }
    uint count = resolveChunkCount();
    if (count == 0)
        return;

    // Setup BCSDF.
    float betaM = roughness[idx].x;
    float betaN = roughness[idx].y;

    HairChiang16 bcsdf;
    bcsdf.betaM = betaM;
    bcsdf.betaN = betaN;
    bcsdf.IoR = 1.55f;
    bcsdf.eta = 1.f / bcsdf.IoR;

    SampleGenerator sg = SampleGenerator(threadId.xy, threadId.z);
    float3 wi;
    float3 fIS;
    float3 fUniform;
    if (chunkOffset == 0)
    {
        float3 color = sampleNext3D(sg);
        bcsdf.sigmaA = sigmaAFromColor(color, betaN);
        bcsdf.alpha = 5.f * sampleNext1D(sg);
        wi = sample_sphere(sampleNext2D(sg));
        fIS = float3(0.f);
        fUniform = float3(0.f);
    }
    else
    {
        HairTestChunkState st = gChunkState[idx];
        restoreRngState(sg, st.rngState);
        bcsdf.sigmaA = st.sigmaA;
        bcsdf.alpha = st.alpha;
        wi = st.wi;
        fIS = st.sumA;
        fUniform = st.sumB;
    }

    for (uint i = 0; i < count; i++)
    {
        bcsdf.h = -1.f + 2.f * sampleNext1D(sg);
        bcsdf.precompute();

        float3 wo, weight;
        float pdf;
        uint lobeType;

        // Assume Li = wo.z * wo.z.

        // Importance sampling.
        if (bcsdf.sample(wi, wo, pdf, weight, lobeType, sg, BSDFContext()))
        {
            fIS += weight * (wo.z * wo.z) / sampleCount;
        }

        // Uniform sampling.
        wo = sample_sphere(sampleNext2D(sg));
        fUniform += bcsdf.eval(wi, wo, sg, BSDFContext()) * M_4PI * (wo.z * wo.z) / sampleCount;
    }

    if (chunkOffset + count < sampleCount)
    {
        HairTestChunkState st;
        st.rngState = packRngState(sg);
        st.wi = wi;
        st.alpha = bcsdf.alpha;
        st.sigmaA = bcsdf.sigmaA;
        st.pad0 = 0.f;
        st.sumA = fIS;
        st.pad1 = 0.f;
        st.sumB = fUniform;
        st.pad2 = 0.f;
        gChunkState[idx] = st;
    }
    else
    {
        result[idx] = abs(luminance(fIS) - luminance(fUniform)) / luminance(fUniform);
    }
}
