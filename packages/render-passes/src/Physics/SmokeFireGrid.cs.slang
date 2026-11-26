// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// 3D adaptation of NVIDIA Warp's Example Fluid (warp/examples/core/example_fluid.py).
// Face velocities make the discrete divergence and pressure gradient use the same stencil.
#include "RenderPasses/Physics/SmokeFireGrid.slangh"

cbuffer CB
{
    int3 gDims;
    float gStep;
    float3 gLow;
    float gCellSize;
    float3 gSource;
    float gRadius;
    float3 gSourceVelocity;
    uint gEnabled;
    float3 gWind;
    float gSmokeRate;
    float gHeatRate;
    float gFuelRate;
    float gBuoyancy;
    float gCooling;
    float gDissipation;
    float gIgnition;
    float gBurnRate;
    uint gPrescribedSource;
    float gSourceDensity;
    float3 gWindInletCenter;
    float3 gWindInletHalfSize;
};

StructuredBuffer<SmokeCell> gInCells;
RWStructuredBuffer<SmokeCell> gOutCells;
StructuredBuffer<float> gDivergence;
RWStructuredBuffer<float> gWriteDivergence;
StructuredBuffer<float> gInPressure;
RWStructuredBuffer<float> gOutPressure;

uint index(int3 p)
{
    return smokeIndex(p, gDims);
}

bool inside(int3 p)
{
    return all(p >= 0) && all(p < gDims);
}

int3 axisOffset(uint axis)
{
    return int3(axis == 0, axis == 1, axis == 2);
}

float sourceWeight(float3 p)
{
    if (gEnabled == 0) return 0.f;
    const float3 world = gLow + (p + 0.5f) * gCellSize;
    const float radiusFraction = length(world - gSource) / gRadius;
    return gPrescribedSource != 0 ? float(radiusFraction < 1.f) : 1.f - smoothstep(0.2f, 1.f, radiusFraction);
}

float4 updateMedium(float4 old, float source)
{
    float4 medium;
    const float decayedDensity = old.x * exp(-gDissipation * gStep);
    medium.x = gPrescribedSource != 0
        ? max(decayedDensity, source * gSourceDensity)
        : decayedDensity + source * gSmokeRate * gStep;
    medium.y = old.y * exp(-gCooling * gStep) + source * gHeatRate * gStep;
    medium.z = old.z + source * gFuelRate * gStep;
    // A one-step reaction model: finite fuel, a temperature threshold and
    // first-order consumption. Smoke and heat are products of the same burn.
    const float burned = medium.z * (1.f - exp(-gBurnRate * gStep))
        * smoothstep(gIgnition, gIgnition + 20.f, medium.y);
    medium.x += burned * 0.45f;
    medium.y += burned * 280.f;
    medium.z -= burned;
    medium.w = burned / gStep;
    return min(medium, float4(20.f, 2000.f, 20.f, 40.f));
}

[numthreads(4, 4, 4)]
void clearCells(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    SmokeCell cell;
    cell.velocity = 0.f;
    cell.medium = 0.f;
    gOutCells[index(p)] = cell;
}

[numthreads(4, 4, 4)]
void injectForces(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    SmokeCell cell = gInCells[index(p)];
    cell.medium = updateMedium(cell.medium, sourceWeight(float3(p)));
    const bool hasInlet = all(gWindInletHalfSize > 0.f);
    const bool blowing = hasInlet && any(gWind != 0.f);
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 next = p + axisOffset(axis);
        if (!inside(next))
        {
            cell.velocity[axis] = 0.f;
            continue;
        }
        const float3 face = (float3(p) + float3(next)) * 0.5f;
        const float source = sourceWeight(face);
        const float4 other = gInCells[index(next)].medium;
        const float temperature = 0.5f * (cell.medium.y + other.y);
        const float density = 0.5f * (cell.medium.x + other.x);
        const float acceleration = axis == 1 ? gBuoyancy * temperature : 0.f;
        const float windMix = saturate((temperature * 0.015f + density) * 2.f * gStep);
        float velocity = hasInlet ? cell.velocity[axis] : lerp(cell.velocity[axis], gWind[axis], windMix);
        const float sourceMix = gPrescribedSource != 0 ? source : saturate(8.f * source * gStep);
        velocity = lerp(velocity, gSourceVelocity[axis], sourceMix);
        const float3 world = gLow + (face + 0.5f) * gCellSize;
        if (blowing && all(abs(world - gWindInletCenter) < gWindInletHalfSize))
            velocity = gWind[axis];
        cell.velocity[axis] = clamp(velocity + acceleration * gStep, -8.f, 8.f);
    }
    gOutCells[index(p)] = cell;
}

[numthreads(4, 4, 4)]
void measureDivergence(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    const uint id = index(p);
    const float3 right = gInCells[id].velocity.xyz;
    float imbalance = right.x + right.y + right.z;
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 prev = p - axisOffset(axis);
        if (inside(prev)) imbalance -= gInCells[index(prev)].velocity[axis];
    }
    gWriteDivergence[id] = imbalance;
    gOutPressure[id] = 0.f;
}

[numthreads(4, 4, 4)]
void relaxPressure(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    const uint id = index(p);
    float sum = 0.f;
    uint neighbours = 0;
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 offset = axisOffset(axis);
        if (inside(p - offset))
        {
            sum += gInPressure[index(p - offset)];
            ++neighbours;
        }
        if (inside(p + offset))
        {
            sum += gInPressure[index(p + offset)];
            ++neighbours;
        }
    }
    // Damped Jacobi suppresses the even/odd oscillation of the closed box.
    const float update = (sum - gDivergence[id]) / float(neighbours);
    gOutPressure[id] = lerp(gInPressure[id], update, 2.f / 3.f);
}

[numthreads(4, 4, 4)]
void applyPressure(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    const uint id = index(p);
    SmokeCell cell = gInCells[id];
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 next = p + axisOffset(axis);
        if (inside(next)) cell.velocity[axis] -= gInPressure[index(next)] - gInPressure[id];
    }
    gOutCells[id] = cell;
}

float loadFace(int3 p, uint axis)
{
    if (p[axis] < 0 || p[axis] >= gDims[axis] - 1) return 0.f;
    return gInCells[index(clamp(p, int3(0), gDims - 1))].velocity[axis];
}

float sampleFace(float3 point, uint axis)
{
    // Face values on axis a live half a cell above scalar sample centres.
    const float3 facePoint = point - 0.5f * float3(axisOffset(axis));
    const int3 base = int3(floor(facePoint));
    const float3 blend = frac(facePoint);
    float result = 0.f;
    for (int z = 0; z <= 1; ++z)
        for (int y = 0; y <= 1; ++y)
            for (int x = 0; x <= 1; ++x)
            {
                const int3 offset = int3(x, y, z);
                const float3 weight = lerp(1.f - blend, blend, float3(offset));
                result += weight.x * weight.y * weight.z * loadFace(base + offset, axis);
            }
    return result;
}

float3 sampleVelocity(float3 point)
{
    return float3(sampleFace(point, 0), sampleFace(point, 1), sampleFace(point, 2));
}

float4 sampleMedium(float3 point)
{
    const float3 bounded = clamp(point, float3(0.f), float3(gDims - 1));
    const int3 base = int3(floor(bounded));
    const float3 blend = frac(bounded);
    float4 result = 0.f;
    for (int z = 0; z <= 1; ++z)
        for (int y = 0; y <= 1; ++y)
            for (int x = 0; x <= 1; ++x)
            {
                const int3 offset = int3(x, y, z);
                const float3 weight = lerp(1.f - blend, blend, float3(offset));
                const uint id = index(min(base + offset, gDims - 1));
                result += weight.x * weight.y * weight.z * gInCells[id].medium;
            }
    return result;
}

[numthreads(4, 4, 4)]
void advect(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    SmokeCell cell;
    cell.velocity = 0.f;
    const float dtOverCell = gStep / gCellSize;
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 offset = axisOffset(axis);
        if (!inside(p + offset)) continue;
        const float3 face = float3(p) + float3(offset) * 0.5f;
        cell.velocity[axis] = sampleFace(face - dtOverCell * sampleVelocity(face), axis);
    }
    const float3 center = float3(p);
    cell.medium = sampleMedium(center - dtOverCell * sampleVelocity(center));
    gOutCells[index(p)] = cell;
}
