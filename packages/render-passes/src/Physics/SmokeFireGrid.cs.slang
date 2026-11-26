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
    float gInletSurfaceBand;
    float gSourceTemperatureOffset;
    float gDensityBuoyancy;
    float3 gWindInletCenter;
    float3 gWindInletHalfSize;
    uint gCgCount;
    uint gCgGroups;
    uint gCgSlot;
};

StructuredBuffer<SmokeCell> gInCells;
StructuredBuffer<SmokeCell> gAdvectedCells;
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

float3 worldCell(float3 p)
{
    return gLow + (p + 0.5f) * gCellSize;
}

float sourceWeight(float3 p)
{
    if (gEnabled == 0) return 0.f;
    const float distance = length(worldCell(p) - gSource);
    if (gPrescribedSource == 0)
        return 1.f - smoothstep(0.2f, 1.f, distance / gRadius);
    if (distance < gRadius) return 1.f;
    if (gInletSurfaceBand <= 0.f) return 0.f;
    return sqrt(saturate(1.f - (distance - gRadius) / gInletSurfaceBand));
}

float4 updateMedium(float4 old, float source)
{
    float4 medium;
    const float decayedDensity = old.x * exp(-gDissipation * gStep);
    medium.x = gPrescribedSource != 0
        ? max(decayedDensity, source * gSourceDensity)
        : decayedDensity + source * gSmokeRate * gStep;
    medium.y = old.y * exp(-gCooling * gStep) + source * gHeatRate * gStep;
    if (gPrescribedSource != 0 && source > 0.f && gSourceTemperatureOffset != 0.f)
    {
        const float inletTemperature = source * gSourceTemperatureOffset;
        medium.y = inletTemperature > 0.f ? max(medium.y, inletTemperature) : min(medium.y, inletTemperature);
    }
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
void emitMedium(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    SmokeCell cell = gInCells[index(p)];
    cell.medium = updateMedium(cell.medium, sourceWeight(float3(p)));
    gOutCells[index(p)] = cell;
}

float sourceVelocityMask(float3 p)
{
    if (gEnabled == 0) return 0.f;
    if (gInletSurfaceBand <= 0.f) return sourceWeight(p);
    const float distance = length(worldCell(p) - gSource) - gRadius;
    return float(abs(distance) < gInletSurfaceBand);
}

float windVelocityMask(float3 p)
{
    if (any(gWindInletHalfSize <= 0.f)) return 0.f;
    const float3 outside = abs(worldCell(p) - gWindInletCenter) - gWindInletHalfSize;
    if (gInletSurfaceBand <= 0.f) return float(all(outside < 0.f));
    const float distance = length(max(outside, 0.f)) + min(max(outside.x, max(outside.y, outside.z)), 0.f);
    return float(abs(distance) < gInletSurfaceBand);
}

/// Add inlet velocity only to approach its signed target. Transverse velocity survives.
float addInletVelocity(float current, float target)
{
    return target > 0.f ? min(current + target, max(current, target))
        : max(current + target, min(current, target));
}

[numthreads(4, 4, 4)]
void referenceForces(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    SmokeCell cell = gInCells[index(p)];
    for (uint axis = 0; axis < 3; ++axis)
    {
        const int3 next = p + axisOffset(axis);
        if (!inside(next))
        {
            cell.velocity[axis] = 0.f;
            continue;
        }
        const float4 faceMedium = 0.5f * (cell.medium + gInCells[index(next)].medium);
        float velocity = cell.velocity[axis];
        if (axis == 1)
            velocity += gStep * (gBuoyancy * faceMedium.y + gDensityBuoyancy * faceMedium.x);
        const float source = 0.5f * (sourceVelocityMask(float3(p)) + sourceVelocityMask(float3(next)));
        const float wind = 0.5f * (windVelocityMask(float3(p)) + windVelocityMask(float3(next)));
        velocity = addInletVelocity(velocity, gSourceVelocity[axis] * source + gWind[axis] * wind);
        cell.velocity[axis] = clamp(velocity, -8.f, 8.f);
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

float loadFace(StructuredBuffer<SmokeCell> cells, int3 p, uint axis)
{
    if (p[axis] < 0 || p[axis] >= gDims[axis] - 1) return 0.f;
    return cells[index(clamp(p, int3(0), gDims - 1))].velocity[axis];
}

float sampleFace(StructuredBuffer<SmokeCell> cells, float3 point, uint axis)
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
                result += weight.x * weight.y * weight.z * loadFace(cells, base + offset, axis);
            }
    return result;
}

float3 sampleVelocity(float3 point)
{
    return float3(sampleFace(gInCells, point, 0), sampleFace(gInCells, point, 1), sampleFace(gInCells, point, 2));
}

float4 sampleMedium(StructuredBuffer<SmokeCell> cells, float3 point)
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
                result += weight.x * weight.y * weight.z * cells[id].medium;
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
        cell.velocity[axis] = sampleFace(gInCells, face - dtOverCell * sampleVelocity(face), axis);
    }
    const float3 center = float3(p);
    cell.medium = sampleMedium(gInCells, center - dtOverCell * sampleVelocity(center));
    gOutCells[index(p)] = cell;
}


// A reverse trace estimates the interpolation error. The departure-point donor
// bounds keep the correction from inventing density, heat, fuel or velocity extrema.
[numthreads(4, 4, 4)]
void correctAdvection(uint3 tid : SV_DispatchThreadID)
{
    const int3 p = int3(tid);
    if (!inside(p)) return;
    const uint id = index(p);
    const SmokeCell before = gInCells[id];
    SmokeCell cell = gAdvectedCells[id];
    const float dtOverCell = gStep / gCellSize;
    for (uint axis = 0u; axis < 3u; ++axis)
    {
        const int3 normal = axisOffset(axis);
        if (!inside(p + normal)) continue;
        const float3 face = float3(p) + 0.5f * float3(normal);
        const float3 delta = dtOverCell * sampleVelocity(face);
        const int3 low = int3(floor(face - delta - 0.5f * float3(normal)));
        float minimum = 1e20f, maximum = -1e20f;
        for (uint donor = 0u; donor < 8u; ++donor)
        {
            const int3 offset = int3(donor & 1u, (donor >> 1u) & 1u, donor >> 2u);
            const float value = loadFace(gInCells, low + offset, axis);
            minimum = min(minimum, value);
            maximum = max(maximum, value);
        }
        const float reverse = sampleFace(gAdvectedCells, face + delta, axis);
        cell.velocity[axis] = clamp(cell.velocity[axis] + 0.5f * (before.velocity[axis] - reverse), minimum, maximum);
    }
    const float3 center = float3(p);
    const float3 delta = dtOverCell * sampleVelocity(center);
    const int3 low = int3(floor(clamp(center - delta, 0.f, float3(gDims - 1))));
    float4 minimum = 1e20f, maximum = -1e20f;
    for (uint donor = 0u; donor < 8u; ++donor)
    {
        const int3 offset = int3(donor & 1u, (donor >> 1u) & 1u, donor >> 2u);
        const float4 value = gInCells[index(min(low + offset, gDims - 1))].medium;
        minimum = min(minimum, value);
        maximum = max(maximum, value);
    }
    const float4 reverse = sampleMedium(gAdvectedCells, center + delta);
    cell.medium = clamp(cell.medium + 0.5f * (before.medium - reverse), minimum, maximum);
    gOutCells[id] = cell;
}

RWStructuredBuffer<float> gResidual;
RWStructuredBuffer<float> gDirection;
RWStructuredBuffer<float> gProduct;
RWStructuredBuffer<float> gDotParts;
RWStructuredBuffer<float> gDotValues;

static const uint kCgThreads = 128u;
groupshared float sDot[kCgThreads];

int3 cellCoordinate(uint id)
{
    const uint3 dims = uint3(gDims);
    return int3(id % dims.x, id / dims.x % dims.y, id / (dims.x * dims.y));
}

float cellDegree(int3 p)
{
    return 6.f - float(p.x == 0) - float(p.y == 0) - float(p.z == 0)
        - float(p.x + 1 == gDims.x) - float(p.y + 1 == gDims.y) - float(p.z + 1 == gDims.z);
}

void writeDotPart(uint lane, uint group, float value)
{
    sDot[lane] = value;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kCgThreads / 2u; stride > 0u; stride /= 2u)
    {
        if (lane < stride) sDot[lane] += sDot[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) gDotParts[group] = sDot[0];
}

[numthreads(kCgThreads, 1, 1)]
void initCg(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= gCgCount) return;
    // Closed-face fluxes sum to zero. The gradient is independent of the
    // constant pressure mode, so solve the compatible system without a pinned cell.
    const float r = -gDivergence[i];
    gResidual[i] = r;
    gDirection[i] = r / cellDegree(cellCoordinate(i));
}

[numthreads(kCgThreads, 1, 1)]
void cgMatrixProduct(uint3 tid : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    const uint i = tid.x;
    float dotPart = 0.f;
    if (i < gCgCount)
    {
        const int3 p = cellCoordinate(i);
        const float own = gDirection[i];
        float applied = cellDegree(p) * own;
        for (uint axis = 0u; axis < 3u; ++axis)
        {
            const int3 offset = axisOffset(axis);
            if (inside(p - offset)) applied -= gDirection[index(p - offset)];
            if (inside(p + offset)) applied -= gDirection[index(p + offset)];
        }
        gProduct[i] = applied;
        dotPart = own * applied;
    }
    writeDotPart(lane.x, group.x, dotPart);
}

[numthreads(kCgThreads, 1, 1)]
void cgResidualDot(uint3 tid : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    const uint i = tid.x;
    float dotPart = 0.f;
    if (i < gCgCount)
    {
        const float r = gResidual[i];
        dotPart = (r / cellDegree(cellCoordinate(i))) * r;
    }
    writeDotPart(lane.x, group.x, dotPart);
}

[numthreads(1, 1, 1)]
void cgReduceDot(uint3 tid : SV_DispatchThreadID)
{
    float sum = 0.f;
    for (uint i = 0u; i < gCgGroups; ++i) sum += gDotParts[i];
    gDotValues[gCgSlot] = sum;
}

[numthreads(kCgThreads, 1, 1)]
void cgUpdate(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= gCgCount) return;
    const float rr = gDotValues[gCgSlot], product = gDotValues[2];
    if (rr <= 1e-12f || product <= 1e-12f) return;
    const float alpha = rr / product;
    gOutPressure[i] += alpha * gDirection[i];
    gResidual[i] -= alpha * gProduct[i];
}

[numthreads(kCgThreads, 1, 1)]
void cgDirection(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= gCgCount) return;
    const float before = gDotValues[gCgSlot], next = gDotValues[1u - gCgSlot];
    const float beta = before > 1e-12f ? next / before : 0.f;
    gDirection[i] = gResidual[i] / cellDegree(cellCoordinate(i)) + beta * gDirection[i];
}
