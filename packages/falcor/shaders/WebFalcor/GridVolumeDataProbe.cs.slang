/**
 * Dumps gScene's GridVolumeData for one volume as 48 floats (integer fields as their bit patterns), in the order of
 * GridVolumeData.slang: transform (16, row-major), invTransform (16), boundsMin, densityScale, boundsMax,
 * emissionScale, densityGrid, emissionGrid, flags, anisotropy, albedo, emissionTemperature. Test-only: lets the
 * placement tests read exactly what the shaders see, bit for bit.
 */
import Scene.Scene;

cbuffer CB
{
    uint gVolumeIndex;
}

RWStructuredBuffer<float> gOut;

// Floats per matrix and the offset of each block in gOut.
static const uint kMatrixFloats = 16u;
static const uint kInvTransformOffset = 16u;
static const uint kParamsOffset = 32u;

[numthreads(1, 1, 1)]
void main()
{
    const GridVolume volume = gScene.getGridVolume(gVolumeIndex);
    for (uint i = 0u; i < kMatrixFloats; i++)
    {
        gOut[i] = volume.data.transform[i / 4u][i % 4u];
        gOut[kInvTransformOffset + i] = volume.data.invTransform[i / 4u][i % 4u];
    }
    const uint o = kParamsOffset;
    gOut[o + 0u] = volume.data.boundsMin.x;
    gOut[o + 1u] = volume.data.boundsMin.y;
    gOut[o + 2u] = volume.data.boundsMin.z;
    gOut[o + 3u] = volume.data.densityScale;
    gOut[o + 4u] = volume.data.boundsMax.x;
    gOut[o + 5u] = volume.data.boundsMax.y;
    gOut[o + 6u] = volume.data.boundsMax.z;
    gOut[o + 7u] = volume.data.emissionScale;
    gOut[o + 8u] = asfloat(volume.data.densityGrid);
    gOut[o + 9u] = asfloat(volume.data.emissionGrid);
    gOut[o + 10u] = asfloat(volume.data.flags);
    gOut[o + 11u] = volume.data.anisotropy;
    gOut[o + 12u] = volume.data.albedo.x;
    gOut[o + 13u] = volume.data.albedo.y;
    gOut[o + 14u] = volume.data.albedo.z;
    gOut[o + 15u] = volume.data.emissionTemperature;
}
