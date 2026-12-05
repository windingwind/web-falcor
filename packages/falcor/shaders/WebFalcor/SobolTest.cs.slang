import Utils.Sampling.SampleGenerator;
import WebFalcor.PathSampleGenerator;

RWStructuredBuffer<uint> gSamples;

[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    SampleGenerator generator = SampleGenerator(uint2(id.y, 3), id.x);
    uint offset = (id.y * 256u + id.x) * 68u;
    for (uint dimension = 0u; dimension < 68u; dimension++)
    {
        gSamples[offset + dimension] = generator.next();
    }
}

[numthreads(16, 1, 1)]
void crossBlockQuadrants(uint3 id : SV_DispatchThreadID)
{
    SampleGenerator generator = SampleGenerator(uint2(id.y, 3), id.x);
    uint mask = 0u;
    uint bit = 0u;
    for (uint dimension = 0u; dimension <= 128u; dimension++)
    {
        const uint value = generator.next();
        if (dimension == 0u || dimension == 3u || dimension == 63u ||
            dimension == 64u || dimension == 67u || dimension == 128u)
        {
            mask |= (value >> 31u) << bit;
            bit++;
        }
    }
    gSamples[id.y * 4096u + id.x] = mask;
}

[numthreads(16, 1, 1)]
void frameSamples(uint3 id : SV_DispatchThreadID)
{
    const uint2 pixel = uint2(id.y, 3u);
    SampleGenerator adaptive = makePathSampleGenerator(pixel, id.x, 0u, 16u, true);
    SampleGenerator fixedOne = makePathSampleGenerator(pixel, id.x, 0u, 1u, false);
    SampleGenerator oldAdaptive = SampleGenerator(pixel, id.x * 16u);
    SampleGenerator oldFixed = SampleGenerator(pixel, id.x);

    const uint outIndex = (id.y * 1024u + id.x) * 4u;
    const uint a = adaptive.next();
    const uint b = adaptive.next();
    const uint f = fixedOne.next();
    const uint f2 = fixedOne.next();
    const uint oldA = oldAdaptive.next();
    const uint oldB = oldAdaptive.next();
    const uint oldF = oldFixed.next();
    const uint oldF2 = oldFixed.next();
    gSamples[outIndex] = a;
    gSamples[outIndex + 1u] = b;
    gSamples[outIndex + 2u] = f;
    gSamples[outIndex + 3u] = uint(a == oldA && b == oldB && f == oldF && f2 == oldF2);
}
