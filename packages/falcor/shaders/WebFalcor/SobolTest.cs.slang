import Utils.Sampling.SampleGenerator;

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
