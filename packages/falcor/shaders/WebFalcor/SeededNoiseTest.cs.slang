/** CPU/GPU parity probe for the seeded utility, not a render-pass effect. */
import WebFalcor.Utils.SeededNoise;

cbuffer TestParameters
{
    uint gSeed;
    uint gStream;
    uint gCount;
};
RWStructuredBuffer<uint4> gResults;

[numthreads(64, 1, 1)]
void main(uint3 dispatchThread : SV_DispatchThreadID)
{
    uint index = dispatchThread.x;
    if (index >= gCount) return;
    float position = (float(index) - 128.f) * 0.125f;
    gResults[index] = uint4(
        seededHash(gSeed, index, gStream),
        asuint(seededUniform(gSeed, index, gStream)),
        asuint(seededValueNoise1D(position, gSeed, gStream)),
        seededHash(gSeed, 0xffffffffu - index, gStream)
    );
}
