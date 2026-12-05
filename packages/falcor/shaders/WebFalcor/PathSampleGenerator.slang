#include "Utils/Sampling/SampleGeneratorType.slangh"
import Utils.Sampling.SampleGenerator;

export SampleGenerator makePathSampleGenerator(uint2 pixel, uint frame, uint sampleIndex, uint sampleStride, bool adaptive)
{
#if SAMPLE_GENERATOR_TYPE == SAMPLE_GENERATOR_SOBOL
    if (adaptive)
    {
        SampleGenerator generator = SampleGenerator(pixel, sampleIndex);
        generator.scrambleFrame(frame);
        return generator;
    }
#endif
    return SampleGenerator(pixel, frame * sampleStride + sampleIndex);
}
