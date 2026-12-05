/**
 * A211 test probe (tests/gpu/suites/bsdf-furnace.gpu.test.ts): white furnace for a scene material's BSDF.
 * One row of 256 threads per (material, cos theta) job; each thread averages gSamples sample() weights and records the
 * worst relative |weight - eval / evalPdf| over its non-delta samples.
 */
import Scene.Shading;
import Utils.Sampling.UniformSampleGenerator;

cbuffer CB { uint gMaterialCount; uint gCosCount; uint gSamples; }
StructuredBuffer<float> gCosThetas;
RWStructuredBuffer<float4> gResults; // per thread: xyz = mean weight, w = max relative |weight - eval / pdf|

[numthreads(256, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    const uint job = id.y;
    if (job >= gMaterialCount * gCosCount) return;
    const uint materialID = job / gCosCount;
    const float cosTheta = gCosThetas[job % gCosCount];

    ShadingData sd;
    sd.frame = ShadingFrame::createIdentity();
    sd.faceN = sd.frame.N;
    sd.frontFacing = true;
    sd.mtl = gScene.materials.getMaterialHeader(materialID);
    sd.materialID = materialID;
    sd.IoR = 1.f;
    sd.V = float3(sqrt(1.f - cosTheta * cosTheta), 0.f, cosTheta);
    let lod = ExplicitLodTextureSampler(0.f);
    let mi = gScene.materials.getMaterialInstance(sd, lod);

    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, 0);
    float3 sum = float3(0.f);
    float worst = 0.f;
    for (uint i = 0; i < gSamples; i++)
    {
        BSDFSample s;
        if (!mi.sample(sd, sg, s, true)) continue;
        sum += s.weight;
        if (s.pdf > 0.f)
        {
            const float pdf = mi.evalPdf(sd, s.wo, true);
            const float3 ratio = pdf > 0.f ? mi.eval(sd, s.wo, sg) / pdf : float3(0.f);
            const float3 d = abs(ratio - s.weight) / max(max(s.weight.x, max(s.weight.y, s.weight.z)), 1e-3f);
            worst = max(worst, max(d.x, max(d.y, d.z)));
        }
    }
    gResults[job * 256 + id.x] = float4(sum / float(gSamples), worst);
}
