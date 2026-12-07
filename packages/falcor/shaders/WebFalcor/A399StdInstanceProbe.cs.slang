// A399: compile + run probe for MaterialFactory.getStandardMaterialInstance on scenes with or without Standard materials.
import Scene.Shading;
RWStructuredBuffer<float4> gOut;
[numthreads(1, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    ShadingData sd;
    sd.frame = ShadingFrame::createIdentity();
    sd.faceN = sd.frame.N;
    sd.frontFacing = true;
    sd.mtl = gScene.materials.getMaterialHeader(0);
    sd.materialID = 0;
    sd.IoR = 1.f;
    sd.uv = float2(0.5f, 0.5f);
    sd.V = float3(0.f, 0.f, 1.f);
    let lod = ExplicitLodTextureSampler(0.f);
    StandardMaterialInstance smi;
    const bool stdMtl = gScene.materials.getStandardMaterialInstance(sd, lod, 0u, smi);
    gOut[0] = float4(stdMtl ? 1.f : 0.f, 0.f, 0.f, 0.f);
}
