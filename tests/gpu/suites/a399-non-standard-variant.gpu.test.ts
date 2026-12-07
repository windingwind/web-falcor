/**
 * A399: MaterialFactory.getStandardMaterialInstance (A211 phase 3) names StandardMaterialInstance in its signature, whose
 * import used to sit under WEBFALCOR_MTL_STANDARD. A scene without any Standard material (RGL-only, PBRT-only, ...) then failed
 * Slang E30015 (undefined StandardMaterialInstance) for every program that imports the factory. The type is now imported in
 * every variant. Fails on the parent (compile error), passes with the fix; the first test needs no media.
 */

import { ComputePass, MaterialType, MemoryType, Buffer, ResourceBindFlags, Scene, float2, float3, float4 } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";


function makeScene(device: ConstructorParameters<typeof Scene>[0], type: MaterialType) {
    const vertices = [
        { position: new float3(0, 0, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
        { position: new float3(1, 0, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
        { position: new float3(0, 1, 0), normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
    ];
    return new Scene(device, [{ vertices, indices: new Uint32Array([0, 1, 2]), materialID: 0 }], [{ name: "a399", basic: {}, header: { materialType: type } }]);
}

async function run(device: ConstructorParameters<typeof Scene>[0], scene: Scene): Promise<number> {
    const out = new Buffer(device, { size: 16, structSize: 16, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess, memoryType: MemoryType.DeviceLocal, name: "a399::out" });
    const pass = ComputePass.create(device, { path: "WebFalcor/A399StdInstanceProbe.cs.slang", defines: scene.getSceneDefines() });
    const root = pass.getRootVar();
    scene.bindShaderData(root);
    root["gOut"] = out;
    pass.execute(device.renderContext, 1, 1);
    return new Float32Array((await device.renderContext.readBuffer(out)).buffer)[0]!;
}

gpuTest("A399.getStandardMaterialInstanceCompilesWithoutStandardMaterials", async ({ device }) => {
    // A PBRTDiffuse-only scene: WEBFALCOR_MTL_STANDARD = 0 (the RGL-only variant fails identically).
    const scene = makeScene(device, MaterialType.PBRTDiffuse);
    expectEq(String(scene.getSceneDefines().get("WEBFALCOR_MTL_STANDARD")), "0", "scene has no Standard material");
    expectEq(await run(device, scene), 0, "non-Standard material: getStandardMaterialInstance returns false");
});

gpuTest("A399.getStandardMaterialInstanceStillWorksForStandard", async ({ device }) => {
    const scene = makeScene(device, MaterialType.Standard);
    expectEq(String(scene.getSceneDefines().get("WEBFALCOR_MTL_STANDARD")), "1", "Standard scene");
    expectEq(await run(device, scene), 1, "Standard material: getStandardMaterialInstance returns true");
});
