import { ComputePass, ResourceBindFlags, Scene, TextureManager, float2, float3, float4 } from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { expectEq, gpuTest } from "../harness/registry.js";

function triangle(x: number, z: number) {
    return [[x, 0], [x + 1, 0], [x, 1]].map(([px, py]) => ({
        position: new float3(px!, py!, z),
        normal: new float3(0, 0, -1),
        tangent: new float4(1, 0, 0, 1),
        texCrd: new float2(0, 0),
    }));
}

gpuTest("A217.BlendEndpoint.skipsOnlySampledEmitterAndAdvancesOneUlp", async ({ device }) => {
    const next = 1 + 2 ** -23;
    const manager = new TextureManager();
    const materials = await buildGltfMaterials([
        { alphaMode: "BLEND", doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.5] } },
        { emissiveFactor: [1, 0.5, 0.25] },
    ], [], manager);
    const indices = new Uint32Array([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    const scene = new Scene(device, [
        { materialID: 0, indices, vertices: [...triangle(0, 1), ...triangle(2, 1), ...triangle(4, 1)] },
        // The sampled emitter is (instance 1, primitive 1). Primitive 0 is off the query ray.
        { materialID: 1, indices, vertices: [...triangle(8, 2), ...triangle(0, 2), ...triangle(2, next)] },
    ], materials, [], manager);
    const defines = scene.getSceneDefines().add("MAX_TRANSPARENT_BOUNCES", "1");
    const pass = ComputePass.create(device, { path: "WebFalcor/A217BlendEndpointTest.cs.slang", defines });
    const output = device.createStructuredBuffer(16, 2, ResourceBindFlags.UnorderedAccess);
    try {
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["gResults"] = output;
        pass.execute(device.renderContext, 1);
        const result = Array.from(new Float32Array((await device.renderContext.readBuffer(output)).buffer));

        // Independent FP64 plane replay: origin z=0 and d.z=1 give exact hit distances z.
        const firstHit = (planes: number[], tMin: number) => planes.find((z) => z >= tMin && z <= 2) ?? -1;
        const distances = [firstHit([1, next], 1), firstHit([1, next], next), firstHit([1], next)];
        console.log(`# A217 E1 transmittance and ULP boundary ${JSON.stringify(result)}`);
        expectEq(result[0], 0, "the baseline ray is blocked by the opaque emitter");
        expectEq(result[1], 0.5, "correct emitter ID keeps the earlier 50% BLEND loss");
        expectEq(result[2], 0, "the same instance with a different primitive does not skip the emitter");
        expectEq(result[3], 0, "a different instance with the same primitive does not skip the emitter");
        expectEq(result[4], distances[0], "the hit at tMin is accepted");
        expectEq(result[5], distances[1], "the surface one float above the first hit is not skipped");
        expectEq(result[6], distances[2], "stepping past a single layer does not re-hit it");
        expectEq(result[7], 0, "the sampled emitter skip does not bypass the earlier BLEND budget");
    } finally {
        output.destroy();
    }
});
