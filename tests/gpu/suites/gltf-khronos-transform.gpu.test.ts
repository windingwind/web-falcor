/**
 * Khronos texture-transform and multi-UV sample models (glTF-Sample-Assets 8f492390) through the importer, saved as
 * PNG artifacts for inspection: TextureTransformTest shows "correct" markers where the transform is right,
 * TextureTransformMultiTest and MultiUVTest exercise per-slot transforms and TEXCOORD_1. The assets are not in the
 * repo: place them under tests/gpu/assets/khronos-a3/<Model>/ (scripts fetch them on the node); missing assets skip.
 */
import { EnvMap, GltfImporter, LightType, float3 } from "@web-falcor/falcor";
import { gpuTest, saveArtifact, SkipError, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 512;

for (const model of ["TextureTransformTest", "TextureTransformMultiTest", "MultiUVTest"]) {
    gpuTest(`GltfKhronosTransform.${model}`, async ({ device }) => {
        const url = `/tests/gpu/assets/khronos-a3/${model}/${model}.gltf`;
        if (!(await fetch(url, { method: "HEAD" })).ok) throw new SkipError(`${url} not present`);
        const scene = await GltfImporter.importFromUrl(device, url, [{ type: LightType.Directional, dirW: new float3(0.3, -0.4, -1), intensity: new float3(1.5, 1.5, 1.5) }]);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.8, 0.8, 0.8, 1]) } as never));
        const b = scene.bounds;
        const center = new float3((b.minPoint.x + b.maxPoint.x) / 2, (b.minPoint.y + b.maxPoint.y) / 2, (b.minPoint.z + b.maxPoint.z) / 2);
        const extent = Math.max(b.maxPoint.x - b.minPoint.x, b.maxPoint.y - b.minPoint.y);
        scene.camera.setPosition(new float3(center.x, center.y, b.maxPoint.z + extent * 1.3));
        scene.camera.setTarget(center);
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(
            device,
            scene,
            [["SkyVisibility", "Sky", { brdf: "Material" }], ["DeferredLighting", "Light", { brdf: "Material", shadowMode: "None" }]],
            [
                ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "Light.skyIndirect"],
                ["G.vbuffer", "Light.vbuffer"],
                ["G.viewW", "Light.viewW"],
            ],
            ["Light.color"],
            kSize,
            kSize,
        );
        graph.execute(device.renderContext);
        const color = await readOutput(device, graph, "Light.color");
        const bytes = new Uint8Array(kSize * kSize * 4);
        for (let i = 0; i < kSize * kSize * 4; i++) {
            const linear = Math.min(1, Math.max(0, color[i]!));
            bytes[i] = Math.round(255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055));
        }
        await saveArtifact(`khronos-a3-${model}`, bytes, kSize, kSize, false);
        console.log(`[khronos-a3] ${model} importNotes=${JSON.stringify(scene.importNotes)}`);
        expectEq(color.some((value) => value > 0), true, `${model} rendered`);
    });
}
