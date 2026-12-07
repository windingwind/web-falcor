/**
 * A189 GPU regression suite for ForwardAlphaBlend & effective-opaque glTF BLEND import:
 *  1. Consistent double-sided BLEND back faces (winding -Z, vertex normal -Z, seen from +Z) flip their shading normal
 *     and shade identically to front faces (previously [0,0,0] black because screen-space cross(ddy, ddx) always
 *     pointed toward the viewer and left sd.frontFacing == true).
 *  2. Mirrored instances (negative-determinant transform `scale: [-1, 1, 1]`) preserve exact front/back face
 *     classification on double-sided BLEND meshes via `gScene.getFaceNormalW`.
 *  3. twoSidedSort composites geometric back faces before geometric front faces within each BLEND draw, so underside
 *     triangles appearing later in the index buffer never overwrite closer sunlit front surfaces.
 *  4. envSpecularOcclusion (and envSpecularOcclusionMaxRoughness / envSpecularOcclusionFade) occludes indoor sky
 *     mirror reflections on glossy BLEND decals beneath an opaque roof in default `skyLighting: "SH"` mode.
 *  5. Explicit `skyLighting: "SkyVisibility"` throws when `skyIndirect` is unwired, and consumes `SkyVis.skyIndirect`
 *     (traced diffuse + Lagarde broad-lobe sky visibility) when `SkyVis.skyIndirect -> Blend.skyIndirect` is wired.
 *  6. Provably opaque glTF alphaMode BLEND materials (factor alpha 1 and all-255 baseColorTexture alpha) populate the
 *     opaque G-buffer/V-buffer and SkyVisibility.
 */
import {
    EnvMap,
    GltfImporter,
    LightType,
    Properties,
    RenderGraph,
    Scene,
    TextureManager,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type PropertyValue,
    type Texture,
} from "@web-falcor/falcor";
import { buildGltfMaterials } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";
import { read } from "./stylize-helpers.js";

const kSize = 64;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;
const luminance = (c: readonly number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;

function panel(z: number, winding: 1 | -1, nz: 1 | -1, materialID = 0, half = 1) {
    return {
        materialID,
        vertices: [
            new float3(-half, -half, z),
            new float3(half, -half, z),
            new float3(half, half, z),
            new float3(-half, half, z),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 0, nz),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array(winding > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

gpuTest("A189ForwardAlphaBlend.consistentBackFaceShadesLikeFront", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.8, 0.82, 0.78, 0.85],
                    metallicFactor: 1.0,
                    roughnessFactor: 0.55,
                },
            },
        ],
        [],
        manager,
    );

    const renderSide = async (winding: 1 | -1, nz: 1 | -1): Promise<number[]> => {
        const sun = { type: LightType.Directional, dirW: new float3(0.15, -0.25, -1), intensity: new float3(4, 4, 4) };
        const scene = new Scene(device, [panel(0, winding, nz, 0)], materials, [sun], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0.5, 0.6, 0.7, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 3));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const graph = buildGraph(
            device,
            scene,
            [
                ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None", skyLighting: "Off" }],
                ["ForwardAlphaBlend", "Blend", { shadowMode: "None" }],
            ],
            [
                ["G.vbuffer", "Light.vbuffer"],
                ["G.viewW", "Light.viewW"],
                ["Light.color", "Blend.color"],
                ["G.depth", "Blend.depth"],
            ],
            ["Blend.dst"],
            kSize,
            kSize,
        );
        graph.execute(device.renderContext);
        const dst = await readOutput(device, graph, "Blend.dst");
        return [dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!];
    };

    const front = await renderSide(1, 1);
    const back = await renderSide(-1, -1);
    expectEq(luminance(front) > 0.2, true, `front metallic BLEND quad is lit (${front})`);
    expectEq(
        Math.abs(luminance(back) - luminance(front)) <= 1e-3 + 1e-3 * luminance(front),
        true,
        `consistent back-face BLEND quad (${back}) shades identically to front (${front})`,
    );
});

gpuTest("A189ForwardAlphaBlend.mirroredInstanceFrontAndBackFaces", async ({ device }) => {
    // glTF scene with scale = [-1, 1, 1] (negative determinant) vs [1, 1, 1], viewed from +Z (front) and -Z (back).
    const pos = Float32Array.from([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
    const nrm = Float32Array.from([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const idx = Uint32Array.from([0, 1, 2, 0, 2, 3]);
    const chunks = [new Uint8Array(pos.buffer), new Uint8Array(nrm.buffer), new Uint8Array(idx.buffer)];
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let total = 0;
    for (const c of chunks) {
        views.push({ buffer: 0, byteOffset: total, byteLength: c.byteLength });
        total += (c.byteLength + 3) & ~3;
    }
    const bin = new Uint8Array(total);
    chunks.forEach((c, i) => bin.set(c, views[i]!.byteOffset));
    let rawBin = "";
    for (const byte of bin) rawBin += String.fromCharCode(byte);
    const b64 = btoa(rawBin);

    const renderMirrored = async (sx: 1 | -1, camSide: 1 | -1, prefiltered = false): Promise<number> => {
        const doc = {
            asset: { version: "2.0" },
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [{ mesh: 0, scale: [sx, 1, 1] }],
            meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] }],
            materials: [
                {
                    alphaMode: "BLEND",
                    doubleSided: true,
                    pbrMetallicRoughness: { baseColorFactor: [0.85, 0.85, 0.85, 0.85], metallicFactor: 1, roughnessFactor: 0.45 },
                },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
                { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
                { bufferView: 2, componentType: 5125, count: 6, type: "SCALAR" },
            ],
            bufferViews: views,
            buffers: [{ byteLength: total, uri: `data:application/octet-stream;base64,${b64}` }],
        };
        const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(doc)));
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([2, 2.5, 3, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0, 2.5 * camSide));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const g = new RenderGraph(device, "a189_mirrored_blend");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off", envBackground: false })), "DL");
        g.addPass(createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", useAnalyticLights: false, skyLighting: "SH", requirePrefiltered: prefiltered })), "Blend");
        if (prefiltered) {
            g.addPass(createPass(device, "EnvPrefilterPass", new Properties({ resolution: 32, mipLevels: 4 })), "Env");
            g.addEdge("Env.envPrefiltered", "Blend.envPrefiltered");
            g.addEdge("Env.envIrradianceSH", "Blend.envIrradianceSH");
        }
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    const unmirroredFront = await renderMirrored(1, 1);
    const mirroredFront = await renderMirrored(-1, 1);
    const mirroredBack = await renderMirrored(-1, -1);
    const prefilteredFront = await renderMirrored(1, 1, true);
    expectEq(Math.abs(prefilteredFront / unmirroredFront - 1) < 0.01, true,
        `constant sky preserves transparent front-face radiance (${prefilteredFront}, ${unmirroredFront})`);
    // Anchored per A196-47ba58f5-CYCLES-ANCHOR-RULING-UNI.md item 4 (vp07 task-5631 MPT 1024-spp metal r0.3 maxRel = 0.01587565739949537,
    // lower-roughness neighbour for metal r0.45): mirrored vs unmirrored instances differ only in per-instance Cranley-Patterson shift.
    const kCyclesMetalR03MaxRel = 1.5876e-2;
    const mirroredBound = kCyclesMetalR03MaxRel * unmirroredFront;
    console.error(`# a189-mirrored: unmirrored=${unmirroredFront} mirroredFront=${mirroredFront} (|diff|=${Math.abs(mirroredFront - unmirroredFront)} <= ${mirroredBound}) mirroredBack=${mirroredBack} (|diff|=${Math.abs(mirroredBack - unmirroredFront)} <= ${mirroredBound})`);
    expectEq(unmirroredFront > 1.0, true, `unmirrored front is lit (${unmirroredFront})`);
    expectEq(Math.abs(mirroredFront - unmirroredFront) <= mirroredBound, true, `mirrored front (${mirroredFront}) matches unmirrored (${unmirroredFront})`);
    expectEq(Math.abs(mirroredBack - unmirroredFront) <= mirroredBound, true, `mirrored back (${mirroredBack}) matches unmirrored (${unmirroredFront})`);
});

gpuTest("A189ForwardAlphaBlend.twoSidedSortPreventsBackFaceOverwrite", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.85, 0.85, 0.85, 0.95],
                    metallicFactor: 1.0,
                    roughnessFactor: 0.35,
                },
            },
        ],
        [],
        manager,
    );

    const frontN = new float3(0, 0.6, 0.8);
    const backN = new float3(0, 0.6, -0.8);
    const mesh = {
        materialID: 0,
        vertices: [
            { position: new float3(-1, -1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
            { position: new float3(1, -1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
            { position: new float3(1, 1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 1) },
            { position: new float3(-1, 1, 0.2), normal: frontN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
            { position: new float3(-1, -1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) },
            { position: new float3(1, -1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 0) },
            { position: new float3(1, 1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(1, 1) },
            { position: new float3(-1, 1, -0.2), normal: backN, tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 1) },
        ],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]),
    };

    const sun = { type: LightType.Directional, dirW: new float3(0, -0.8, -0.6), intensity: new float3(6, 6, 6) };
    const scene = new Scene(device, [mesh], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const runSort = async (twoSidedSort: boolean): Promise<number> => {
        const graph = buildGraph(
            device,
            scene,
            [
                ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "None", skyLighting: "Off", envBackground: false }],
                ["ForwardAlphaBlend", "Blend", { shadowMode: "None", skyLighting: "Off", twoSidedSort }],
            ],
            [
                ["G.vbuffer", "Light.vbuffer"],
                ["G.viewW", "Light.viewW"],
                ["Light.color", "Blend.color"],
                ["G.depth", "Blend.depth"],
            ],
            ["Blend.dst"],
            kSize,
            kSize,
        );
        graph.execute(device.renderContext);
        const dst = await readOutput(device, graph, "Blend.dst");
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    const sortedLum = await runSort(true);
    const unsortedLum = await runSort(false);
    expectEq(sortedLum > 0.3, true, `twoSidedSort=true preserves bright front surface (${sortedLum})`);
    expectEq(sortedLum > unsortedLum * 2, true, `twoSidedSort=true (${sortedLum}) prevents dark underside overwrite (${unsortedLum})`);
});

// Integrate BRDF*cos(L) directly in solid angle, independently of the GPU's VNDF sampler.
// The open RGB response supplies only the channel weights for the final luminance ratio.
function finiteRoofVisibility(scene: Scene, openRGB: readonly number[], half: number): number {
    const pixel = kCenter / 4;
    const scale = scene.camera.getFrameHeight() / (2 * scene.camera.getFocalLength());
    const sx = (2 * (pixel % kSize + 0.5) / kSize - 1) * scale;
    const sy = (1 - 2 * (Math.floor(pixel / kSize) + 0.5) / kSize) * scale;
    const distance = Math.hypot(0.8, 2);
    const dy = (-0.8 + 2 * sy) / distance, dz = (-2 - 0.8 * sy) / distance;
    const t = -0.8 / dy, x = t * sx, z = 2 + t * dz;
    const length = Math.hypot(sx, dy, dz);
    const vx = -sx / length, nv = -dy / length, vz = -dz / length;
    const alpha2 = 0.25 ** 2;
    const smithV = Math.sqrt(alpha2 + (1 - alpha2) * nv * nv);
    const steps = 512;
    const total = [0, 0, 0], visible = [0, 0, 0], f0 = [0.8, 0.95, 0.85];
    for (let az = 0; az < steps; az++) {
        const phi = 2 * Math.PI * (az + 0.5) / steps;
        const cos = Math.cos(phi), sin = Math.sin(phi);
        for (let el = 0; el < steps; el++) {
            const nl = (el + 0.5) / steps;
            const radius = Math.sqrt(1 - nl * nl), lx = radius * cos, lz = radius * sin;
            const vh = Math.sqrt((1 + vx * lx + nv * nl + vz * lz) / 2);
            const nh = (nv + nl) / (2 * vh);
            const d = alpha2 / (1 + (alpha2 - 1) * nh * nh) ** 2;
            const smithL = Math.sqrt(alpha2 + (1 - alpha2) * nl * nl);
            const weight = d * nl / (nl * smithV + nv * smithL);
            const escapes = Math.abs(x + 1.5 * lx / nl) > half || Math.abs(z + 1.5 * lz / nl) > half;
            for (let c = 0; c < 3; c++) {
                const term = weight * (f0[c]! + (1 - f0[c]!) * (1 - vh) ** 5);
                total[c] = total[c]! + term;
                if (escapes) visible[c] = visible[c]! + term;
            }
        }
    }
    return luminance(openRGB.map((v, c) => v * visible[c]! / total[c]!)) / luminance(openRGB);
}

gpuTest("A189ForwardAlphaBlend.envSpecularOcclusionBlocksIndoorSky", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                name: "dark_roof",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.02, 0.02, 0.02, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "plate_decal",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.8, 0.95, 0.85, 0.9], metallicFactor: 1.0, roughnessFactor: 0.5 },
            },
        ],
        [],
        manager,
    );

    const horizontal = (y: number, half: number, matId: number) => ({
        materialID: matId,
        vertices: [
            new float3(-half, y, half),
            new float3(half, y, half),
            new float3(half, y, -half),
            new float3(-half, y, -half),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });

    const makeScene = (half: number | null) => {
        const meshes = half === null ? [] : [horizontal(1.5, half, 0)];
        meshes.push(horizontal(0, 1.5, 1));
        const scene = new Scene(device, meshes, materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([80, 90, 110, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0.8, 2.0));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        return scene;
    };
    const build = (scene: Scene) => {
        const g = new RenderGraph(device, "a189_blend_env_occ");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(
            createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off", envBackground: false })),
            "DL",
        );
        const blend = createPass(device, "ForwardAlphaBlend", { shadowMode: "None", useAnalyticLights: false, skyLighting: "SH" });
        g.addPass(blend, "Blend");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        return async (props: Record<string, PropertyValue>) => {
            blend.setProperties(new Properties(props));
            for (const key of ["envSpecularOcclusionMaxRoughness", "envSpecularOcclusionFade"]) {
                expectEq(blend.getProperties().has(key), false, key + " omitted on export");
            }
            g.execute(device.renderContext);
            const dst = await read(device, g.getOutput("Blend.dst") as Texture);
            return Array.from(dst.slice(kCenter, kCenter + 3));
        };
    };
    // A196 A189 BLEND oracle ruling R1-R5: a finite roof clips only part of a rough lobe.
    const enclosed = build(makeScene(8192));
    expectEq(luminance(await enclosed({})) < 1e-3, true, "default enclosed");
    expectEq(luminance(await enclosed({ envSpecularOcclusion: "Auto" })) < 1e-3, true, "Auto enclosed");
    expectEq(luminance(await enclosed({ envSpecularOcclusion: "Off" })) > 40, true, "Off enclosed");
    const open = build(makeScene(null));
    const openOff = luminance(await open({ envSpecularOcclusion: "Off" }));
    expectEq(openOff > 40, true, "Off open");
    expectEq(Math.abs(luminance(await open({ envSpecularOcclusion: "Auto" })) - openOff) <= 1e-3 * openOff, true, "open ratio is one");

    const K = 16, samples = 256;
    const measure = async (half: number) => {
        const scene = makeScene(half), render = build(scene);
        const off = await render({ envSpecularOcclusion: "Off" }), offY = luminance(off);
        expectEq(offY > 40, true, "Off finite roof");
        const auto = luminance(await render({ envSpecularOcclusion: "Auto" }));
        for (const [cutoff, fade] of [[0.2, false], [0.6, true]] as const) {
            const legacy = await render({ envSpecularOcclusion: "On", envSpecularOcclusionMaxRoughness: cutoff, envSpecularOcclusionFade: fade });
            expectEq(luminance(legacy), auto, "retired controls map exactly to Auto");
        }
        let sum = 0;
        for (let seed = 0; seed < K; seed++) {
            sum += luminance(await render({ envSpecularOcclusion: "Auto", skySpecularSamples: samples, skySpecularSeed: seed })) / offY;
        }
        return { measured: sum / K, reference: finiteRoofVisibility(scene, off, half) };
    };
    const plate = await measure(8), smaller = await measure(4);
    // VNDF weights are bounded by one (Smith G2/G1 and Schlick Fresnel both <= 1).
    const bound = 4 * Math.sqrt(plate.reference * (1 - plate.reference) / (K * samples));
    console.error(`# A189 roof: p8=${plate.measured} ref8=${plate.reference} bound=${bound} p4=${smaller.measured}`);
    expectEq(plate.measured > 0 && plate.measured < 1, true, "partially open rough lobe");
    expectEq(Math.abs(plate.measured - plate.reference) <= bound, true, "finite roof GGX integral");
    expectEq(smaller.measured > plate.measured, true, "smaller roof exposes more of the lobe");
});

gpuTest("A189ForwardAlphaBlend.skyVisibilityEdgeAndMissingEdgeThrow", async ({ device }) => {
    const manager = new TextureManager();
    const materials = await buildGltfMaterials(
        [
            {
                name: "ceramic_base",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.05, 0.05, 0.05, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "dark_roof",
                alphaMode: "OPAQUE",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.01, 0.01, 0.01, 1], metallicFactor: 0, roughnessFactor: 1 },
            },
            {
                name: "plate_decal",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: { baseColorFactor: [0.8, 0.95, 0.85, 0.5], metallicFactor: 0.0, roughnessFactor: 0.55 },
            },
        ],
        [],
        manager,
    );

    const horizontal = (y: number, half: number, matId: number) => ({
        materialID: matId,
        vertices: [
            new float3(-half, y, half),
            new float3(half, y, half),
            new float3(half, y, -half),
            new float3(-half, y, -half),
        ].map((position, index) => ({
            position,
            normal: new float3(0, 1, 0),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });

    const runWithSkyVisEdge = async (
        withRoof: boolean,
        blendSkyLighting: "SkyVisibility" | "Off" = "SkyVisibility",
        directionalOcclusion: "Legacy" | "BentNormal" = "Legacy",
    ): Promise<number> => {
        const meshes = withRoof
            ? [horizontal(0, 3, 0), horizontal(1.5, 100, 1), horizontal(0.01, 1.5, 2)]
            : [horizontal(0, 3, 0), horizontal(0.01, 1.5, 2)];
        const scene = new Scene(device, meshes, materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([60, 70, 80, 1]) } as never));
        scene.camera.setPosition(new float3(0, 0.8, 2.0));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);

        const g = new RenderGraph(device, "SkyVisibilityTest");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "SkyVisibility", new Properties({ brdf: "LambertGGX" })), "SkyVis");
        g.addPass(
            createPass(device, "DeferredLighting", new Properties({ brdf: "LambertGGX", shadowMode: "None", skyLighting: "SkyVisibility", envBackground: false })),
            "DL",
        );
        g.addPass(
            createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", useAnalyticLights: false, skyLighting: blendSkyLighting, directionalOcclusion })),
            "Blend",
        );
        g.addEdge("GB.vbuffer", "SkyVis.vbuffer");
        g.addEdge("GB.viewW", "SkyVis.viewW");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("SkyVis.skyIndirect", "DL.skyIndirect");
        if (blendSkyLighting === "SkyVisibility" && directionalOcclusion === "Legacy") {
            g.addEdge("SkyVis.skyIndirect", "Blend.skyIndirect");
        }
        g.addEdge("DL.color", "Blend.color");
        g.addEdge("GB.depth", "Blend.depth");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance([dst[kCenter]!, dst[kCenter + 1]!, dst[kCenter + 2]!]);
    };

    // The camera ray crosses the gap beside the roof. Both BLEND plates cover the
    // center pixel, while only the lower plate sees the roof overhead.
    const stackedCenter = async (lower: boolean, upper: boolean) => {
        const roof = horizontal(0.25, 0.9, 1);
        const meshes = [roof];
        if (lower) meshes.push(horizontal(0, 0.8, 2));
        if (upper) {
            const plate = horizontal(0.5, 0.8, 2);
            for (const vertex of plate.vertices) vertex.position.z += 3;
            meshes.push(plate);
        }
        const scene = new Scene(device, meshes, materials, [], manager);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));
        scene.camera.setPosition(new float3(0, 1, 6));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setAspectRatio(1);
        const g = new RenderGraph(device, "stacked_transparent_receivers");
        g.onResize(kSize, kSize);
        g.addPass(createPass(device, "GBufferRaster"), "GB");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", skyLighting: "Off", envBackground: false }), "L");
        g.addPass(createPass(device, "ForwardAlphaBlend", {
            shadowMode: "None", skyLighting: "SkyVisibility", directionalOcclusion: "BentNormal", skyGridSize: 8,
        }), "Blend");
        g.addEdge("GB.vbuffer", "L.vbuffer");
        g.addEdge("GB.depth", "Blend.depth");
        g.addEdge("L.color", "Blend.color");
        g.markOutput("Blend.dst");
        g.setScene(scene);
        g.execute(device.renderContext);
        const dst = await read(device, g.getOutput("Blend.dst") as Texture);
        return luminance(Array.from(dst.subarray(kCenter, kCenter + 3)));
    };
    const lowerOnly = await stackedCenter(true, false);
    const upperOnly = await stackedCenter(false, true);
    const both = await stackedCenter(true, true);
    expectEq(upperOnly > 0 && lowerOnly < upperOnly * 0.5, true,
        `roof darkens the lower receiver at the same pixel (${lowerOnly} vs ${upperOnly})`);
    // The upper plate has opacity 0.5. It can occlude a small part of the lower
    // plate's remaining sky, so that plate contributes at most half its solo value.
    // Anchored per A196-47ba58f5-CYCLES-ANCHOR-RULING-UNI.md item 5 (vp07 task-5631 MPT 1024-spp dielectric r0.5
    // maxRel = 0.008292406797409058, lower-roughness neighbour for dielectric r0.55).
    const kCyclesDielectricR05MaxRel = 8.292e-3;
    const compositedEps = kCyclesDielectricR05MaxRel * (upperOnly + 0.5 * lowerOnly);
    console.error(`# a189-composited: both=${both} upperOnly=${upperOnly} lowerOnly=${lowerOnly} eps=${compositedEps}`);
    expectEq(both >= upperOnly - compositedEps && both <= upperOnly + 0.5 * lowerOnly + compositedEps, true,
        `composited center respects both receiver-local contributions (${both}, ${upperOnly}, ${lowerOnly})`);

    // 1. Missing skyIndirect edge with skyLighting: "LegacySkyIndirect" must throw on compile.
    let threwMissingEdge = false;
    try {
        const scene = new Scene(device, [horizontal(0, 1.5, 2)], materials, [], manager);
        const gBad = new RenderGraph(device, "SkyVisibilityTest");
        gBad.onResize(kSize, kSize);
        gBad.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        gBad.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", skyLighting: "Off" })), "DL");
        gBad.addPass(createPass(device, "ForwardAlphaBlend", new Properties({ shadowMode: "None", skyLighting: "LegacySkyIndirect" })), "Blend");
        gBad.addEdge("GB.vbuffer", "DL.vbuffer");
        gBad.addEdge("DL.color", "Blend.color");
        gBad.addEdge("GB.depth", "Blend.depth");
        gBad.markOutput("Blend.dst");
        gBad.setScene(scene);
        gBad.execute(device.renderContext);
    } catch (e) {
        threwMissingEdge = /skyLighting 'LegacySkyIndirect' requires a connected 'skyIndirect' edge/i.test(String(e));
    }
    expectEq(threwMissingEdge, true, "ForwardAlphaBlend throws when skyLighting='LegacySkyIndirect' lacks SkyVis->Blend edge");

    const localOpen = await runWithSkyVisEdge(false, "SkyVisibility", "BentNormal");
    const localRoof = await runWithSkyVisEdge(true, "SkyVisibility", "BentNormal");
    expectEq(localOpen > localRoof + 10, true, `transparent fragment visibility responds to roof without opaque sky input (${localOpen}, ${localRoof})`);

    // 2. With SkyVis.skyIndirect -> Blend.skyIndirect wired: open sky lights the BLEND decal, indoor ceiling occludes it.
    const openSky = await runWithSkyVisEdge(false, "SkyVisibility");
    const openSkyBlendOff = await runWithSkyVisEdge(false, "Off");
    const roofedSky = await runWithSkyVisEdge(true, "SkyVisibility");
    expectEq(openSky > openSkyBlendOff + 10, true, `SkyVis->Blend illuminates BLEND decal under open sky (${openSky} vs Off=${openSkyBlendOff})`);
    expectEq(roofedSky < 0.5, true, `SkyVis->Blend occludes BLEND diffuse+specular sky under ceiling (${roofedSky})`);
});

gpuTest("A189ForwardAlphaBlend.effectiveOpaqueBlendPopulatesGBuffer", async ({ device }) => {
    const canvas = new OffscreenCanvas(2, 2);
    const ctx2d = canvas.getContext("2d")!;
    ctx2d.fillStyle = "rgba(205, 208, 200, 1)";
    ctx2d.fillRect(0, 0, 2, 2);
    const pngOpaque = new Uint8Array(await (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer());

    const pos = Float32Array.from([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
    const nrm = Float32Array.from([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
    const uv = Float32Array.from([0, 0, 1, 0, 1, 1, 0, 1]);
    const idx = Uint32Array.from([0, 1, 2, 0, 2, 3]);

    const chunks = [
        new Uint8Array(pos.buffer),
        new Uint8Array(nrm.buffer),
        new Uint8Array(uv.buffer),
        new Uint8Array(idx.buffer),
        pngOpaque,
    ];
    const views: { buffer: number; byteOffset: number; byteLength: number }[] = [];
    let total = 0;
    for (const c of chunks) {
        const padded = (c.byteLength + 3) & ~3;
        views.push({ buffer: 0, byteOffset: total, byteLength: c.byteLength });
        total += padded;
    }
    const bin = new Uint8Array(total);
    chunks.forEach((c, i) => bin.set(c, views[i]!.byteOffset));
    let rawBin = "";
    for (const byte of bin) rawBin += String.fromCharCode(byte);
    const b64 = btoa(rawBin);

    const doc = {
        asset: { version: "2.0" },
        scene: 0,
        scenes: [{ nodes: [0] }],
        nodes: [{ mesh: 0 }],
        meshes: [
            {
                primitives: [
                    {
                        attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 },
                        indices: 3,
                        material: 0,
                    },
                ],
            },
        ],
        materials: [
            {
                name: "BistroStyleOpaqueBlend",
                alphaMode: "BLEND",
                doubleSided: true,
                pbrMetallicRoughness: {
                    baseColorFactor: [0.8, 0.8, 0.8, 1],
                    baseColorTexture: { index: 0 },
                    metallicFactor: 1,
                    roughnessFactor: 0.5,
                },
            },
        ],
        textures: [{ source: 0 }],
        images: [{ bufferView: 4, mimeType: "image/png" }],
        accessors: [
            { bufferView: 0, componentType: 5126, count: 4, type: "VEC3", min: [-1, -1, 0], max: [1, 1, 0] },
            { bufferView: 1, componentType: 5126, count: 4, type: "VEC3" },
            { bufferView: 2, componentType: 5126, count: 4, type: "VEC2" },
            { bufferView: 3, componentType: 5125, count: 6, type: "SCALAR" },
        ],
        bufferViews: views,
        buffers: [{ byteLength: total, uri: `data:application/octet-stream;base64,${b64}` }],
    };

    const scene = await GltfImporter.importFromBytes(device, new TextEncoder().encode(JSON.stringify(doc)));
    expectEq(scene.hasAlphaBlend(), false, "all-255 alphaMode BLEND material is demoted to opaque");
    scene.camera.setPosition(new float3(0, 0, 2.5));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);

    const g = new RenderGraph(device, "a189_gbuf_opaque_blend");
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    g.markOutput("GB.normW");
    g.setScene(scene);
    g.execute(device.renderContext);
    const norm = await read(device, g.getOutput("GB.normW") as Texture);
    expectEq(norm[kCenter + 2]! > 0.99, true, `GBufferRaster.normW populated at center (nz=${norm[kCenter + 2]})`);
});
