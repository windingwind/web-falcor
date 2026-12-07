import {
    AlphaMode, EnvMap, MaterialType, Properties, RenderGraph, ResourceBindFlags, ResourceFormat, ResourceType, Scene, Texture,
    createPass, float2, float3, float4, float4x4, packTextureHandle, TextureHandleMode, TextureManager,
    type Device, type SceneMaterialDesc, type SceneMeshDesc,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { TextureSlot, kIdentitySlotMapping, type TextureSlotMapping } from "../../../packages/falcor/src/Scene/Material/MaterialExtension.js";
import { expectClose, expectEq, gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const defaultExtent = 33;

function plane(z: number, materialID: number) {
    return {
        materialID,
        vertices: [
            new float3(-2, -2, z), new float3(2, -2, z),
            new float3(2, 2, z), new float3(-2, 2, z),
        ].map((position, index) => ({
            position, normal: new float3(0, 0, 1), tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };
}

interface Optics {
    thin: boolean;
    background: number | ((x: number) => number);
    angle?: number;
    thickness?: number;
    authoredThickness?: number;
    texturedVolume?: boolean;
    instanceScale?: readonly [number, number, number];
    absorption?: number;
    sky?: boolean;
    extent?: number;
    roughness?: number;
}

async function render(device: Device, blend: boolean, weight: number, blocked = false, furnace?: Optics, project?: (scene: Scene) => void) {
    const size = furnace?.extent ?? defaultExtent;
    const centerPixel = Math.floor(size / 2);
    const center = (centerPixel * size + centerPixel) * 4;
    const manager = new TextureManager();
    const textureSlots: (TextureSlotMapping | undefined)[] = [];
    let thicknessTexture: number | undefined;
    if (furnace?.texturedVolume) {
        const bitmap = await createImageBitmap(new ImageData(new Uint8ClampedArray([
            255, 0, 0, 255, 255, 192, 0, 255,
        ]), 2, 1));
        thicknessTexture = packTextureHandle(TextureHandleMode.Texture, manager.addTexture({ bitmap, srgb: false }));
        textureSlots[TextureSlot.VolumeThickness] = { ...kIdentitySlotMapping, uvSet: 1 };
    }
    const glass: SceneMaterialDesc = {
        ...(furnace?.authoredThickness !== undefined && {
            extension: { textureSlots, volumeThickness: { factor: furnace.authoredThickness, texture: thicknessTexture } },
        }),
        header: { materialType: MaterialType.Standard, thinSurface: furnace?.thin ?? true, ior: furnace ? 1.5 : 1, alphaMode: AlphaMode.Opaque, alphaBlend: blend },
        basic: {
            baseColor: new float4(0, 0, 0, 0.5), applyBaseColorFactor: true,
            transmission: new float3(1, furnace ? 1 : 0, furnace ? 1 : 0), specularTransmission: weight,
            specular: new float4(0, furnace?.roughness ?? 0, 0, 0),
            ...(furnace?.absorption !== undefined && { volumeAbsorption: new float3(furnace.absorption, furnace.absorption, furnace.absorption) }),
        },
    };
    const glassMesh: SceneMeshDesc = plane(1, 0);
    if (furnace?.texturedVolume) glassMesh.texCrd1 = new Float32Array([0.75, 0.5, 0.75, 0.5, 0.75, 0.5, 0.75, 0.5]);
    if (furnace?.instanceScale) {
        const [x, y, z] = furnace.instanceScale;
        const transform = float4x4.identity();
        transform.set(0, 0, x);
        transform.set(1, 1, y);
        transform.set(2, 2, z);
        transform.set(2, 3, 1 - z);
        glassMesh.transform = transform;
    }
    const scene = new Scene(device, [glassMesh, plane(blocked ? 1.5 : 0, 1)], [glass, { basic: {} }], [], manager);
    const useSky = furnace && furnace.sky !== false;
    if (useSky) scene.setEnvMap(new EnvMap(device, {
        width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]),
    } as never));
    const angle = furnace?.angle ?? 0;
    scene.camera.setPosition(new float3(2 * Math.sin(angle), 0, 1 + 2 * Math.cos(angle)));
    scene.camera.setTarget(new float3(0, 0, 1));
    scene.camera.setAspectRatio(1);
    project?.(scene);
    const graph = new RenderGraph(device, "A217 forward translucency");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", {
        ...(furnace?.thickness !== undefined && { slabThickness: furnace.thickness }),
        ...(useSky && { skyLighting: "SkyVisibility", envSpecularOcclusion: "Off" }),
    }), "T");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    function colorTexture(rgba: (x: number) => readonly number[]) {
        const texture = new Texture(device, {
            type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource,
        });
        const pixels = new Float32Array(size * size * 4);
        for (let pixel = 0; pixel < size * size; pixel++) pixels.set(rgba(pixel % size), pixel * 4);
        texture.setSubresourceBlob(0, 0, pixels);
        return texture;
    }
    const b = furnace?.background;
    graph.setInput("P.color", colorTexture(x => {
        if (b === undefined) return [0.2, 0.6, 0.8, 1];
        const value = typeof b === "number" ? b : b(x);
        return [value, value, value, 1];
    }));
    if (useSky) graph.setInput("T.skyIndirect", colorTexture(() => [0, 0, 0, 1]));
    graph.markOutput("T.dst");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const result = await readOutput(device, graph, "T.dst");
    return Array.from(result.slice(center, center + 3));
}

gpuTest("A217.ForwardTranslucency.compositesBlendAndTransmissionInOneDrawStage", async ({ device }) => {
    const pureBlend = await render(device, true, 0);
    const pureGlass = await render(device, false, 1);
    const both = await render(device, true, 1);
    const blocked = await render(device, true, 1, true);
    console.log(`# A217_FORWARD blend=${pureBlend} glass=${pureGlass} both=${both} blocked=${blocked}`);
    const cases = [
        [pureBlend, [0.1, 0.3, 0.4]], [pureGlass, [0.2, 0, 0]],
        [both, [0.2, 0.3, 0.4]], [blocked, [0.2, 0.6, 0.8]],
    ] as const;
    for (const [actual, expected] of cases) {
        expectEq(actual.every((value, i) => Math.abs(value - expected[i]!) < 0.002), true, `RGB ${actual} vs ${expected}`);
    }
});


gpuTest("A217.ForwardTranslucency.partitionsDielectricEnvironmentEnergy", async ({ device }) => {
    const f0 = ((1.5 - 1) / (1.5 + 1)) ** 2;
    for (const thin of [false, true]) {
        const reflected = await render(device, false, 1, false, { thin, background: 0 });
        const combined = await render(device, false, 1, false, { thin, background: 1 });
        const expected = thin ? 2 * f0 / (1 + f0) : f0;
        console.log(`# A217_FORWARD_ENERGY thin=${thin} R=${reflected} R+T=${combined}`);
        expectEq(reflected.every(value => Math.abs(value - expected) < 0.005), true, `R ${reflected} vs ${expected}`);
        expectEq(combined.every(value => Math.abs(value - 1) < 0.005), true, `R+T ${combined} vs 1`);
    }
    const rough = await render(device, false, 1, false, { thin: true, background: 1, roughness: 0.45 });
    console.log(`# A217_FORWARD_ENERGY roughThin R+T=${rough}`);
    expectEq(rough.every(value => Math.abs(value - 1) < 0.005), true, `rough R+T ${rough} vs 1`);
});


function fresnel(angle: number) {
    const cosIn = Math.cos(angle);
    const cosOut = Math.sqrt(1 - (Math.sin(angle) / 1.5) ** 2);
    const rs = (cosIn - 1.5 * cosOut) / (cosIn + 1.5 * cosOut);
    const rp = (1.5 * cosIn - cosOut) / (1.5 * cosIn + cosOut);
    return (rs * rs + rp * rp) / 2;
}

gpuTest("A217.ForwardTranslucency.thinSheetFresnelAtSixtyDegrees", async ({ device }) => {
    const angle = Math.PI / 3;
    const reflected = await render(device, false, 1, false, { thin: true, background: 0, angle });
    const combined = await render(device, false, 1, false, { thin: true, background: 1, angle });
    const interfaceR = fresnel(angle);
    const expectedR = 2 * interfaceR / (1 + interfaceR);
    console.log(`# A217_FORWARD_THIN_60 R=${reflected} R+T=${combined} expectedR=${expectedR}`);
    expectClose(reflected[0]!, expectedR, 0.005, "thin-sheet reflectance at 60 degrees");
    expectClose(combined[0]! - reflected[0]!, 1 - expectedR, 0.005, "thin-sheet transmittance at 60 degrees");
});

gpuTest("A217.ForwardTranslucency.solidSlabShiftsAndAbsorbsBackground", async ({ device }) => {
    const angle = Math.PI / 4;
    const thickness = 0.9;
    const absorption = 0.7;
    const refractedAngle = Math.asin(Math.sin(angle) / 1.5);
    const opts = { thin: false, angle, thickness, sky: false, background: (x: number) => (x + 0.5) / defaultExtent };
    let expectedU = NaN;
    const clear = await render(device, false, 1, false, opts, scene => {
        const exitX = -thickness * Math.tan(refractedAngle);
        const exitZ = 1 - thickness;
        const matrix = scene.camera.getViewProjMatrix();
        const clip = (row: number) => matrix.get(row, 0) * exitX + matrix.get(row, 2) * exitZ + matrix.get(row, 3);
        expectedU = 0.5 + 0.5 * clip(0) / clip(3);
    });
    const absorbed = await render(device, false, 1, false, { ...opts, absorption });
    const expected = (1 - fresnel(angle)) * expectedU;
    const beer = Math.exp(-absorption * thickness / Math.cos(refractedAngle));
    console.log(`# A217_FORWARD_SLAB clear=${clear} absorbed=${absorbed} expected=${expected} beer=${beer}`);
    expectEq(Math.abs(expectedU - 0.5) > 0.04, true, "the refraction offset is visible in the ramp");
    expectClose(clear[0]!, expected, 0.01, "background lookup follows Snell's law and projection");
    expectClose(absorbed[0]! / clear[0]!, beer, 0.01, "Beer-Lambert attenuation follows the refracted path length");
});

gpuTest("A217.ForwardTranslucency.authoredVolumeSetsRefractionDistance", async ({ device }) => {
    const angle = Math.PI / 4;
    const thickness = 0.9;
    const absorption = 0.7;
    const refractedAngle = Math.asin(Math.sin(angle) / 1.5);
    const opts = { thin: false, angle, thickness: 0.01, authoredThickness: thickness, sky: false,
        background: (x: number) => (x + 0.5) / defaultExtent };
    let expectedU = NaN;
    const clear = await render(device, false, 1, false, opts, scene => {
        const exitX = -thickness * Math.sin(refractedAngle);
        const exitZ = 1 - thickness * Math.cos(refractedAngle);
        const matrix = scene.camera.getViewProjMatrix();
        const clip = (row: number) => matrix.get(row, 0) * exitX + matrix.get(row, 2) * exitZ + matrix.get(row, 3);
        expectedU = 0.5 + 0.5 * clip(0) / clip(3);
    });
    const absorbed = await render(device, false, 1, false, { ...opts, absorption });
    const expected = (1 - fresnel(angle)) * expectedU;
    const beer = Math.exp(-absorption * thickness);
    expectEq(Math.abs(expectedU - 0.5) > 0.04, true, "authored refraction visibly shifts the ramp");
    expectClose(clear[0]!, expected, 0.01, "authored distance replaces the graph slab thickness");
    expectClose(absorbed[0]! / clear[0]!, beer, 0.01, "absorption uses the authored ray length");
});

gpuTest("A217.ForwardTranslucency.scalesTexturedAuthoredVolume", async ({ device }) => {
    const angle = Math.PI / 4;
    const thickness = 0.9;
    const absorption = 0.7;
    const instanceScale = [2, 1, 0.5] as const;
    const opts = {
        thin: false, angle, thickness: 0.01, authoredThickness: thickness, texturedVolume: true, instanceScale,
        sky: false, background: (x: number) => (x + 0.5) / defaultExtent,
    };
    const refractedAngle = Math.asin(Math.sin(angle) / 1.5);
    const sampledThickness = thickness * 192 / 255;
    const deltaX = -sampledThickness * Math.sin(refractedAngle) * instanceScale[0];
    const deltaZ = -sampledThickness * Math.cos(refractedAngle) * instanceScale[2];
    let expectedU = NaN;
    const clear = await render(device, false, 1, false, opts, scene => {
        const matrix = scene.camera.getViewProjMatrix();
        const clip = (row: number) => matrix.get(row, 0) * deltaX + matrix.get(row, 2) * (1 + deltaZ) + matrix.get(row, 3);
        expectedU = 0.5 + 0.5 * clip(0) / clip(3);
    });
    const absorbed = await render(device, false, 1, false, { ...opts, absorption });
    expectClose(clear[0]!, (1 - fresnel(angle)) * expectedU, 0.01, "displacement uses instance scale and the UV1 green sample");
    expectClose(absorbed[0]! / clear[0]!, Math.exp(-absorption * Math.hypot(deltaX, deltaZ)), 0.01,
        "absorption uses the scaled textured displacement");
});

gpuTest("A217.ForwardTranslucency.roughnessSelectsCoarserColorMips", async ({ device }) => {
    // A power-of-two extent gives each stripe equal weight in the box mip chain.
    const opts = { thin: true, sky: false, extent: 32, background: (x: number) => x % 2 };
    const smooth = await render(device, false, 1, false, opts);
    const rough = await render(device, false, 1, false, { ...opts, roughness: 1 });
    const roughWhite = await render(device, false, 1, false, { ...opts, roughness: 1, background: 1 });
    console.log(`# A217_FORWARD_LOD smooth=${smooth} rough=${rough} roughWhite=${roughWhite}`);
    expectEq(roughWhite[0]! > 0.5, true, "rough transmission supplies a lit reference");
    expectClose(smooth[0]!, 0, 0.01, "smooth glass resolves the black stripe");
    expectClose(rough[0]! / roughWhite[0]!, 0.5, 0.08, "rough glass resolves the stripe average from coarser mips");
});

gpuTest("A217.ForwardTranslucency.rejectsDepthThatIncludesTranslucentDraws", async ({ device }) => {
    const scene = new Scene(device, [plane(0, 0)], [{ basic: {} }], []);
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));
    const graph = new RenderGraph(device, "A217 opaque depth contract");
    graph.onResize(8, 8);
    const raster = graph.addPass(createPass(device, "GBufferRaster", {}), "G");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", {}), "T");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    const color = new Texture(device, {
        type: ResourceType.Texture2D, width: 8, height: 8, format: ResourceFormat.RGBA32Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    color.setSubresourceBlob(0, 0, new Float32Array(8 * 8 * 4).fill(0.4));
    graph.setInput("P.color", color);
    graph.markOutput("T.dst");
    graph.setScene(scene);

    function expectRejection() {
        let message = "";
        try {
            graph.execute(device.renderContext);
        } catch (error) {
            message = String(error);
        }
        expectEq(message.includes("opaque-only raster depth"), true, message);
    }
    expectRejection();
    raster.setProperties(new Properties({ transmissionPolicy: "Exclude" }));
    graph.execute(device.renderContext);
    expectClose((await readOutput(device, graph, "T.dst"))[0]!, 0.4, 1e-6, "opaque-only depth composes");
    raster.setProperties(new Properties({ transmissionPolicy: "Include" }));
    expectRejection();
});

gpuTest("A217.ForwardTranslucency.envPrefilterSuppliesDiffuseSHAndGlossyRefraction", async ({ device }) => {
    const size = 32;
    const center = (16 * size + 16) * 4;
    const blendMat: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, thinSurface: true, ior: 1.5, alphaMode: AlphaMode.Opaque, alphaBlend: true },
        basic: {
            baseColor: new float4(0.8, 0.8, 0.8, 0.5), applyBaseColorFactor: true,
            specular: new float4(0, 1, 0, 0),
        },
    };
    const scene = new Scene(device, [plane(0, 0)], [blendMat], []);
    scene.setEnvMap(new EnvMap(device, {
        width: 1, height: 1, data: new Float32Array([0.6, 0.4, 0.2, 1]),
    } as never));
    scene.camera.setPosition(new float3(0, 0, 3));
    scene.camera.setTarget(new float3(0, 0, 0));

    // Unwired SH on ForwardTranslucency must reject at compile() (R7).
    const unwired = new RenderGraph(device, "A357 forward SH unwired");
    unwired.onResize(size, size);
    unwired.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    unwired.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    unwired.addPass(createPass(device, "ForwardTranslucency", { skyLighting: "SH" }), "T");
    unwired.addEdge("P.pyramid", "T.color");
    unwired.addEdge("G.depth", "T.depth");
    const zeroColor = new Texture(device, {
        type: ResourceType.Texture2D, width: size, height: size, format: ResourceFormat.RGBA32Float,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    zeroColor.setSubresourceBlob(0, 0, new Float32Array(size * size * 4));
    unwired.setInput("P.color", zeroColor);
    unwired.markOutput("T.dst");
    unwired.setScene(scene);
    let unwiredErr = "";
    try { unwired.execute(device.renderContext); } catch (e) { unwiredErr = String(e); }
    expectEq(unwiredErr.includes("envIrradianceSH"), true, unwiredErr);

    // Wired EnvPrefilterPass supplies L2 SH diffuse + glossy cubemap to ForwardTranslucency.
    const graph = new RenderGraph(device, "A357 forward SH wired");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 6, sampleCount: 64 }), "Env");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", { requirePrefiltered: true, skyLighting: "SH" }), "T");
    graph.addEdge("Env.envPrefiltered", "T.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "T.envIrradianceSH");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    graph.setInput("P.color", zeroColor);
    graph.markOutput("T.dst");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const out = await readOutput(device, graph, "T.dst");
    expectEq(out[center]! > out[center + 1]! && out[center + 1]! > out[center + 2]! && out[center + 2]! > 0.05, true,
        `EnvSH tints 50%-alpha blend quad: RGB=${Array.from(out.slice(center, center + 3))}`);
});

gpuTest("A217.ForwardTranslucency.hollowSingleSidedShellOverConcaveMirrorPreservesRadiance", async ({ device }) => {
    // Reproduces the IridescenceLamp archetype: a single-sided hollow 2-wall glass shell (ior 1.6, authored thickness 0.005)
    // in front of a double-walled single-sided smooth chrome corner reflector (metallic 1, roughness 0) under a small nearZ.
    const size = 33;
    const center = (16 * size + 16) * 4;
    function quad(verts: [float3, float3, float3, float3], n: float3, materialID: number): SceneMeshDesc {
        return {
            materialID,
            vertices: verts.map((position, i) => ({
                position, normal: n, tangent: new float4(1, 0, 0, 1),
                texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
            })),
            indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        };
    }
    // Three-mirror 90-degree delta chrome chain (M1 -> M2 -> M3 -> +Z sky, 2 secondary bounces),
    // backed 1.5 mm behind M1 by a single-sided back-facing sheet (tests quantized D32Float front-over-back tie-breaking).
    const s2 = Math.SQRT1_2;
    const n1 = new float3(0, s2, s2);
    const n2 = new float3(s2, -s2, 0);
    const n3 = new float3(-s2, 0, s2);
    const m1Verts: [float3, float3, float3, float3] = [
        new float3(-0.3, -0.4, -0.4), new float3(0.3, -0.4, -0.4),
        new float3(0.3, 0.2, -1.0), new float3(-0.3, 0.2, -1.0),
    ];
    const m1Front = quad(m1Verts, n1, 0);
    const m1Back = quad([m1Verts[0], m1Verts[3], m1Verts[2], m1Verts[1]], new float3(0, -s2, -s2), 0);
    const m2Reflect = quad([
        new float3(-0.2 * s2, 0.5 - 0.2 * s2, -0.9), new float3(0.2 * s2, 0.5 + 0.2 * s2, -0.9),
        new float3(0.2 * s2, 0.5 + 0.2 * s2, -0.5), new float3(-0.2 * s2, 0.5 - 0.2 * s2, -0.5),
    ], n2, 0);
    const m3Reflect = quad([
        new float3(0.6 - 0.2 * s2, 0.3, -0.7 - 0.2 * s2), new float3(0.6 + 0.2 * s2, 0.3, -0.7 + 0.2 * s2),
        new float3(0.6 + 0.2 * s2, 0.7, -0.7 + 0.2 * s2), new float3(0.6 - 0.2 * s2, 0.7, -0.7 - 0.2 * s2),
    ], n3, 0);

    // Closed hollow single-sided glass shell: outer front (+Z at z=0.20), inner front (-Z at z=0.195),
    // inner back (+Z at z=0.05), outer back (-Z at z=0.045).
    const gOutFront = quad([new float3(-1, -1, 0.20), new float3(1, -1, 0.20), new float3(1, 1, 0.20), new float3(-1, 1, 0.20)], new float3(0, 0, 1), 1);
    const gInFront = quad([new float3(-1, -1, 0.195), new float3(-1, 1, 0.195), new float3(1, 1, 0.195), new float3(1, -1, 0.195)], new float3(0, 0, -1), 1);
    const gInBack = quad([new float3(-1, -1, 0.05), new float3(1, -1, 0.05), new float3(1, 1, 0.05), new float3(-1, 1, 0.05)], new float3(0, 0, 1), 1);
    const gOutBack = quad([new float3(-1, -1, 0.045), new float3(-1, 1, 0.045), new float3(1, 1, 0.045), new float3(1, -1, 0.045)], new float3(0, 0, -1), 1);

    const chrome: SceneMaterialDesc = {
        header: { materialType: MaterialType.Standard, doubleSided: false, deltaSpecular: true, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(1, 1, 1, 1), applyBaseColorFactor: true, specular: new float4(1, 0, 1, 0) },
    };
    const glass: SceneMaterialDesc = {
        extension: { volumeThickness: { factor: 0.005 } },
        header: { materialType: MaterialType.Standard, thinSurface: false, doubleSided: false, deltaSpecular: true, ior: 1.6, alphaMode: AlphaMode.Opaque },
        basic: { baseColor: new float4(1, 1, 1, 1), applyBaseColorFactor: true, transmission: new float3(1, 1, 1), specularTransmission: 1, specular: new float4(1, 0, 0, 0) },
    };
    const scene = new Scene(device, [m1Back, m1Front, m2Reflect, m3Reflect, gOutBack, gInBack, gInFront, gOutFront], [chrome, glass], []);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
    scene.camera.setPosition(new float3(0, -0.1, 1.0));
    scene.camera.setTarget(new float3(0, -0.1, -0.7));
    scene.camera.setAspectRatio(1);
    scene.camera.setDepthRange(3e-6, 3.0);

    const graph = new RenderGraph(device, "A357 hollow shell mirror");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
    graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 6, sampleCount: 64 }), "Env");
    graph.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, brdf: "Material" }), "S");
    graph.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "L");
    graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
    graph.addPass(createPass(device, "ForwardTranslucency", { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "T");
    for (const id of ["S", "L", "T"]) {
        graph.addEdge("Env.envPrefiltered", `${id}.envPrefiltered`);
        graph.addEdge("Env.envIrradianceSH", `${id}.envIrradianceSH`);
    }
    graph.addEdge("G.vbuffer", "S.vbuffer");
    graph.addEdge("G.viewW", "S.viewW");
    graph.addEdge("S.skyIndirect", "L.skyIndirect");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.viewW", "L.viewW");
    graph.addEdge("L.color", "P.color");
    graph.addEdge("P.pyramid", "T.color");
    graph.addEdge("G.depth", "T.depth");
    graph.addEdge("S.skyIndirect", "T.skyIndirect");
    graph.markOutput("L.color");
    graph.markOutput("T.dst");
    graph.setScene(scene);
    graph.execute(device.renderContext);

    const lit = await readOutput(device, graph, "L.color");
    const out = await readOutput(device, graph, "T.dst");
    console.log(`# A357_HOLLOW_MIRROR L=${Array.from(lit.slice(center, center + 3))} T=${Array.from(out.slice(center, center + 3))}`);
    // m3's +Z exit ray crosses 4 normal-incidence f16(ior=1.6) = 1638/1024 glass interfaces.
    const ior16 = 1638 / 1024;
    const expectedMirrorExit = (1 - ((ior16 - 1) / (ior16 + 1)) ** 2) ** 4;
    expectClose(lit[center]!, expectedMirrorExit, 1e-4, "3-bounce delta chrome corner preserves 4-interface shell Fresnel transmittance");
    expectEq(out[center]! > 0.80, true, `ForwardTranslucency preserves bright mirror base through hollow shell (got ${out[center]})`);
});

gpuTest("A217.ForwardTranslucency.deltaMirrorContinuationRespectsA387ThresholdAndBlendTransmittance", async ({ device }) => {
    // A357 boundary controls:
    // 1. Continuation uses A387's kDeltaGGXAlpha = 1e-4 (roughness < 0.01): roughness 1310/131072 continues, 0.01 and 0.04 stop.
    // 2. Continuation preserves covered-ray transmittance via skyPathTransmittance across BLEND opacity and dielectric tint/Fresnel,
    //    both on the final sky segment (m3 -> +Z) and on an intermediate mirror-to-mirror segment (m2 -> m3).
    const size = 33;
    const center = (16 * size + 16) * 4;
    const s2 = Math.SQRT1_2;
    const quad = (verts: [float3, float3, float3, float3], n: float3, materialID: number): SceneMeshDesc => ({
        materialID,
        vertices: verts.map((position, i) => ({
            position,
            normal: n,
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    const m1 = quad([
        new float3(-0.3, -0.4, -0.4), new float3(0.3, -0.4, -0.4),
        new float3(0.3, 0.2, -1.0), new float3(-0.3, 0.2, -1.0),
    ], new float3(0, s2, s2), 0);
    const m2 = quad([
        new float3(-0.2 * s2, 0.5 - 0.2 * s2, -0.9), new float3(0.2 * s2, 0.5 + 0.2 * s2, -0.9),
        new float3(0.2 * s2, 0.5 + 0.2 * s2, -0.5), new float3(-0.2 * s2, 0.5 - 0.2 * s2, -0.5),
    ], new float3(s2, -s2, 0), 0);
    // m3 is bounce 2u inside traceDeltaSpecularContinuation (materialID 1 exercises kContinuationDeltaGGXAlpha = 1e-4 directly).
    const m3 = quad([
        new float3(0.6 - 0.2 * s2, 0.3, -0.7 - 0.2 * s2), new float3(0.6 + 0.2 * s2, 0.3, -0.7 + 0.2 * s2),
        new float3(0.6 + 0.2 * s2, 0.7, -0.7 + 0.2 * s2), new float3(0.6 - 0.2 * s2, 0.7, -0.7 - 0.2 * s2),
    ], new float3(-s2, 0, s2), 1);
    // Optional 4th delta mirror m4 at z=0.2 (bounce 3u inside traceDeltaSpecularContinuation), reflecting +Z -> +Y sky behind exitCap.
    const m4 = quad([
        new float3(0.8, 0.5 - 0.2 * s2, 0.2 - 0.2 * s2), new float3(0.4, 0.5 - 0.2 * s2, 0.2 - 0.2 * s2),
        new float3(0.4, 0.5 + 0.2 * s2, 0.2 + 0.2 * s2), new float3(0.8, 0.5 + 0.2 * s2, 0.2 + 0.2 * s2),
    ], new float3(0, s2, -s2), 0);
    // Off-axis cap on m3 -> +Z ray at (0.6, 0.5, 0.0); never intersects camera ray at (0, -0.1, z).
    const exitCap = quad([
        new float3(0.3, 0.2, 0.0), new float3(0.9, 0.2, 0.0),
        new float3(0.9, 0.8, 0.0), new float3(0.3, 0.8, 0.0),
    ], new float3(0, 0, 1), 2);

    const makeMetal = (roughness: number): SceneMaterialDesc => ({
        header: {
            materialType: MaterialType.Standard,
            doubleSided: false,
            deltaSpecular: roughness * roughness < 1e-4,
            alphaMode: AlphaMode.Opaque,
        },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            applyBaseColorFactor: true,
            // MetalRough: g = roughness, b = metallic = 1, usesMetalRoughFactors via specular(1, roughness, 1, 0).
            specular: new float4(1, roughness, 1, 0),
        },
    });

    const measure = async (
        m3Roughness: number,
        blockerKind: "none" | "exitBlend1" | "exitBlendHalf" | "exitTintedGlass" | "midBlend1" | "midBlendHalf",
    ): Promise<[number, number, number]> => {
        const mats: SceneMaterialDesc[] = [makeMetal(0), makeMetal(m3Roughness)];
        const meshes: SceneMeshDesc[] = [m1, m2, m3];
        if (blockerKind === "exitBlend1" || blockerKind === "midBlend1") {
            mats.push({
                header: { materialType: MaterialType.Standard, doubleSided: true, alphaMode: AlphaMode.Opaque, alphaBlend: true },
                basic: { baseColor: new float4(0, 0, 0, 1), applyBaseColorFactor: true, specular: new float4(1, 0.5, 0, 0) },
            });
            meshes.push(exitCap);
            if (blockerKind === "midBlend1") meshes.push(m4);
        } else if (blockerKind === "exitBlendHalf" || blockerKind === "midBlendHalf") {
            mats.push({
                header: { materialType: MaterialType.Standard, doubleSided: true, alphaMode: AlphaMode.Opaque, alphaBlend: true },
                basic: { baseColor: new float4(0, 0, 0, 0.5), applyBaseColorFactor: true, specular: new float4(1, 0.5, 0, 0) },
            });
            meshes.push(exitCap);
            if (blockerKind === "midBlendHalf") meshes.push(m4);
        } else if (blockerKind === "exitTintedGlass") {
            mats.push({
                header: { materialType: MaterialType.Standard, thinSurface: false, doubleSided: true, deltaSpecular: true, ior: 1.5, alphaMode: AlphaMode.Opaque },
                basic: {
                    baseColor: new float4(1, 1, 1, 1),
                    applyBaseColorFactor: true,
                    transmission: new float3(0.25, 0.5, 0.75),
                    specularTransmission: 0.75,
                    specular: new float4(1, 0, 0, 0),
                },
            });
            meshes.push(exitCap);
        }

        const scene = new Scene(device, meshes, mats, []);
        scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        scene.camera.setPosition(new float3(0, -0.1, 1.0));
        scene.camera.setTarget(new float3(0, -0.1, -0.7));
        scene.camera.setFocalLength(60);
        scene.camera.setAspectRatio(1);
        scene.camera.setDepthRange(0.01, 3.0);

        const graph = new RenderGraph(device, `A357 delta boundary ${m3Roughness} ${blockerKind}`);
        graph.onResize(size, size);
        graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
        graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 32, mipLevels: 6, sampleCount: 64 }), "Env");
        graph.addPass(createPass(device, "SkyVisibility", { requirePrefiltered: true, brdf: "Material" }), "S");
        graph.addPass(createPass(device, "DeferredLighting", { requirePrefiltered: true, shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "L");
        for (const id of ["S", "L"]) {
            graph.addEdge("Env.envPrefiltered", `${id}.envPrefiltered`);
            graph.addEdge("Env.envIrradianceSH", `${id}.envIrradianceSH`);
        }
        graph.addEdge("G.vbuffer", "S.vbuffer");
        graph.addEdge("G.viewW", "S.viewW");
        graph.addEdge("S.skyIndirect", "L.skyIndirect");
        graph.addEdge("G.vbuffer", "L.vbuffer");
        graph.addEdge("G.viewW", "L.viewW");
        graph.markOutput("L.color");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const lit = await readOutput(device, graph, "L.color");
        return [lit[center]!, lit[center + 1]!, lit[center + 2]!];
    };

    // Adjacent f16 roughness values straddling sqrt(kDeltaGGXAlpha) = 0.01:
    // 1310 / 131072 = 0.0099945068359375 (alpha = 9.989e-5 < 1e-4) vs f16(0.01) = 1311 / 131072 (alpha = 1.0004e-4 >= 1e-4).
    const rBelow = await measure(1310 / 131072, "none");
    const r010 = await measure(0.01, "none");
    const r040 = await measure(0.04, "none");
    const exitBlack = await measure(0, "exitBlend1");
    const exitHalf = await measure(0, "exitBlendHalf");
    const exitGlass = await measure(0, "exitTintedGlass");
    const midBlack = await measure(0, "midBlend1");
    const midHalf = await measure(0, "midBlendHalf");

    console.log(
        `# A357_DELTA_BOUNDARY rBelow=${rBelow[0]} r010=${r010[0]} r040=${r040[0]} ` +
        `exitBlack=${exitBlack[0]} exitHalf=${exitHalf[0]} exitGlass=${exitGlass.join(",")} ` +
        `midBlack=${midBlack[0]} midHalf=${midHalf[0]}`,
    );
    expectClose(rBelow[0], 1.0, 1e-4, "roughness 1310/131072 (adjacent f16 below 0.01, alpha < 1e-4) continues as singular delta mirror");
    expectClose(r010[0], 0.0, 1e-5, "roughness 0.01 (f16 1311/131072, alpha >= kDeltaGGXAlpha) stops at A387 delta boundary");
    expectClose(r040[0], 0.0, 1e-5, "roughness 0.04 (alpha 1.6e-3 >= 1e-4) continuous lobe does not become a perfect mirror");
    expectClose(exitBlack[0], 0.0, 1e-6, "fully covering black BLEND layer (alpha=1) blocks deeper-bounce sky completely");
    expectClose(exitHalf[0], 0.5, 1e-4, "alpha=0.5 BLEND layer attenuates deeper-bounce sky by (1 - alpha)");
    // ior=1.5 normal incidence Fresnel F = ((1 - 1.5)/(1 + 1.5))^2 = 0.04 => 1 - F = 0.96; weight = 0.75 * 0.96 = 0.72.
    expectClose(exitGlass[0], 0.72 * 0.25, 1e-4, "tinted dielectric exit layer R transmittance");
    expectClose(exitGlass[1], 0.72 * 0.5, 1e-4, "tinted dielectric exit layer G transmittance");
    expectClose(exitGlass[2], 0.72 * 0.75, 1e-4, "tinted dielectric exit layer B transmittance");
    expectClose(midBlack[0], 0.0, 1e-6, "intermediate black BLEND layer (alpha=1) blocks mirror-to-mirror continuation");
    expectClose(midHalf[0], 0.5, 1e-4, "intermediate alpha=0.5 BLEND layer attenuates mirror-to-mirror continuation");
});

gpuTest("A217.ForwardTranslucency.producerOnlyEnvDispersiveOffscreenTransmissionUsesPrefilteredCube", async ({ device }) => {
    // Regression for A357 + A408 integration: when ForwardTranslucency has a wired EnvPrefilterPass
    // (FORWARD_HAS_ENV = 1, ENV_PREFILTERED_INPUT = 1) and NO Scene.envMap (or a conflicting Scene.envMap),
    // offscreen dispersive RGB rays inside evalForwardTransmission must sample sampleSkyGlossy(dirC, ...)
    // rather than gScene.envMap.eval(dirC, ...).
    const size = 33;
    const center = (16 * size + 16) * 4;
    const tilt = 0.75;
    const tiltedN = new float3(Math.sin(tilt), 0, Math.cos(tilt));
    const prismQuad: SceneMeshDesc = {
        materialID: 0,
        vertices: [
            new float3(-2, -2, 1), new float3(2, -2, 1),
            new float3(2, 2, 1), new float3(-2, 2, 1),
        ].map((position, i) => ({
            position,
            normal: tiltedN,
            tangent: new float4(Math.cos(tilt), 0, -Math.sin(tilt), 1),
            texCrd: new float2(i === 1 || i === 2 ? 1 : 0, i >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    };

    // On-screen opaque pyramid is bright pure green [0, 9, 0]; any ray staying on screen would leak G = 9.
    // With camera at (0, 0, 2), focalLength 50, authoredThickness 10.0, and tiltedN = (sin 0.75, 0, cos 0.75),
    // ior = 1.5 +/- 0.10 refracts center rays to dirC ~ (-0.239..-0.349, 0, -0.971..-0.937), exiting at
    // x ~ -2.39..-3.49 (outside frustum half-width ~ 2.57 at z ~ -8.7, or even further at focalLength 60 -> half-width 2.14).
    const onScreenGreen = new Float32Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
        onScreenGreen[i * 4 + 1] = 9.0;
        onScreenGreen[i * 4 + 3] = 1.0;
    }
    const greenOpaqueTex = new Texture(device, {
        type: ResourceType.Texture2D,
        format: ResourceFormat.RGBA32Float,
        width: size,
        height: size,
        mipLevels: 1,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    greenOpaqueTex.setSubresourceBlob(0, 0, onScreenGreen);

    // 256x128 RGBA8Unorm lat-long texture fed to EnvMapPass(intensity=4) -> EnvPrefilterPass (zero green everywhere).
    // At ior=1.5, disp=10 (iorRgb = [1.375, 1.5, 1.625]): u_R * 256 ~ 119.0, u_G * 256 ~ 115.6, u_B * 256 ~ 112.5.
    // Putting [255, 0, 255] on x >= 118 and [64, 0, 192] on x < 118 makes R hit the [4.0, 0, 4.0] half while B hits [1.0, 0, 3.0],
    // whereas disp=0 (x ~ 115.6, >2 texels below x=118) puts both R and B cleanly on the [1.0, 0, 3.0] half.
    const envW = 256, envH = 128;
    const splitBytes = new Uint8Array(envW * envH * 4);
    for (let y = 0; y < envH; y++) {
        for (let x = 0; x < envW; x++) {
            const o = (y * envW + x) * 4;
            splitBytes[o] = x >= 118 ? 255 : 64;
            splitBytes[o + 1] = 0;
            splitBytes[o + 2] = x >= 118 ? 255 : 192;
            splitBytes[o + 3] = 255;
        }
    }
    const producerEnvIn = new Texture(device, {
        type: ResourceType.Texture2D,
        format: ResourceFormat.RGBA8Unorm,
        width: envW,
        height: envH,
        mipLevels: 1,
        bindFlags: ResourceBindFlags.ShaderResource,
    });
    producerEnvIn.setSubresourceBlob(0, 0, splitBytes);

    const runCase = async (opts: {
        dispersion: number;
        wireProducerInput: boolean;
        conflictingGreenSceneEnv: boolean;
    }): Promise<[number, number, number]> => {
        const glass: SceneMaterialDesc = {
            extension: {
                volumeThickness: { factor: 10.0 },
                ...(opts.dispersion > 0 ? { dispersion: opts.dispersion } : {}),
            },
            header: {
                materialType: MaterialType.Standard,
                thinSurface: false,
                doubleSided: true,
                ior: 1.5,
                alphaMode: AlphaMode.Opaque,
            },
            basic: {
                baseColor: new float4(1, 1, 1, 1),
                applyBaseColorFactor: true,
                transmission: new float3(1, 1, 1),
                specularTransmission: 1.0,
                specular: new float4(0, 0, 0, 0),
            },
        };
        const scene = new Scene(device, [prismQuad], [glass], []);
        if (opts.conflictingGreenSceneEnv) {
            scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 50, 0, 1]) } as never));
        }
        scene.camera.setPosition(new float3(0, 0, 2));
        scene.camera.setTarget(new float3(0, 0, 0));
        scene.camera.setFocalLength(60);
        scene.camera.setAspectRatio(1);

        const graph = new RenderGraph(device, "A357 producer-only dispersive offscreen env");
        graph.onResize(size, size);
        graph.addPass(createPass(device, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" }), "G");
        graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 64 }), "Env");
        if (opts.wireProducerInput) {
            graph.addPass(createPass(device, "EnvMapPass", { intensity: 4.0, envWidth: 256 }), "Sky");
            graph.setInput("Sky.envIn", producerEnvIn);
            graph.addEdge("Sky.env", "Env.envMap");
        }
        graph.addPass(createPass(device, "SceneColorPyramid", {}), "P");
        graph.addPass(createPass(device, "ForwardTranslucency", { requirePrefiltered: true, skyLighting: "Off", shadowMode: "None" }), "T");
        graph.addEdge("Env.envPrefiltered", "T.envPrefiltered");
        graph.addEdge("Env.envIrradianceSH", "T.envIrradianceSH");
        graph.addEdge("P.pyramid", "T.color");
        graph.addEdge("G.depth", "T.depth");
        graph.setInput("P.color", greenOpaqueTex);
        graph.markOutput("T.dst");
        graph.setScene(scene);
        graph.execute(device.renderContext);
        const out = await readOutput(device, graph, "T.dst");
        return [out[center]!, out[center + 1]!, out[center + 2]!];
    };

    const dispProducerOnly = await runCase({ dispersion: 10.0, wireProducerInput: true, conflictingGreenSceneEnv: false });
    const dispConflictingScene = await runCase({ dispersion: 10.0, wireProducerInput: true, conflictingGreenSceneEnv: true });
    const noDispProducerOnly = await runCase({ dispersion: 0.0, wireProducerInput: true, conflictingGreenSceneEnv: false });
    const emptyPrefilterOnly = await runCase({ dispersion: 10.0, wireProducerInput: false, conflictingGreenSceneEnv: false });

    console.log(
        `# A357_DISP_PRODUCER_ENV disp=${dispProducerOnly.join(",")} conflict=${dispConflictingScene.join(",")} ` +
        `noDisp=${noDispProducerOnly.join(",")} empty=${emptyPrefilterOnly.join(",")}`,
    );
    // 1. All 3 channels leave the [0, 9, 0] green screen and ignore the [0, 50, 0] conflicting Scene.envMap (G === 0).
    expectClose(dispProducerOnly[1], 0.0, 1e-5, "producer-only dispersive offscreen ray leaves green screen (G=0)");
    expectClose(dispConflictingScene[0], dispProducerOnly[0], 1e-5, "conflicting Scene.envMap does not alter dispersed R");
    expectClose(dispConflictingScene[1], 0.0, 1e-5, "conflicting green Scene.envMap does not leak into dispersed G");
    expectClose(dispConflictingScene[2], dispProducerOnly[2], 1e-5, "conflicting Scene.envMap does not alter dispersed B");
    // 2. Dispersion splits R onto the bright [4.0, 0, 4.0] lobe while B and non-dispersive R stay on the [1.0, 0, 3.0] lobe.
    expectEq(dispProducerOnly[0] > 3.2 && noDispProducerOnly[0] < 1.2, true,
        `dispersed offscreen R samples bright producer sky lobe (${dispProducerOnly[0]} vs non-dispersive ${noDispProducerOnly[0]})`);
    expectEq(dispProducerOnly[2] > 2.4 && dispProducerOnly[2] < 3.1, true,
        `dispersed offscreen B samples lower-angle producer sky lobe (${dispProducerOnly[2]})`);
    // 3. Just a wired EnvPrefilterPass with null Scene.envMap reads the cleared zero cubemap cleanly without NaN or green leak.
    expectClose(emptyPrefilterOnly[0], 0.0, 1e-6, "wired empty EnvPrefilterPass with null Scene.envMap yields 0 R");
    expectClose(emptyPrefilterOnly[1], 0.0, 1e-6, "wired empty EnvPrefilterPass with null Scene.envMap yields 0 G");
    expectClose(emptyPrefilterOnly[2], 0.0, 1e-6, "wired empty EnvPrefilterPass with null Scene.envMap yields 0 B");
});
