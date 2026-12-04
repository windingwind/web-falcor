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
