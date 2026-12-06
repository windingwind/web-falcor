/**
 * Architecture conformance GPU suite (ARCH_CONFORMANCE_AUDIT.md §4, A96):
 *  1. ArchConformance.propertySetEquivalenceAndRoundTrip — live setProperties() and exportScript()/re-import
 *     produce pixel-identical renders to constructing passes with non-default properties (catches V3 / R3).
 *  2. ArchConformance.nonDeadProperties — declared lighting/glass properties visibly affect rendered pixels on
 *     a synthetic env-map + roof-occluded + glass scene (catches V2 / R3).
 *  3. ArchConformance.noHiddenGlassDoubleComposite — adding an explicit GlassRefraction node after default
 *     DeferredLighting must not double-composite, and DeferredLighting.color must agree with diffuse + specular
 *     on direct-only renders (catches V1 / R1, R2, R6).
 *  4. ArchConformance.graphRewiringAndStateIsolation — DeferredLighting and StyleShade sharing one vbuffer in
 *     a single graph produce identical pixels to running in separate graphs (catches R2, R6).
 */

import {
    EnvMap,
    LightType,
    MaterialType,
    Properties,
    RenderGraph,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    initScripting,
    runGraphScript,
    type Device,
    type PropertyValue,
    type Texture,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";

const kSize = 64;

type Vec3 = [number, number, number];

function quad(corners: Vec3[], materialID: number, normal: Vec3 = [0, 1, 0]) {
    const uv = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((corner, i) => ({
            position: new float3(...corner),
            normal: new float3(...normal),
            tangent: new float4(1, 0, 0, 1),
            texCrd: uv[i]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

function horizontalQuad(y: number, halfX: number, halfZ: number, materialID: number, normal: Vec3 = [0, 1, 0], zOffset = 0) {
    return quad(
        [
            [-halfX, y, halfZ + zOffset],
            [halfX, y, halfZ + zOffset],
            [halfX, y, -halfZ + zOffset],
            [-halfX, y, -halfZ + zOffset],
        ],
        materialID,
        normal,
    );
}

/** Constant bright sky EnvMap so env lighting and env-specular occlusion are clearly measurable. */
function makeConstantEnvMap(device: Device, rgb: Vec3): EnvMap {
    const width = 16;
    const height = 8;
    const data = new Float32Array(width * height * 4);
    for (let i = 0; i < width * height; i++) {
        data[i * 4] = rgb[0];
        data[i * 4 + 1] = rgb[1];
        data[i * 4 + 2] = rgb[2];
        data[i * 4 + 3] = 1;
    }
    return new EnvMap(device, { width, height, data } as ConstructorParameters<typeof EnvMap>[1]);
}

/**
 * Synthetic scene with:
 *  - glossy floor at y = 0 (roughness 0.5, metallic 0.0, mid-grey albedo)
 *  - opaque roof at y = 1.6 covering the floor (occludes mirror reflections & sky rays!)
 *  - optional transmissive glass sheet at y = 0.35 in the center (for V1 / V2 glass checks)
 *  - one directional sun light + bright constant sky EnvMap
 */
function buildConformanceScene(device: Device, withGlass: boolean): Scene {
    const materials: Record<string, unknown>[] = [
        {
            name: "glossy_floor",
            header: { materialType: MaterialType.Standard },
            basic: {
                baseColor: new float4(0.55, 0.5, 0.45, 1),
                specular: new float4(0, 0.5, 0, 0),
            },
        },
        {
            name: "dark_roof",
            header: { materialType: MaterialType.Standard, doubleSided: true },
            basic: {
                baseColor: new float4(0.05, 0.05, 0.05, 1),
                specular: new float4(0, 0.9, 0, 0),
            },
        },
    ];
    const meshes = [
        horizontalQuad(0, 4, 4, 0, [0, 1, 0]),
        horizontalQuad(1.6, 3.5, 3.5, 1, [0, -1, 0]),
    ];
    if (withGlass) {
        materials.push({
            name: "clear_glass",
            header: { materialType: MaterialType.Standard, ior: 1.5, doubleSided: true },
            basic: {
                baseColor: new float4(0.95, 0.98, 1.0, 1),
                specular: new float4(0, 0.02, 0, 0),
                specularTransmission: 1.0,
                transmission: new float3(1, 1, 1),
                volumeAbsorption: new float3(0, 0, 0),
            },
        });
        meshes.push(horizontalQuad(0.35, 1.2, 1.2, 2, [0, 1, 0]));
    }
    const lights = [
        {
            type: LightType.Directional,
            dirW: new float3(-0.3, -0.8, -0.5),
            intensity: new float3(3.0, 2.8, 2.5),
        },
    ];
    const scene = new Scene(device, meshes, materials as never, lights);
    scene.setEnvMap(makeConstantEnvMap(device, [2.0, 2.5, 3.5]));
    scene.camera.setPosition(new float3(0, 1.1, 2.2));
    scene.camera.setTarget(new float3(0, 0.1, -0.2));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    return scene;
}

async function renderGraphOutput(device: Device, graph: RenderGraph, scene: Scene, outputName: string): Promise<Float32Array> {
    graph.onResize(kSize, kSize);
    graph.setScene(scene);
    graph.execute(device.renderContext);
    const tex = graph.getOutput(outputName) as Texture;
    return read(device, tex);
}

function maxPixelDiff(a: Float32Array, b: Float32Array): number {
    let max = 0;
    for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i]! - b[i]!);
        if (d > max) max = d;
    }
    return max;
}

gpuTest("ArchConformance.propertySetEquivalenceAndRoundTrip", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const scene = buildConformanceScene(device, false);

    const cases: {
        passType: string;
        output: string;
        edges: [string, string][];
        nonDefault: Record<string, PropertyValue>;
    }[] = [
        {
            passType: "DeferredLighting",
            output: "color",
            edges: [["GB.vbuffer", "P.vbuffer"]],
            nonDefault: {
                brdf: "LambertGGX",
                shadowMode: "None",
                skyLighting: "SkyVisibility",
                analyticLights: true,
                envSpecularOcclusion: "Off",
            },
        },
        {
            passType: "StyleShade",
            output: "color",
            edges: [["GB.vbuffer", "P.vbuffer"]],
            nonDefault: {
                diffuseModel: "wrap",
                wrap: 0.4,
                specModel: "blinn",
                shininess: 24,
                hemiMix: 0.5,
                styleMix: 0.9,
            },
        },
        {
            passType: "PhysicalSky",
            output: "dst",
            edges: [["GB.posW", "P.posW"]],
            nonDefault: {
                sunDir: [0.2, 0.7, 0.5],
                turbidity: 4.5,
                skyScale: 0.08,
                sunSource: "sceneSun",
            },
        },
        {
            passType: "SkyVisibility",
            output: "skyIndirect",
            edges: [["GB.vbuffer", "P.vbuffer"]],
            nonDefault: {
                gridSize: 2,
                brdf: "Material",
                analyticLights: false,
            },
        },
    ];

    for (const c of cases) {
        const makeGraph = (useSetter: boolean): RenderGraph => {
            const g = new RenderGraph(device, `arch_${c.passType}_${useSetter ? "set" : "ctor"}`);
            g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
            const pass = createPass(device, c.passType, useSetter ? new Properties() : new Properties(c.nonDefault));
            if (useSetter) pass.setProperties(new Properties(c.nonDefault));
            g.addPass(pass, "P");
            if (c.passType === "DeferredLighting") {
                g.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX" }), "Sky");
                g.addEdge("GB.vbuffer", "Sky.vbuffer");
                g.addEdge("Sky.skyIndirect", "P.skyIndirect");
            }
            for (const [src, dst] of c.edges) g.addEdge(src, dst);
            g.markOutput(`P.${c.output}`);
            return g;
        };

        const gCtor = makeGraph(false);
        const gSetter = makeGraph(true);
        const pixelsCtor = await renderGraphOutput(device, gCtor, scene, `P.${c.output}`);
        const pixelsSetter = await renderGraphOutput(device, gSetter, scene, `P.${c.output}`);
        expectEq(bitwiseEqual(pixelsCtor, pixelsSetter), true, `${c.passType}: ctor vs setProperties pixel identity`);

        // Export -> re-import round-trip must produce pixel-identical output.
        const script = gCtor.exportScript();
        const [gReimported] = await runGraphScript(device, script);
        const pixelsRoundTrip = await renderGraphOutput(device, gReimported!, scene, `P.${c.output}`);
        expectEq(bitwiseEqual(pixelsCtor, pixelsRoundTrip), true, `${c.passType}: exportScript/re-import pixel identity`);
    }
});

gpuTest("ArchConformance.nonDeadProperties", async ({ device }) => {
    const scene = buildConformanceScene(device, true);

    const runDL = async (props: Record<string, PropertyValue>): Promise<Float32Array> => {
        const g = new RenderGraph(device, "arch_nondead_dl");
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "DeferredLighting", new Properties(props)), "DL");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.markOutput("DL.color");
        return renderGraphOutput(device, g, scene, "DL.color");
    };

    // 1. DeferredLighting.skySpecularSamples (A196 Option-B: replaces canonicalized split-sum envSpecularOcclusionMaxRoughness)
    const samplesLow = await runDL({
        shadowMode: "None",
        skySpecularSamples: 4,
        skySpecularSeed: 0,
    });
    const samplesHigh = await runDL({
        shadowMode: "None",
        skySpecularSamples: 256,
        skySpecularSeed: 0,
    });
    console.error(
        `# A196 Option-B ArchConformance.nonDeadProperties: replaced canonicalized split-sum envSpecularOcclusionMaxRoughness/Fade with live direct-VNDF skySpecularSamples/Seed (samplesDiff=${maxPixelDiff(samplesLow, samplesHigh).toFixed(6)})`,
    );
    expectEq(
        maxPixelDiff(samplesLow, samplesHigh) > 1e-4,
        true,
        `DeferredLighting.skySpecularSamples must affect pixels (diff=${maxPixelDiff(samplesLow, samplesHigh)})`,
    );

    // 2. DeferredLighting.skySpecularSeed (A196 Option-B: replaces canonicalized split-sum envSpecularOcclusionFade)
    const seedA = await runDL({
        shadowMode: "None",
        skySpecularSamples: 4,
        skySpecularSeed: 0,
    });
    const seedB = await runDL({
        shadowMode: "None",
        skySpecularSamples: 4,
        skySpecularSeed: 1,
    });
    expectEq(
        maxPixelDiff(seedA, seedB) > 1e-4,
        true,
        `DeferredLighting.skySpecularSeed must affect pixels (diff=${maxPixelDiff(seedA, seedB)})`,
    );

    // 3. GlassRefraction.skyVisibility (glass over roof-occluded floor)
    const runGlass = async (skyVisibility: boolean): Promise<Float32Array> => {
        const g = new RenderGraph(device, "arch_nondead_glass");
        g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
        g.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None" })), "DL");
        g.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
        g.addEdge("GB.vbuffer", "Sky.vbuffer");
        g.addEdge("Sky.skyIndirect", "DL.skyIndirect");
        g.addPass(createPass(device, "GlassRefraction", new Properties({ skyVisibility })), "GR");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.vbuffer", "GR.vbuffer");
        g.addEdge("DL.color", "GR.color");
        g.markOutput("GR.dst");
        return renderGraphOutput(device, g, scene, "GR.dst");
    };
    const skyVisOn = await runGlass(true);
    const skyVisOff = await runGlass(false);
    expectEq(
        maxPixelDiff(skyVisOn, skyVisOff) > 1e-4,
        true,
        `GlassRefraction.skyVisibility must affect pixels (diff=${maxPixelDiff(skyVisOn, skyVisOff)})`,
    );
});

gpuTest("ArchConformance.noHiddenGlassDoubleComposite", async ({ device }) => {
    const scene = buildConformanceScene(device, true);

    // DeferredLighting must not run hidden glass transmission internally (V1): adding an explicit GlassRefraction
    // node after DeferredLighting must visibly change the glass region, and passing removed `transmission` must throw.
    let threwRemoved = false;
    try {
        createPass(device, "DeferredLighting", new Properties({ shadowMode: "None", transmission: "Off" }));
    } catch (e) {
        threwRemoved = /removed property/i.test(String(e));
    }
    expectEq(threwRemoved, true, "DeferredLighting must reject removed 'transmission' property");

    const gDlOnly = new RenderGraph(device, "arch_dl_only");
    gDlOnly.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gDlOnly.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None" })), "DL");
    gDlOnly.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
    gDlOnly.addEdge("GB.vbuffer", "Sky.vbuffer");
    gDlOnly.addEdge("Sky.skyIndirect", "DL.skyIndirect");
    gDlOnly.addEdge("GB.vbuffer", "DL.vbuffer");
    gDlOnly.markOutput("DL.color");
    const dlOnly = await renderGraphOutput(device, gDlOnly, scene, "DL.color");

    const gWithGlass = new RenderGraph(device, "arch_glass_explicit");
    gWithGlass.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gWithGlass.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None" })), "DL");
    gWithGlass.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
    gWithGlass.addEdge("GB.vbuffer", "Sky.vbuffer");
    gWithGlass.addEdge("Sky.skyIndirect", "DL.skyIndirect");
    gWithGlass.addPass(createPass(device, "GlassRefraction", new Properties()), "GR");
    gWithGlass.addEdge("GB.vbuffer", "DL.vbuffer");
    gWithGlass.addEdge("GB.vbuffer", "GR.vbuffer");
    gWithGlass.addEdge("DL.color", "GR.color");
    gWithGlass.markOutput("GR.dst");
    const withGlass = await renderGraphOutput(device, gWithGlass, scene, "GR.dst");

    expectEq(
        maxPixelDiff(dlOnly, withGlass) > 1e-3,
        true,
        `Explicit GlassRefraction must composite glass rather than DeferredLighting doing it internally (diff=${maxPixelDiff(dlOnly, withGlass)})`,
    );

    // On direct-only renders (no env, no emissive, no background), DeferredLighting.color must match diffuse + specular.
    const g = new RenderGraph(device, "arch_dl_outputs");
    g.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    g.addPass(
        createPass(
            device,
            "DeferredLighting",
            new Properties({
                brdf: "LambertGGX",
                shadowMode: "None",
                envLighting: false,
                emissive: false,
                envBackground: false,
            }),
        ),
        "DL",
    );
    g.addEdge("GB.vbuffer", "DL.vbuffer");
    g.markOutput("DL.color");
    g.markOutput("DL.diffuse");
    g.markOutput("DL.specular");
    g.onResize(kSize, kSize);
    g.setScene(scene);
    g.execute(device.renderContext);
    const color = await read(device, g.getOutput("DL.color") as Texture);
    const diffuse = await read(device, g.getOutput("DL.diffuse") as Texture);
    const specular = await read(device, g.getOutput("DL.specular") as Texture);
    let maxMismatch = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        for (let c = 0; c < 3; c++) {
            const idx = i * 4 + c;
            const mismatch = Math.abs(color[idx]! - (diffuse[idx]! + specular[idx]!));
            if (mismatch > maxMismatch) maxMismatch = mismatch;
        }
    }
    expectEq(maxMismatch < 1e-4, true, `DeferredLighting.color must equal diffuse + specular (maxMismatch=${maxMismatch})`);
});

gpuTest("ArchConformance.graphRewiringAndStateIsolation", async ({ device }) => {
    const scene = buildConformanceScene(device, false);

    // Combined graph: DeferredLighting and StyleShade share the same GBufferRaster.vbuffer.
    const gCombined = new RenderGraph(device, "arch_combined");
    gCombined.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gCombined.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None" })), "DL");
    gCombined.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
    gCombined.addEdge("GB.vbuffer", "Sky.vbuffer");
    gCombined.addEdge("Sky.skyIndirect", "DL.skyIndirect");
    gCombined.addPass(createPass(device, "StyleShade", new Properties({ diffuseModel: "wrap", wrap: 0.4 })), "SS");
    gCombined.addEdge("GB.vbuffer", "DL.vbuffer");
    gCombined.addEdge("GB.vbuffer", "SS.vbuffer");
    gCombined.markOutput("DL.color");
    gCombined.markOutput("SS.color");
    gCombined.onResize(kSize, kSize);
    gCombined.setScene(scene);
    gCombined.execute(device.renderContext);
    const combinedDL = await read(device, gCombined.getOutput("DL.color") as Texture);
    const combinedSS = await read(device, gCombined.getOutput("SS.color") as Texture);

    // Separate graphs: each pass runs alone.
    const gSoloDL = new RenderGraph(device, "arch_solo_dl");
    gSoloDL.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gSoloDL.addPass(createPass(device, "DeferredLighting", new Properties({ shadowMode: "None" })), "DL");
    gSoloDL.addPass(createPass(device, "SkyVisibility", { brdf: "Material" }), "Sky");
    gSoloDL.addEdge("GB.vbuffer", "Sky.vbuffer");
    gSoloDL.addEdge("Sky.skyIndirect", "DL.skyIndirect");
    gSoloDL.addEdge("GB.vbuffer", "DL.vbuffer");
    gSoloDL.markOutput("DL.color");
    const soloDL = await renderGraphOutput(device, gSoloDL, scene, "DL.color");

    const gSoloSS = new RenderGraph(device, "arch_solo_ss");
    gSoloSS.addPass(createPass(device, "GBufferRaster", new Properties()), "GB");
    gSoloSS.addPass(createPass(device, "StyleShade", new Properties({ diffuseModel: "wrap", wrap: 0.4 })), "SS");
    gSoloSS.addEdge("GB.vbuffer", "SS.vbuffer");
    gSoloSS.markOutput("SS.color");
    const soloSS = await renderGraphOutput(device, gSoloSS, scene, "SS.color");

    expectEq(bitwiseEqual(combinedDL, soloDL), true, "DeferredLighting output isolated from sibling StyleShade");
    expectEq(bitwiseEqual(combinedSS, soloSS), true, "StyleShade output isolated from sibling DeferredLighting");
});
