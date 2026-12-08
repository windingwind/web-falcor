/**
 * Architecture conformance CPU contract (ARCH_CONFORMANCE_AUDIT.md §4, A96):
 *  1. Property contract (V3 / R3): DeferredLighting, GlassRefraction, StyleShade, and PhysicalSky must:
 *     - reject unknown property keys on both construction and setProperties();
 *     - keep previous state untouched when setProperties() throws (atomic update);
 *     - produce identical getProperties() whether constructed with options or updated via setProperties();
 *     - round-trip getProperties() -> createPass / setProperties as a fixpoint.
 *  2. Static source guards (R2, R5):
 *     - forbid RenderPass subclasses from directly instantiating another RenderPass subclass (catches V1;
 *       the pre-existing DeferredLighting -> GlassRefraction V1 violation is explicitly tracked until V1 lands);
 *     - forbid module-level Map/WeakMap GPU resource caches shared across pass instances;
 *     - Reviewed exception: EnvPrefilterPass provenance registry (metadata only, weak keys, no resource reuse; A196 P1-r2).
 *     - forbid render-passes source files from referencing Falcor/Source/ directly.
 */

import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import ts from "typescript";
import { Properties, RenderGraph, RenderPass, RenderPassReflection, ResourceFormat, createPass, getRegisteredRenderPasses, initScripting, runGraphScript, type CompileData, type Device, type PropertyValue, type RenderContext } from "@web-falcor/falcor";
import "../src/index.js";

if (typeof (globalThis as Record<string, unknown>).GPUTextureUsage === "undefined") {
    (globalThis as Record<string, unknown>).GPUTextureUsage = {
        COPY_SRC: 0x01,
        COPY_DST: 0x02,
        TEXTURE_BINDING: 0x04,
        STORAGE_BINDING: 0x08,
        RENDER_ATTACHMENT: 0x10,
    };
}

const kStubDevice = {
    createSampler: () => ({}),
    createTexture2D: () => ({}),
    createBuffer: () => ({}),
    renderContext: { submitBeforeQueueWrite: () => {} },
    limits: {
        maxBindingsPerBindGroup: 1000,
        maxBindGroups: 4,
        maxStorageBuffersPerShaderStage: 8,
        maxSampledTexturesPerShaderStage: 16,
        maxSamplersPerShaderStage: 16,
        maxUniformBuffersPerShaderStage: 12,
        maxStorageTexturesPerShaderStage: 4,
        maxDynamicUniformBuffersPerPipelineLayout: 8,
        maxDynamicStorageBuffersPerPipelineLayout: 4,
    },
    gpuDevice: {
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createComputePipeline: () => ({}),
        createBuffer: () => ({}),
        createTexture: () => ({ createView: () => ({}) }),
        queue: { writeTexture: () => {}, writeBuffer: () => {} },
    },
    programManager: {
        createProgram: () => ({
            addDefine: () => {},
            removeDefine: () => {},
            setDefines: () => {},
            getDefines: () => new Map(),
            getActiveVersion: () => ({
                reflection: { json: { parameters: [], entryPoints: [] } },
                getKernel: (name: string) => ({ name, module: {}, bindings: [] }),
            }),
        }),
    },
} as unknown as Device;

interface PassContractCase {
    readonly type: string;
    readonly nonDefault: Record<string, PropertyValue>;
}

const kContractCases: readonly PassContractCase[] = [
    {
        type: "DeferredLighting",
        nonDefault: {
            shadowMode: "RayTraced",
            shadowTerminatorGeometryOffset: 0.2,
            areaLightGrid: 4,
            envLighting: false,
            analyticLights: false,
            emissive: false,
            envBackground: false,
            envSpecularOcclusion: "Off",
            envSpecularOcclusionMaxRoughness: 0.6,
            envSpecularOcclusionFade: true,
            depthBias: 0.005,
            normalBias: 2.5,
            pcfRadius: 2,
            cookieLight: 0,
            cookieWorldSize: 20,
            cookieOffset: [0.25, -0.5],
        },
    },
    {
        type: "GlassRefraction",
        nonDefault: {
            backgroundSource: "ScreenSpace",
            reflectionSource: "EnvMap",
            roughRays: 2,
            thicknessModel: "Slab",
            thickness: 0.15,
            backgroundDistance: 5,
            roughnessBlur: 0.2,
            offscreen: "Clamp",
            alphaBlendRays: "Cutout",
            envReflection: false,
            shadowsThroughGlass: true,
            skyVisibility: false,
            strength: 0.75,
            envSpecularOcclusionMaxRoughness: 0.6,
            envSpecularOcclusionFade: true,
        },
    },
    {
        type: "SkyVisibility",
        nonDefault: {
            directionalOcclusion: "BentNormal",
            gridSize: 4,
            analyticLights: false,
            emissive: false,
            envLighting: false,
        },
    },
    {
        type: "ForwardAlphaBlend",
        nonDefault: {
            shadowMode: "RayTraced",
            shadowTerminatorGeometryOffset: 0.2,
            shadowTerminatorShadingOffset: 0.4,
            useAnalyticLights: false,
            skyLighting: "SkyVisibility",
            twoSidedSort: false,
            adjustShadingNormals: false,
            envSpecularOcclusion: "Off",
            envSpecularOcclusionMaxRoughness: 0.6,
            envSpecularOcclusionFade: true,
            depthBias: 0.005,
            normalBias: 2.5,
            pcfRadius: 2,
        },
    },
    {
        type: "StyleShade",
        nonDefault: {
            diffuseModel: "wrap",
            wrap: 0.35,
            minnaertK: 1.8,
            specModel: "blinn",
            skyColor: [0.2, 0.4, 0.8],
            groundColor: [0.1, 0.15, 0.2],
            hemiMix: 0.5,
            flatMix: 0.25,
            shininess: 32,
            hardThreshold: 0.6,
            hardSoftness: 0.1,
            specScale: 1.5,
            styleMix: 0.8,
            shadowLight: 0,
            envLighting: false,
            analyticLights: false,
            emissive: false,
            envBackground: false,
            envSpecularOcclusion: "Off",
            materials: [{ materialId: 3, diffuseModel: "halfLambert", specScale: 0.5 }],
        },
    },
    {
        type: "EnvPrefilterPass",
        nonDefault: {
            resolution: 128,
            mipLevels: 5,
            sampleCount: 64,
            updatePolicy: "Always",
        },
    },
    {
        type: "PhysicalSky",
        nonDefault: {
            sunDir: [0.1, 0.8, 0.5],
            turbidity: 4.0,
            skyScale: 0.1,
            sunIntensity: 1500,
            sunAngularRadiusDeg: 0.5,
            groundAlbedo: [0.2, 0.25, 0.3],
            sunSource: "sceneSun",
        },
    },
    {
        type: "ToneMapper",
        nonDefault: {
            outputSize: "Fixed",
            fixedOutputSize: [320, 200],
            outputFormat: "RGBA16Float",
            useSceneMetadata: true,
            exposureCompensation: -1.5,
            autoExposure: true,
            filmSpeed: 400,
            whiteBalance: true,
            whitePoint: 5000,
            operator: "AgX",
            agxMode: "BlenderOCIO",
            agxLook: "Punchy",
            clamp: false,
            whiteMaxLuminance: 4,
            whiteScale: 6,
            fNumber: 2.8,
            shutter: 125,
            exposureMode: "ShutterPriority",
            exposureFormula: "EV100Standard",
        },
    },
    {
        type: "AutoExposureHistogramPass",
        nonDefault: {
            minLogLum: -10,
            maxLogLum: 6,
            lowPercentile: 0.2,
            highPercentile: 0.9,
            minEV: -2,
            maxEV: 14,
            speedUp: 0.2,
            speedDown: 0.05,
        },
    },
    {
        type: "AutoExposureMeanPass",
        nonDefault: {},
    },
    {
        type: "ColorSpaceConvertPass",
        nonDefault: { from: "Rec2020", to: "ACES2065_1", outputFormat: "RGBA32Float" },
    },
    {
        type: "DisplayTransform",
        nonDefault: { inputSpace: "ACEScg", display: "DisplayP3", outputFormat: "RGB10A2Unorm" },
    },
    {
        type: "ClayOverride",
        nonDefault: {
            enabled: false,
            albedo: [0.72, 0.48, 0.36],
            roughness: 0.92,
            metallic: 0.05,
            ior: 1.52,
            preserveCutouts: false,
            preserveEmissives: false,
            preserveGlass: true,
            preserveNormals: true,
            excludeMaterials: ["WindowGlass"],
        },
    },
    {
        type: "KeyframeAnimation",
        nonDefault: {
            enabled: false,
            time: 1.25,
            previousTime: 1.2,
            tracks: [
                {
                    target: "scene:0",
                    mode: "Replace",
                    interpolation: "Hermite",
                    preInfinity: "Cycle",
                    postInfinity: "Oscillate",
                    keyframes: [
                        { time: 0, translation: [0, 0, 0], rotationEulerDeg: [0, 0, 0], scale: [1, 1, 1] },
                        { time: 1, translation: [0, 2, 0], rotationEulerDeg: [0, 90, 0], scale: [1.5, 1.5, 1.5] },
                    ],
                },
            ],
        },
    },
    {
        type: "ObjectEdit",
        nonDefault: {
            enabled: false,
            operations: [
                { op: "transform", id: "scene:0", mode: "Replace", translation: [1, 2, 3], scale: [2, 2, 2] },
                { op: "set_visible", id: "scene:0", visible: false },
                { op: "add_primitive", id: "user:pedestal", primitive: "Cylinder", size: [1, 2, 1], segments: 16, materialIndex: 0, translation: [0, 1, 0] },
            ],
        },
    },
    {
        type: "Sculpt",
        nonDefault: {
            enabled: false,
            target: "scene:0",
            recomputeNormals: false,
            maxDisplacement: 4.5,
            strengthScale: 0.75,
            strokes: [
                {
                    brush: "Inflate",
                    center: [0, 1, 0],
                    end: [0.5, 1, 0],
                    radius: 0.8,
                    strength: 0.25,
                    falloff: "Sphere",
                    symmetry: "X",
                },
            ],
        },
    },
    {
        type: "GBufferRaster",
        nonDefault: {
            outputSize: "Fixed",
            fixedOutputSize: [320, 240],
            samplePattern: "Halton",
            sampleCount: 8,
            useAlphaTest: false,
            adjustShadingNormals: false,
            forceCullMode: true,
            cull: "Front",
        },
    },
    {
        type: "SubsetRaster",
        nonDefault: {
            outputSize: "Half",
            samplePattern: "Center",
            sampleCount: 4,
            useAlphaTest: false,
            adjustShadingNormals: false,
            forceCullMode: true,
            cull: "None",
            instanceMask: [1, 3, 7],
        },
    },
    {
        type: "VBufferRaster",
        nonDefault: {
            outputSize: "Fixed",
            fixedOutputSize: [256, 128],
            samplePattern: "Stratified",
            sampleCount: 4,
            useAlphaTest: false,
            adjustShadingNormals: false,
            forceCullMode: true,
            cull: "Front",
        },
    },
    {
        type: "CascadedShadowMap",
        nonDefault: {
            lightIndex: 2,
            cascadeCount: 4,
            mapSize: 1024,
            splitLambda: 0.65,
            maxDistance: 120,
            useAlphaTest: false,
        },
    },
    {
        type: "ShadowVisibility",
        nonDefault: {
            shadowMode: "RayTraced",
            lightIndex: 2,
            depthBias: 0.005,
            normalBias: 2.5,
            pcfRadius: 2,
            maxTransparentBounces: 12,
            shadowTerminatorGeometryOffset: 0.2,
            areaLightGrid: 3,
        },
    },
    {
        type: "SSAO",
        nonDefault: {
            radius: 2.5,
            falloff: 0.25,
            sliceCount: 6,
            stepsPerSlice: 12,
            maxPixelRadius: 64,
            power: 1.5,
            noise: false,
            blur: false,
        },
    },
    {
        type: "TAA",
        nonDefault: {
            alpha: 0.2,
            colorBoxSigma: 1.5,
            antiFlicker: false,
            tonemapBlend: false,
            velocityDilation: false,
            disocclusionThreshold: 0.2,
            reactiveStrength: 0.5,
            catmullRomHistory: false,
        },
    },
    {
        type: "NRD",
        nonDefault: {
            enabled: false,
            method: "RelaxDiffuse",
            outputSize: "Half",
            worldSpaceMotion: false,
            disocclusionThreshold: 1.5,
            maxIntensity: 250,
            enableReprojectionTestSkippingWithoutMotion: true,
            spatialVarianceEstimationHistoryThreshold: 2,
        },
    },
    {
        type: "FroxelFog",
        nonDefault: {
            density: 0.08,
            heightFalloff: 0.2,
            heightBase: 1.5,
            upAxis: [0, 0, 1],
            albedo: [0.8, 0.9, 1.0],
            anisotropy: 0.6,
            multiScatterOctaves: 3,
            lightIntensity: 2.5,
            lightColor: [1.0, 0.9, 0.8],
            otherLights: 0.5,
            ambient: [0.05, 0.06, 0.08],
            noise: 0.3,
            noiseScale: 0.5,
            wind: [0.5, 0, -0.2],
            time: 3.5,
            volumes: [{ shape: "sphere", center: [1, 2, 3], halfExtent: 2, density: 0.1 }],
            visMode: "RayTraced",
            lightIndex: 0,
            gridX: 80,
            gridY: 45,
            gridZ: 32,
            far: 50,
            spread: 1.5,
            skyFog: false,
            temporal: false,
            temporalBlend: 0.85,
            precision: "float",
        },
    },
    {
        type: "SurfaceWetness",
        nonDefault: {
            wetness: 0.6,
            sideWetness: 0.2,
            darkening: 0.3,
            gloss: 0.75,
            puddleCoverage: 0.5,
            puddleEdge: 0.12,
            puddleScale: 0.5,
            puddleUpMin: 0.85,
            puddleRoughness: 0.04,
            rippleStrength: 0.5,
            rippleScale: 0.4,
            rippleRate: 2.0,
            time: 1.25,
            seed: 42,
            upAxis: [0, 0, 1],
            skyOcclusion: "RayTraced",
        },
    },
    {
        type: "RainOcclusionMap",
        nonDefault: {
            box: 64,
            resolution: 512,
            upAxis: [0, 0, 1],
        },
    },
    {
        type: "DepthOfField",
        nonDefault: {
            useCamera: false,
            apertureRadius: 0.12,
            focalDistance: 8.0,
            maxCoC: 16,
            radiusScale: 0.75,
            farDepth: 5000,
            fovY: 60,
        },
    },
    {
        type: "MotionBlur",
        nonDefault: {
            shutter: 0.75,
            tileSize: 16,
            sampleCount: 21,
            softZ: 0.05,
            noise: false,
        },
    },
    {
        type: "PathTracer",
        nonDefault: {
            samplesPerPixel: 2,
            shadowTerminatorGeometryOffset: 0.2,
            maxSurfaceBounces: 4,
            maxDiffuseBounces: 2,
            maxSpecularBounces: 2,
            maxTransmissionBounces: 12,
            maxTransparentBounces: 3,
            useBSDFSampling: false,
            useRussianRoulette: true,
            useNEE: false,
            useMIS: false,
            useAlphaTest: false,
            adjustShadingNormals: true,
            maxNestedMaterials: 3,
            disableCaustics: true,
            useGridVolumes: false,
        },
    },
    {
        type: "MinimalPathTracer",
        nonDefault: {
            maxBounces: 4,
            shadowTerminatorGeometryOffset: 0.2,
            maxTransmissionBounces: 12,
            maxTransparentBounces: 3,
            computeDirect: false,
            useImportanceSampling: false,
        },
    },
    {
        type: "SSGI",
        nonDefault: {
            intensity: 1.5,
            mode: "painted",
            resolution: "half",
            sliceCount: 6,
            stepCount: 12,
            radius: 3.5,
            thickness: 0.25,
            denoiseIterations: 3,
            temporal: false,
            temporalAlpha: 0.5,
        },
    },
    {
        type: "EdgeAwareFilter",
        nonDefault: {
            method: "bilateralGrid",
            radius: 8,
            eps: 0.02,
            cellSize: 12,
            sigmaR: 0.15,
            detail: 1.5,
            strength: 0.75,
        },
    },
    {
        type: "GlassRoughBlur",
        nonDefault: {},
    },
    {
        type: "RigidBodies",
        nonDefault: {
            rotation: true,
            contactManifold: true,
            solver: "xpbd",
            substeps: 6,
            iterations: 12,
            restitution: 0.5,
            friction: 0.6,
            floor: -1,
        },
    },
    {
        type: "XPBDCloth",
        nonDefault: {
            columns: 16,
            rows: 16,
            spacing: 0.08,
            substeps: 2,
            iterations: 12,
            bending: true,
            damping: 0.95,
            wind: [0.5, 0, 2.0],
        },
    },
    {
        type: "XPBDSoftBody",
        nonDefault: {
            density: 250,
            shearStiffness: 2000,
            volumeStiffness: 6000,
            damping: 10,
            substeps: 6,
            iterations: 16,
            floor: -0.5,
            platen: 5,
        },
    },
    {
        type: "SPHLiquid",
        nonDefault: {
            width: 4,
            height: 6,
            depth: 4,
            viscosity: 8,
            gateOpen: true,
            substeps: 2,
            dfsph: true,
            cubicKernel: true,
        },
    },
    {
        type: "SmokeFireGrid",
        nonDefault: {
            width: 16,
            height: 20,
            depth: 16,
            pressureIterations: 32,
            enabled: false,
            smokeRate: 3.5,
            wind: [0.5, 0, -0.25],
            vorticity: 2.5,
        },
    },
    {
        type: "WorldParticlePhysics",
        nonDefault: {
            count: 2048,
            seed: 42,
            restitution: 0.5,
            xpbdContact: true,
            friction: 0.4,
        },
    },
    {
        type: "LiquidSurface",
        nonDefault: {
            x: 12,
            y: 6,
            z: 6,
            splashsurf: true,
            meshReconstruction: true,
            fluidDensity: true,
            iso: 0.75,
        },
    },
    {
        type: "Outline",
        nonDefault: {
            threshold: 0.25,
            thickness: 2.5,
            opacity: 0.8,
            color: 0.1,
        },
    },
    {
        type: "Posterise",
        nonDefault: {
            levels: 8,
            softness: 0.12,
        },
    },
    {
        type: "Xdog",
        nonDefault: {
            sigma: 2.0,
            threshold: 0.05,
            strength: 0.7,
        },
    },
    {
        type: "Lut",
        nonDefault: {
            name: "sepia",
            strength: 0.65,
        },
    },
    {
        type: "Gooch",
        nonDefault: {
            cool: 0.8,
            warm: 0.3,
            strength: 0.9,
        },
    },
    {
        type: "Halftone",
        nonDefault: {
            cell: 12,
            angle: 0.75,
            strength: 0.7,
        },
    },
    {
        type: "Hatching",
        nonDefault: {
            angle: 1.2,
            period: 12,
            strength: 0.65,
            cross: 0.8,
        },
    },
    {
        type: "Kuwahara",
        nonDefault: {
            radius: 5,
        },
    },
    {
        type: "Painterly",
        nonDefault: {
            length: 12.0,
            smooth: 6.0,
            texture: 0.75,
            strength: 0.8,
        },
    },
    {
        type: "Sketch",
        nonDefault: {
            strokes: 3,
            jitter: 2.5,
            threshold: 0.2,
            wash: 0.25,
            strength: 0.85,
        },
    },
    {
        type: "Watercolor",
        nonDefault: {
            wetness: 4.0,
            edge: 0.8,
            paper: 0.7,
            granulation: 0.3,
            grain_scale: 8.0,
            strength: 0.9,
        },
    },
    {
        type: "ColorBalance",
        nonDefault: {
            saturation: 1.4,
            temperature: 0.25,
            tint: -0.15,
        },
    },
    {
        type: "Curves",
        nonDefault: {
            lift: 0.05,
            gamma: 1.25,
            gain: 0.9,
        },
    },
];

function propertiesToObject(props: Properties): Record<string, PropertyValue> {
    return Object.fromEntries([...props.entries()].sort(([a], [b]) => a.localeCompare(b)));
}

describe("DeferredLighting sky dependency", () => {
    it("accepts an optional sky input and keeps the explicit connected mode", () => {
        const pass = createPass(kStubDevice, "DeferredLighting", { shadowMode: "None", envLighting: true });
        const ctx = {} as RenderContext;
        const connectedResources = new RenderPassReflection();
        const data: CompileData = { defaultTexDims: [4, 4], connectedResources };

        expect(() => pass.compile(ctx, data)).not.toThrow();

        connectedResources.addInput("skyIndirect").format(ResourceFormat.RGBA32Float);
        expect(() => pass.compile(ctx, data)).not.toThrow();

        pass.setProperties(new Properties({ skyLighting: "Off" }));
        expect(() => pass.compile(ctx, { defaultTexDims: [4, 4] })).not.toThrow();
    });
});

describe.each(["SkyVisibility", "DeferredLighting", "ForwardAlphaBlend", "StyleShade", "GlassRefraction"])(
    "%s environment source contract", (type) => {
        it("exports the legacy default and imports both explicit profiles", async () => {
            await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
            const graph = new RenderGraph(kStubDevice, "EnvironmentProfile");
            const pass = createPass(kStubDevice, type);
            graph.addPass(pass, "Consumer");
            expect(pass.getProperties().get("requirePrefiltered")).toBe(false);
            for (const required of [false, true]) {
                pass.setProperties(new Properties({ requirePrefiltered: required }));
                const script = graph.exportScript();
                const [imported] = await runGraphScript(kStubDevice, script);
                const owners = type === "GlassRefraction" ? ["Consumer","Consumer__ReceiverShading","Consumer__SharpHitLighting"] : ["Consumer"];
                for (const owner of owners)
                    expect(imported!.getPass(owner)!.getProperties().get("requirePrefiltered")).toBe(required);
                expect(imported!.exportScript()).toBe(script);
            }
        });

        it("rejects invalid properties atomically and enforces the selected pair", () => {
            const props = new Properties({ requirePrefiltered: true });
            if (type === "DeferredLighting" || type === "ForwardAlphaBlend") props.set("shadowMode", "None");
            const pass = createPass(kStubDevice, type, props);
            const before = pass.getProperties().toJSON();
            for (const update of [{ requirePrefiltered: 1 }, { requirePrefiltered: false, unexpected: true }]) {
                expect(() => pass.setProperties(new Properties(update))).toThrow();
                expect(pass.getProperties().toJSON()).toEqual(before);
            }
            const connected = new RenderPassReflection();
            const check = () => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources: connected });
            expect(check).toThrow(/envPrefiltered.*envIrradianceSH.*connected together/);
            const shOnly = new RenderPassReflection();
            shOnly.addInput("envIrradianceSH").rawBuffer(144);
            expect(() => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources: shOnly }))
                .toThrow(/envPrefiltered.*envIrradianceSH.*connected together/);
            connected.addInput("envPrefiltered").textureCube(4, 4, 3).format(ResourceFormat.RGBA16Float);
            expect(check).toThrow(/envPrefiltered.*envIrradianceSH.*connected together/);
            connected.addInput("envIrradianceSH").rawBuffer(144);
            if (type === "DeferredLighting" || type === "StyleShade")
                connected.addInput("skyIndirect").texture2D(4, 4).format(ResourceFormat.RGBA32Float);
            expect(check).not.toThrow();
            pass.setProperties(new Properties({ requirePrefiltered: false }));
            expect(check).not.toThrow();
            expect(() => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources: shOnly }))
                .toThrow(/envPrefiltered.*envIrradianceSH.*connected together/);
            expect(() => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources: new RenderPassReflection() }))
                .not.toThrow();
        });
    },
);

it("SkyVisibility exposes bentNormal only when it samples the guide-normal hemisphere", () => {
    const sky = createPass(kStubDevice, "SkyVisibility");
    const bent = () => sky.reflect({ defaultTexDims: [4, 4] }).getField("bentNormal");
    expect(bent()).toBeUndefined();
    sky.setProperties(new Properties({ directionalOcclusion: "BentNormal" }));
    expect(bent()?.format_).toBe(ResourceFormat.RGBA32Float);
    sky.setProperties(new Properties({ directionalOcclusion: "Off" }));
    expect(bent()).toBeUndefined();
});

describe.each(["StyleShade", "DeferredLighting"])("%s directional sky inputs", (type) => {
    it("requires production diffuse irradiance and rejects the obsolete specular edge", () => {
        const props = new Properties({ skyLighting: "SkyVisibility", requirePrefiltered: true, directionalOcclusion: "BentNormal" });
        if (type === "DeferredLighting") props.set("shadowMode", "None");
        const pass = createPass(kStubDevice, type, props);
        const connectedResources = new RenderPassReflection();
        const check = () => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources });
        connectedResources.addInput("envPrefiltered").textureCube(4,4,3).format(ResourceFormat.RGBA16Float);
        connectedResources.addInput("envIrradianceSH").rawBuffer(144);
        expect(check).toThrow(/skyIndirect/);
        connectedResources.addInput("skyIndirect").texture2D(4, 4).format(ResourceFormat.RGBA32Float);
        expect(check).not.toThrow();
        connectedResources.addInput("bentNormal").texture2D(4, 4).format(ResourceFormat.RGBA32Float);
        expect(check).toThrow(/unknown specular input 'bentNormal'/);
        expect(pass.getProperties().has("directionalOcclusion")).toBe(false);
    });
});

describe("ForwardAlphaBlend sky and shadow dependency (A189 B1)", () => {
    it("rejects an opaque sky edge in fragment-local mode", () => {
        const pass = createPass(kStubDevice, "ForwardAlphaBlend", {
            shadowMode: "None", skyLighting: "SkyVisibility", directionalOcclusion: "BentNormal",
        });
        const connectedResources = new RenderPassReflection();
        connectedResources.addInput("skyIndirect").texture2D(4, 4).format(ResourceFormat.RGBA32Float);
        expect(() => pass.compile({} as RenderContext, { defaultTexDims: [4, 4], connectedResources }))
            .toThrow(/disconnect skyIndirect/);
    });

    it("requires the opaque sky edge only for the historical diffuse profile", () => {
        const ctx = {} as RenderContext;
        const pass = createPass(kStubDevice, "ForwardAlphaBlend", {
            shadowMode: "None",
            skyLighting: "SkyVisibility", directionalOcclusion: "Legacy",
        });

        expect(() => pass.compile(ctx, { defaultTexDims: [4, 4], connectedResources: new RenderPassReflection() })).toThrow(
            /skyLighting 'LegacySkyIndirect' requires a connected 'skyIndirect' edge/i,
        );

        const connected = new RenderPassReflection();
        connected.addInput("skyIndirect").format(ResourceFormat.RGBA32Float);
        expect(() => pass.compile(ctx, { defaultTexDims: [4, 4], connectedResources: connected })).not.toThrow();

        for (const mode of ["SkyVisibility", "SH", "Off"] as const) {
            pass.setProperties(new Properties({ skyLighting: mode }));
            expect(() => pass.compile(ctx, { defaultTexDims: [4, 4], connectedResources: new RenderPassReflection() })).not.toThrow();
            expect(() => pass.compile(ctx, { defaultTexDims: [4,4], connectedResources: connected })).toThrow(/disconnect skyIndirect/);
            expect(pass.getProperties().get("skyLighting")).toBe(mode);
        }

        // Legacy useEnvLight boolean alias maps to SH/Off and rejects specifying both skyLighting and useEnvLight.
        pass.setProperties(new Properties({ useEnvLight: false }));
        expect(pass.getProperties().get("skyLighting")).toBe("Off");
        pass.setProperties(new Properties({ useEnvLight: true }));
        expect(pass.getProperties().get("skyLighting")).toBe("SH");
        expect(() => pass.setProperties(new Properties({ skyLighting: "Off", useEnvLight: false }))).toThrow(
            /specify 'skyLighting' or the legacy 'useEnvLight' boolean, not both/i,
        );
    });
});

describe("ArchConformance CPU: registry-wide pass property contract (A419 / V3 / R3)", () => {
    // Passes that require GPU device calls in constructor (documented exception, matching v1-card-conformance.test.ts).
    const kUnconstructableOnStub = new Set<string>(["SDFEditor"]);

    it("enforces unknown-key rejection, setProperties override, atomic failure, and getProperties round-trip on EVERY registered node", () => {
        const types = [...getRegisteredRenderPasses()].sort();
        expect(types.length).toBeGreaterThan(50);

        const offenders: string[] = [];
        for (const type of types) {
            if (kUnconstructableOnStub.has(type)) continue;

            // 1. Construction with default properties.
            let pass: RenderPass;
            try {
                pass = createPass(kStubDevice, type, new Properties());
            } catch (e) {
                offenders.push(`${type}: construct-default failed (${(e as Error).message})`);
                continue;
            }

            // 2. Unknown key rejected on createPass.
            let ctorThrew = false;
            try {
                createPass(kStubDevice, type, new Properties({ __bogusOption__: 1 }));
            } catch {
                ctorThrew = true;
            }
            if (!ctorThrew) offenders.push(`${type}: createPass did not reject unknown property '__bogusOption__'`);

            // 3. Unknown key rejected on setProperties (catches missing setProperties override / silent no-op).
            const before = propertiesToObject(pass.getProperties());
            let setterThrew = false;
            try {
                pass.setProperties(new Properties({ __bogusOption__: 1 }));
            } catch {
                setterThrew = true;
            }
            if (!setterThrew) offenders.push(`${type}: setProperties did not reject unknown property '__bogusOption__'`);

            // 4. Atomic failure: state unchanged after failed setProperties.
            const afterFail = propertiesToObject(pass.getProperties());
            if (JSON.stringify(afterFail) !== JSON.stringify(before)) {
                offenders.push(`${type}: setProperties mutated state before throwing`);
            }

            // 5. getProperties() round-trip via createPass and setProperties.
            try {
                const props = pass.getProperties();
                const rtCtor = createPass(kStubDevice, type, props);
                const rtCtorObj = propertiesToObject(rtCtor.getProperties());
                if (JSON.stringify(rtCtorObj) !== JSON.stringify(before)) {
                    offenders.push(`${type}: createPass(getProperties()) round-trip mismatch`);
                }
                const rtSet = createPass(kStubDevice, type, new Properties());
                rtSet.setProperties(props);
                const rtSetObj = propertiesToObject(rtSet.getProperties());
                if (JSON.stringify(rtSetObj) !== JSON.stringify(before)) {
                    offenders.push(`${type}: setProperties(getProperties()) round-trip mismatch`);
                }
            } catch (e) {
                offenders.push(`${type}: getProperties() round-trip threw (${(e as Error).message})`);
            }
        }

        if (offenders.length > 0) {
            throw new Error(`Registry-wide pass contract failed for ${offenders.length} issue(s):\n  - ${offenders.join("\n  - ")}`);
        }
    });
});

describe("ArchConformance CPU: pass property contract (V3 / R3)", () => {
    for (const testCase of kContractCases) {
        describe(testCase.type, () => {
            it("rejects unknown property keys on createPass and setProperties", () => {
                expect(() => createPass(kStubDevice, testCase.type, new Properties({ __bogusOption__: 1 }))).toThrow(
                    /unknown property '__bogusOption__'/i,
                );
                const pass = createPass(kStubDevice, testCase.type, new Properties());
                expect(() => pass.setProperties(new Properties({ __bogusOption__: 1 }))).toThrow(
                    /unknown property '__bogusOption__'/i,
                );
            });

            it("keeps previous state untouched when setProperties throws (atomic update)", () => {
                const pass = createPass(kStubDevice, testCase.type, new Properties());
                const before = propertiesToObject(pass.getProperties());
                expect(() =>
                    pass.setProperties(new Properties({ ...testCase.nonDefault, __bogusOption__: 1 })),
                ).toThrow(/unknown property '__bogusOption__'/i);
                expect(propertiesToObject(pass.getProperties())).toEqual(before);
            });

            it("produces identical getProperties via constructor vs setProperties and round-trips as a fixpoint", () => {
                const fromCtor = createPass(kStubDevice, testCase.type, new Properties(testCase.nonDefault));
                const fromSetter = createPass(kStubDevice, testCase.type, new Properties());
                fromSetter.setProperties(new Properties(testCase.nonDefault));

                const ctorProps = propertiesToObject(fromCtor.getProperties());
                const setterProps = propertiesToObject(fromSetter.getProperties());
                expect(setterProps).toEqual(ctorProps);

                const roundTripped = createPass(kStubDevice, testCase.type, fromCtor.getProperties());
                expect(propertiesToObject(roundTripped.getProperties())).toEqual(ctorProps);

                const reapplied = createPass(kStubDevice, testCase.type, new Properties());
                reapplied.setProperties(fromCtor.getProperties());
                expect(propertiesToObject(reapplied.getProperties())).toEqual(ctorProps);
            });
        });
    }

    it("rejects removed DeferredLighting properties with migration hints (V3)", () => {
        const removedKeys: Record<string, PropertyValue> = {
            productionNormalsLod: true,
            backFaceShadingNormal: true,
            skyVisibility: true,
            skySpecularOcclusion: true,
            skyVisibilityGrid: 8,
            transmission: "Auto",
            brdf: "LambertGGX", // A211 phase 4
        };
        for (const [key, value] of Object.entries(removedKeys)) {
            expect(() => createPass(kStubDevice, "DeferredLighting", new Properties({ [key]: value }))).toThrow(
                /removed property/i,
            );
            const pass = createPass(kStubDevice, "DeferredLighting", new Properties());
            const before = propertiesToObject(pass.getProperties());
            expect(() => pass.setProperties(new Properties({ [key]: value }))).toThrow(
                /removed property/i,
            );
            expect(propertiesToObject(pass.getProperties())).toEqual(before);
        }
    });
});

describe("A211 phase 4: the brdf property is removed from every pass that had it (R3)", () => {
    for (const type of ["DeferredLighting", "SkyVisibility", "GlassRefraction"]) {
        for (const value of ["Material", "LambertGGX"]) {
            it(`${type}: brdf '${value}' is rejected on createPass and setProperties, keeping the previous state, and is not reported`, () => {
                expect(() => createPass(kStubDevice, type, new Properties({ brdf: value }))).toThrow(/removed property 'brdf'/);
                const pass = createPass(kStubDevice, type, new Properties());
                const before = propertiesToObject(pass.getProperties());
                expect(before).not.toHaveProperty("brdf");
                expect(() => pass.setProperties(new Properties({ brdf: value }))).toThrow(/removed property 'brdf'/);
                expect(propertiesToObject(pass.getProperties())).toEqual(before);
                // R3 round trip: the reported properties are accepted back unchanged.
                pass.setProperties(pass.getProperties());
                expect(propertiesToObject(pass.getProperties())).toEqual(before);
            });
        }
    }
});

function walkTsFiles(directory: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
        const full = path.join(directory, entry.name);
        if (entry.isDirectory()) out.push(...walkTsFiles(full));
        else if (entry.isFile() && entry.name.endsWith(".ts")) out.push(full);
    }
    return out.sort();
}

describe("ArchConformance CPU: static source guards (R2, R5)", () => {
    const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");
    const files = walkTsFiles(srcRoot);

    it("forbids RenderPass subclasses from directly instantiating another RenderPass subclass", () => {
        // Collect every concrete RenderPass subclass name declared in packages/render-passes/src.
        const passClassByFile = new Map<string, Set<string>>();
        const allPassClasses = new Set<string>();
        const classRe = /export\s+(?:abstract\s+)?class\s+(\w+)\s+extends\s+RenderPass\b/g;
        for (const file of files) {
            const text = fs.readFileSync(file, "utf8");
            const names = new Set<string>();
            for (const match of text.matchAll(classRe)) {
                names.add(match[1]!);
                allPassClasses.add(match[1]!);
            }
            if (names.size > 0) passClassByFile.set(file, names);
        }

        // V1 (DeferredLighting -> GlassRefraction) is fixed; zero pass-in-pass violations allowed.
        const knownViolations = new Set<string>();
        const unexpected: string[] = [];

        for (const [file, ownClasses] of passClassByFile) {
            const relative = path.relative(srcRoot, file).split(path.sep).join("/");
            const text = fs.readFileSync(file, "utf8");
            for (const match of text.matchAll(/\bnew\s+([A-Z]\w*)\s*\(/g)) {
                const target = match[1]!;
                if (allPassClasses.has(target) && !ownClasses.has(target)) {
                    const edge = `${relative} -> ${target}`;
                    if (!knownViolations.has(edge)) unexpected.push(edge);
                }
            }
        }
        expect(unexpected).toEqual([]);
    });

    it("forbids module-level Map/WeakMap GPU resource caches shared across pass instances", () => {
        const gpuResourceRe = /\b(Texture|Buffer|ComputePass|GraphicsState|Sampler|Device|Program)\b/;
        const topLevelMapRe = /^(?:export\s+)?(?:const|let|var)\s+\w+[^\n]*=\s*new\s+(?:Weak)?Map\b([^\n]*)$/gm;
        // Pre-existing immutable device-keyed LUT / 1x1 dummy texture helpers; no new module-level GPU caches allowed.
        const knownImmutableDeviceCaches = new Set<string>([
            "Stylize/DitherV2.ts: const kBlueCache = new WeakMap<Device, Texture>();",
            "Stylize/StyleCommon.ts: const kDummies = new WeakMap<Device, Map<string, Texture>>();",
        ]);
        // A196 P1-r2 permits this producer-owned metadata registry.
        const reviewedProvenanceRegistries = new Set<string>([
            "RasterLighting/EnvPrefilterPass.ts: const producedEnvironment = new WeakMap<Texture, EnvPrefilterSourceInfo>();",
        ]);
        const violations: string[] = [];
        for (const file of files) {
            const relative = path.relative(srcRoot, file).split(path.sep).join("/");
            const text = fs.readFileSync(file, "utf8");
            for (const match of text.matchAll(topLevelMapRe)) {
                const line = match[0]!;
                const entry = `${relative}: ${line.trim()}`;
                if (gpuResourceRe.test(line) && !knownImmutableDeviceCaches.has(entry) && !reviewedProvenanceRegistries.has(entry)) {
                    violations.push(entry);
                }
            }
        }
        expect(violations).toEqual([]);
    });

    it("keeps the environment pair registry private to its producer and two exported readers", () => {
        const owner = path.join(srcRoot, "RasterLighting/EnvPrefilterPass.ts");
        const uses: string[] = [];
        for (const file of files) {
            const text = fs.readFileSync(file, "utf8");
            if (!/\b(producedEnvironment|setEnvPrefilterSourceInfo)\b/.test(text)) continue;
            expect(file).toBe(owner);
            const source = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true);
            function visit(node: ts.Node): void {
                if (ts.isIdentifier(node) && node.text === "setEnvPrefilterSourceInfo") {
                    const parent = node.parent;
                    if (ts.isFunctionDeclaration(parent) && parent.name === node) {
                        expect(parent.modifiers?.length ?? 0).toBe(0);
                    } else {
                        // Reject re-exports, aliases and calls outside the producer's execute method.
                        expect(ts.isCallExpression(parent) && parent.expression === node).toBe(true);
                        let method: ts.Node = parent;
                        while (method.parent && !ts.isMethodDeclaration(method)) method = method.parent;
                        expect(ts.isMethodDeclaration(method) && method.name.getText() === "execute" &&
                            ts.isClassDeclaration(method.parent) && method.parent.name?.text === "EnvPrefilterPass").toBe(true);
                        uses.push("producer call");
                    }
                }
                if (ts.isIdentifier(node) && node.text === "producedEnvironment") {
                    const parent = node.parent;
                    if (ts.isVariableDeclaration(parent) && parent.name === node) {
                        const statement = parent.parent.parent;
                        expect(ts.isVariableStatement(statement) && !statement.modifiers?.length).toBe(true);
                        uses.push("private declaration");
                    } else {
                        // Only direct method calls are allowed: exporting or aliasing the map fails.
                        if (!ts.isPropertyAccessExpression(parent) || parent.expression !== node ||
                            !ts.isCallExpression(parent.parent) || parent.parent.expression !== parent)
                            throw new Error("Unexpected environment registry access: " + parent.getText());
                        let scope: ts.Node = parent;
                        while (scope.parent && !ts.isFunctionDeclaration(scope)) scope = scope.parent;
                        if (!ts.isFunctionDeclaration(scope)) throw new Error("Registry access outside its owning functions");
                        const exported = scope.modifiers?.some(m => m.kind === ts.SyntaxKind.ExportKeyword);
                        uses.push([exported ? "exported" : "private", scope.name?.text, parent.name.text].join(" "));
                    }
                }
                ts.forEachChild(node, visit);
            }
            visit(source);
        }
        expect(uses.sort()).toEqual([
            "exported attestedEnvPair get",
            "exported getEnvPrefilterSourceInfo get",
            "private declaration",
            "private setEnvPrefilterSourceInfo set",
            "producer call",
        ]);
    });

    it("forbids render-passes sources from importing or patching Falcor/Source/ directly", () => {
        const forbiddenRe = /['"`][^'"`]*Falcor\/Source\//;
        const violations: string[] = [];
        for (const file of files) {
            const relative = path.relative(srcRoot, file).split(path.sep).join("/");
            const text = fs.readFileSync(file, "utf8");
            if (forbiddenRe.test(text)) {
                violations.push(relative);
            }
        }
        expect(violations).toEqual([]);
    });
});

describe("G/V-buffer alpha blend policy", () => {
    it.each(["GBufferRaster", "VBufferRaster", "GBufferRT", "VBufferRT"])("%s updates and round-trips the policy", (type) => {
        const pass = createPass(kStubDevice, type, {});
        expect(pass.getProperties().getOpt("alphaBlendPolicy")).toBe(type.endsWith("Raster") ? "Exclude" : "Include");
        pass.setProperties(new Properties({ alphaBlendPolicy: "Include" }));
        const include = pass.getProperties();
        expect(include.getOpt("alphaBlendPolicy")).toBe("Include");
        expect(createPass(kStubDevice, type, include).getProperties().toJSON()).toEqual(include.toJSON());
        for (const props of [{ alphaBlendPolicy: "Blend", sampleCount: 2 }, { alphaBlendPolicy: "Exclude", unknown: "x" }]) {
            expect(() => pass.setProperties(new Properties(props))).toThrow(/alphaBlendPolicy|unknown property/);
            expect(pass.getProperties().toJSON()).toEqual(include.toJSON());
        }
    });
});

describe("Forward translucency graph properties", () => {
    it("validates the live slab thickness and requires a complete opaque color pyramid", () => {
        const glass = createPass(kStubDevice, "ForwardTranslucency", { slabThickness: 0.1 });
        glass.setProperties(new Properties({ slabThickness: 0.4 }));
        const properties = glass.getProperties();
        expect(properties.getOpt("slabThickness")).toBe(0.4);
        expect(createPass(kStubDevice, "ForwardTranslucency", properties).getProperties().toJSON()).toEqual(properties.toJSON());
        expect(() => glass.setProperties(new Properties({ twoSidedSort: false, slabThickness: -1 }))).toThrow(/slabThickness/);
        expect(() => glass.setProperties(new Properties({ unknown: 1 }))).toThrow(/unknown property/);
        expect(glass.getProperties().toJSON()).toEqual(properties.toJSON());
        expect(() => glass.compile({} as RenderContext, { defaultTexDims: [8, 8] })).toThrow(/mip pyramid/);
        const mip = createPass(kStubDevice, "SceneColorPyramid", {}).reflect({ defaultTexDims: [8, 8] });
        expect(mip.getField("pyramid")?.mipCount).toBe(4);
        const connectedResources = new RenderPassReflection();
        connectedResources.addConnectedField("color", mip.getField("pyramid")!);
        const compilation = { defaultTexDims: [8, 8] as [number, number], connectedResources };
        const opaque = createPass(kStubDevice, "GBufferRaster", { alphaBlendPolicy: "Exclude", transmissionPolicy: "Exclude" });
        connectedResources.addConnectedField("depth", opaque.reflect(compilation).getField("depth")!);
        expect(() => glass.compile({} as RenderContext, compilation)).not.toThrow();
    });

    it("validates the opaque depth semantic, including after a live policy change", () => {
        const glass = createPass(kStubDevice, "ForwardTranslucency", {});
        const raster = createPass(kStubDevice, "GBufferRaster", {});
        const pyramid = createPass(kStubDevice, "SceneColorPyramid", {});
        const defaults = { defaultTexDims: [8, 8] as [number, number] };
        function compile(depth: ReturnType<RenderPassReflection["getField"]>) {
            const connectedResources = new RenderPassReflection();
            connectedResources.addConnectedField("color", pyramid.reflect(defaults).getField("pyramid")!);
            if (depth) connectedResources.addConnectedField("depth", depth);
            glass.compile({} as RenderContext, { ...defaults, connectedResources });
        }
        expect(() => compile(raster.reflect(defaults).getField("depth"))).toThrow(/opaque-only raster depth/);
        raster.setProperties(new Properties({ transmissionPolicy: "Exclude" }));
        expect(() => compile(raster.reflect(defaults).getField("depth"))).not.toThrow();
        raster.setProperties(new Properties({ alphaBlendPolicy: "Include" }));
        expect(() => compile(raster.reflect(defaults).getField("depth"))).toThrow(/opaque-only raster depth/);

        const untagged = new RenderPassReflection();
        untagged.addOutput("depth", "RT or external depth").texture2D(8, 8).format(ResourceFormat.D32Float);
        expect(() => compile(untagged.getField("depth"))).toThrow(/RT and untagged depth/);
    });
});
