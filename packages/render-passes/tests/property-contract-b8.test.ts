/**
 * A221 batch b8: FLIPPass, GaussianBlur, HiZBuild, ModulateIllumination, SimplePostFX, TemporalBlend, VolumetricClouds,
 * WARDiffPathTracer, Ripples, WhittedRayTracer reject unknown properties and invalid values, and apply updates atomically.
 * FLIPPass and SimplePostFX build compute kernels in their constructors, which needs a real GPU device, so
 * ComputePass.create is replaced by an empty object for this file; their property handling is what is under test.
 */

import { afterAll, describe, expect, it, vi } from "vitest";
import { ComputePass, Properties, createPass, type PropertyValue } from "@web-falcor/falcor";
import { describePropertyContract, kStubDevice } from "./helpers/propertyContract.js";

vi.spyOn(ComputePass, "create").mockImplementation(() => ({}) as ComputePass);
afterAll(() => vi.restoreAllMocks());

type Record_ = Record<string, PropertyValue>;
const make = (type: string, props: Record_ = {}) => createPass(kStubDevice, type, new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON() as Record_;

describePropertyContract("FLIPPass", {
    enabled: false,
    isHDR: true,
    toneMapper: "Hable",
    useCustomExposureParameters: true,
    startExposure: -2,
    stopExposure: 3,
    numExposures: 5,
    useMagma: false,
    clampInput: true,
    monitorWidthPixels: 1920,
    monitorWidthMeters: 0.5,
    monitorDistanceMeters: 0.9,
    computePooledFLIPValues: true,
    useRealMonitorInfo: true,
});

describePropertyContract("GaussianBlur", { kernelWidth: 9, sigma: 3 });

describePropertyContract("HiZBuild", { channel: 2, mipCount: 4 });

describePropertyContract("ModulateIllumination", {
    useEmission: false,
    useDiffuseReflectance: false,
    useDiffuseRadiance: false,
    useSpecularReflectance: false,
    useSpecularRadiance: false,
    useDeltaReflectionEmission: false,
    useDeltaReflectionReflectance: false,
    useDeltaReflectionRadiance: false,
    useDeltaTransmissionEmission: false,
    useDeltaTransmissionReflectance: false,
    useDeltaTransmissionRadiance: false,
    useResidualRadiance: false,
    outputSize: "Fixed",
    fixedOutputSize: [640, 360],
});

describePropertyContract("SimplePostFX", {
    enabled: false,
    outputSize: "Fixed",
    fixedOutputSize: [640, 360],
    wipe: 0.25,
    bloomAmount: 0.5,
    starAmount: 0.3,
    starAngle: 0.4,
    vignetteAmount: 0.2,
    chromaticAberrationAmount: 0.1,
    barrelDistortAmount: 0.15,
    saturationCurve: [0.5, 1.5, 0.75],
    colorOffset: [0.1, 0.2, 0.3],
    colorScale: [0.6, 0.7, 0.8],
    colorPower: [0.25, 0.35, 0.45],
    colorOffsetScalar: 0.2,
    colorScaleScalar: -0.3,
    colorPowerScalar: 0.4,
});

describePropertyContract("TemporalBlend", { alpha: 0.5 });

describePropertyContract("VolumetricClouds", {
    flashStrength: 2,
    flashPeriod: 1.5,
    flashDuration: 0.2,
    flashOffset: 0.3,
    coverage: 0.7,
    cloudType: 0.2,
    density: 0.05,
    weatherScale: 0.001,
    weatherAmount: 0.4,
    typeVariation: 0.2,
    shapeScale: 0.002,
    octaves: 3,
    detailScale: 0.01,
    detailStrength: 0.3,
    detailOctaves: 3,
    cloudBottom: 1000,
    cloudTop: 2000,
    groundHeight: 10,
    planetRadius: 0,
    maxDistance: 20000,
    upAxis: [0, 0, 1],
    wind: [1, 2, 3],
    time: 12.5,
    seed: 7,
    lightDir: [0.3, 0.8, 0.1],
    lightColor: "#ff8040",
    lightIntensity: 2,
    ambientTop: [0.5, 0.6, 0.7],
    ambientBottom: [0.1, 0.2, 0.3],
    albedo: 0.9,
    phaseForward: 0.7,
    phaseBackward: -0.3,
    phaseMix: 0.4,
    powder: 0.6,
    steps: 32,
    lightSteps: 4,
    lightStep: 20,
    lightStepGrowth: 1.2,
    minTransmittance: 0.02,
    jitter: 0.5,
    fadeDistance: 5000,
    opacity: 0.8,
    resolution: "half",
    temporal: false,
    temporalBlend: 0.5,
});

describePropertyContract("WARDiffPathTracer", {
    samplesPerPixel: 4,
    maxBounces: 2,
    diffMode: "Primal",
    diffVarName: "CBOX_BUNNY_MATERIAL",
    sampleGenerator: 1,
    fixedSeed: 7,
    useBSDFSampling: false,
    useNEE: false,
    useMIS: false,
    useWAR: false,
    auxSampleCount: 8,
    Log10vMFConcentration: 4,
    Log10vMFConcentrationScreen: 6,
    boundaryTermBeta: 0.02,
    useAntitheticSampling: false,
});

describePropertyContract("Ripples", {
    centre: [1, 2, 3],
    size: 6,
    resolution: 128,
    upAxis: [0, 0, 1],
    fps: 60,
    substeps: 3,
    damping: 0.95,
    sponge: 4,
    seed: 5,
    dropsPerStep: 1.5,
    dropRadius: 0.1,
    dropStrength: 0.01,
    emitters: [{ position: [1, 0, 2], radius: 0.2, strength: 0.01, period: 2, phase: 0.5 }],
    movers: [{ from: [0, 0, 0], to: [1, 0, 1], start: 0.1, end: 0.9, radius: 0.3, strength: 0.05 }],
    contactIds: [3, 5],
    contactDistance: 0.1,
    contactStrength: 0.005,
    contactPeriod: 2,
    strength: 2,
    planeTolerance: 0.2,
    upMin: 0.5,
    edgeFade: 0.1,
    maskChannel: 2,
});

describePropertyContract("WhittedRayTracer", {
    maxBounces: 5,
    texLODMode: "RayCones",
    rayConeMode: "Unified",
    rayConeFilterMode: "Anisotropic",
    rayDiffFilterMode: "AnisotropicWhenRefraction",
    useRoughnessToVariance: true,
});

describe("b8 targeted validation", () => {
    const rejects = (type: string, props: Record_, name: string) => {
        const pass = make(type);
        const before = json(pass);
        expect(() => pass.setProperties(new Properties(props)), `${type}.${name}`).toThrow(new RegExp(name));
        expect(json(pass)).toEqual(before);
    };

    it("rejects out-of-range values that the kernels used to clamp silently", () => {
        rejects("Ripples", { resolution: 4 }, "resolution");
        rejects("Ripples", { resolution: 4096 }, "resolution");
        rejects("Ripples", { substeps: 0 }, "substeps");
        rejects("Ripples", { damping: 1.5 }, "damping");
        rejects("Ripples", { maskChannel: 4 }, "maskChannel");
        rejects("VolumetricClouds", { coverage: 1.5 }, "coverage");
        rejects("VolumetricClouds", { steps: 1000 }, "steps");
        rejects("VolumetricClouds", { lightStepGrowth: 0.5 }, "lightStepGrowth");
        rejects("VolumetricClouds", { phaseForward: 1 }, "phaseForward");
        rejects("VolumetricClouds", { seed: -1 }, "seed");
        rejects("TemporalBlend", { alpha: 1.5 }, "alpha");
        rejects("HiZBuild", { channel: 4 }, "channel");
        rejects("HiZBuild", { mipCount: -1 }, "mipCount");
        rejects("GaussianBlur", { kernelWidth: 0 }, "kernelWidth");
        rejects("GaussianBlur", { sigma: 0 }, "sigma");
        rejects("WhittedRayTracer", { texLODMode: "Mip3" }, "texLODMode");
        rejects("WARDiffPathTracer", { diffMode: "Sideways" }, "diffMode");
        rejects("FLIPPass", { toneMapper: "Filmic" }, "toneMapper");
        rejects("FLIPPass", { numExposures: 1 }, "numExposures");
        rejects("SimplePostFX", { vignetteAmount: 2 }, "vignetteAmount");
        rejects("SimplePostFX", { saturationCurve: [1, 1] }, "saturationCurve");
        rejects("ModulateIllumination", { outputSize: "Huge" }, "outputSize");
        rejects("ModulateIllumination", { fixedOutputSize: [0, 10] }, "fixedOutputSize");
    });

    it("rejects malformed Ripples emitters, movers and contact ids, naming the offending field", () => {
        rejects("Ripples", { emitters: [{ position: [0, 0, 0], colour: 1 }] }, "emitters\\[0\\] has unknown field 'colour'");
        rejects("Ripples", { emitters: [{ radius: 1 }] }, "emitters\\[0\\]\\.position");
        rejects("Ripples", { movers: [{ from: [0, 0, 0] }] }, "movers\\[0\\]\\.to");
        rejects("Ripples", { emitters: Array.from({ length: 9 }, () => ({ position: [0, 0, 0] })) }, "emitters");
        rejects("Ripples", { contactIds: [1.5] }, "contactIds");
        rejects("Ripples", { contactIds: [-1] }, "contactIds");
    });

    it("rejects malformed VolumetricClouds colours and vectors", () => {
        rejects("VolumetricClouds", { lightColor: "orange" }, "lightColor");
        rejects("VolumetricClouds", { ambientTop: [1, 2] }, "ambientTop");
        rejects("VolumetricClouds", { wind: [1, 2, "x"] as unknown as number[] }, "wind");
        rejects("VolumetricClouds", { resolution: "third" }, "resolution");
    });

    it("keeps accepting what the kernels accept: hex colours, scalar vectors, {x, y, z} float3, optional emitter fields", () => {
        const clouds = make("VolumetricClouds", { lightColor: "#ff8040", wind: 2 });
        expect(json(clouds).lightColor).toBe("#ff8040");
        expect(json(clouds).wind).toEqual([2, 2, 2]);
        const fx = make("SimplePostFX", { saturationCurve: { x: 0.5, y: 1, z: 1.5 } as unknown as number[] });
        expect(json(fx).saturationCurve).toEqual([0.5, 1, 1.5]);
        const modulate = make("ModulateIllumination", { outputSize: "Fixed", fixedOutputSize: { x: 64, y: 32 } as unknown as number[] });
        expect(json(modulate).fixedOutputSize).toEqual([64, 32]);
        const ripples = make("Ripples", { emitters: [{ position: [0, 0, 0] }], movers: [{ from: [0, 0, 0], to: [1, 1, 1] }] });
        expect(json(ripples).emitters).toEqual([{ position: [0, 0, 0] }]);
    });

    it("keeps the FLIPPass monitor properties accepted but dropped (native constructor quirk)", () => {
        const pass = make("FLIPPass", { monitorWidthPixels: 1920, monitorWidthMeters: 0.5, monitorDistanceMeters: 0.9 });
        expect(json(pass)).toMatchObject({ monitorWidthPixels: 3840, monitorWidthMeters: 0.7, monitorDistanceMeters: 0.7 });
        rejects("FLIPPass", { monitorWidthMeters: 0 }, "monitorWidthMeters");
    });

    it("WARDiffPathTracer: fixedSeed turns the fixed seed on, and it is reported only then", () => {
        expect(json(make("WARDiffPathTracer"))).not.toHaveProperty("fixedSeed");
        expect(json(make("WARDiffPathTracer", { fixedSeed: 3 }))).toMatchObject({ fixedSeed: 3 });
        rejects("WARDiffPathTracer", { fixedSeed: -1 }, "fixedSeed");
    });

    it("graph-affecting updates request a recompile and leave it unrequested when unchanged", () => {
        const hiz = make("HiZBuild");
        hiz.setProperties(new Properties({ mipCount: 0, channel: 1 }));
        expect(hiz.recompileRequested).toBe(false);
        hiz.setProperties(new Properties({ mipCount: 3 }));
        expect(hiz.recompileRequested).toBe(true);

        const modulate = make("ModulateIllumination");
        modulate.setProperties(new Properties({ useEmission: false }));
        expect(modulate.recompileRequested).toBe(false);
        modulate.setProperties(new Properties({ outputSize: "Half" }));
        expect(modulate.recompileRequested).toBe(true);

        const fx = make("SimplePostFX");
        fx.setProperties(new Properties({ bloomAmount: 0.5 }));
        expect(fx.recompileRequested).toBe(false);
        fx.setProperties(new Properties({ outputSize: "Quarter" }));
        expect(fx.recompileRequested).toBe(true);
    });

    it("a partial update keeps the other properties", () => {
        const pass = make("WhittedRayTracer", { maxBounces: 6, texLODMode: "RayDiffs" });
        pass.setProperties(new Properties({ useRoughnessToVariance: true }));
        expect(json(pass)).toMatchObject({ maxBounces: 6, texLODMode: "RayDiffs", useRoughnessToVariance: true });
    });
});
