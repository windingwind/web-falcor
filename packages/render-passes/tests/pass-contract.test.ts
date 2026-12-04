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
 *     - forbid render-passes source files from referencing Falcor/Source/ directly.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, createPass, type CompileData, type Device, type PropertyValue, type RenderContext } from "@web-falcor/falcor";
import "../src/index.js";

const kStubDevice = {} as Device;

interface PassContractCase {
    readonly type: string;
    readonly nonDefault: Record<string, PropertyValue>;
}

const kContractCases: readonly PassContractCase[] = [
    {
        type: "DeferredLighting",
        nonDefault: {
            brdf: "LambertGGX",
            shadowMode: "RayTraced",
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
            envReflection: false,
            shadowsThroughGlass: true,
            skyVisibility: false,
            strength: 0.75,
            envSpecularOcclusionMaxRoughness: 0.6,
            envSpecularOcclusionFade: true,
            brdf: "LambertGGX",
        },
    },
    {
        type: "SkyVisibility",
        nonDefault: {
            gridSize: 4,
            brdf: "Material",
            analyticLights: false,
            emissive: false,
            envLighting: false,
        },
    },
    {
        type: "ForwardAlphaBlend",
        nonDefault: {
            shadowMode: "RayTraced",
            useAnalyticLights: false,
            useEnvLight: false,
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
        };
        for (const [key, value] of Object.entries(removedKeys)) {
            expect(() => createPass(kStubDevice, "DeferredLighting", new Properties({ [key]: value }))).toThrow(
                /removed property/i,
            );
            const pass = createPass(kStubDevice, "DeferredLighting", new Properties());
            const before = propertiesToObject(pass.getProperties());
            expect(() => pass.setProperties(new Properties({ brdf: "LambertGGX", [key]: value }))).toThrow(
                /removed property/i,
            );
            expect(propertiesToObject(pass.getProperties())).toEqual(before);
        }
    });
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
        const violations: string[] = [];
        for (const file of files) {
            const relative = path.relative(srcRoot, file).split(path.sep).join("/");
            const text = fs.readFileSync(file, "utf8");
            for (const match of text.matchAll(topLevelMapRe)) {
                const line = match[0]!;
                const entry = `${relative}: ${line.trim()}`;
                if (gpuResourceRe.test(line) && !knownImmutableDeviceCaches.has(entry)) {
                    violations.push(entry);
                }
            }
        }
        expect(violations).toEqual([]);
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
