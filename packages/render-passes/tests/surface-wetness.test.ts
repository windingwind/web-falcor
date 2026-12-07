/** A405 (G71): SurfaceWetness pre-lighting render-graph pass property validation and reflection contract. */
import { describe, expect, it } from "vitest";
import { Properties, RenderData, RenderPassReflection, ResourceFormat, createPass, type PropertyValue, type RenderContext, type Texture } from "@web-falcor/falcor";
import { SurfaceWetness, surfaceWetnessProvenanceMap, validateSurfaceWetnessProvenance } from "../src/Weather/SurfaceWetness.js";
import { kStubDevice } from "./helpers/propertyContract.js";

const make = (props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, "SurfaceWetness", new Properties(props));
const json = (pass: ReturnType<typeof make>) => pass.getProperties().toJSON() as Record<string, unknown>;

describe("SurfaceWetness contract (A405)", () => {
    it("exposes expected defaults and round-trips valid updates", () => {
        const pass = make();
        expect(json(pass)).toEqual({
            wetness: 0.8,
            sideWetness: 0.3,
            darkening: 0.45,
            gloss: 0.6,
            puddleCoverage: 0.35,
            puddleEdge: 0.08,
            puddleScale: 0.35,
            puddleUpMin: 0.9,
            puddleRoughness: 0.02,
            rippleStrength: 1.0,
            rippleScale: 0.25,
            rippleRate: 1.5,
            time: 0,
            seed: 0,
            upAxis: [0, 1, 0],
            skyOcclusion: "None",
        });
        pass.setProperties(new Properties({
            wetness: 0.5,
            darkening: 0.6,
            puddleCoverage: 0.8,
            time: 2.5,
            seed: 7,
            skyOcclusion: "RayTraced",
        }));
        expect(json(pass)).toMatchObject({
            wetness: 0.5,
            darkening: 0.6,
            puddleCoverage: 0.8,
            time: 2.5,
            seed: 7,
            skyOcclusion: "RayTraced",
        });
    });

    it("rejects unknown or out-of-range properties atomically without mutating state", () => {
        const pass = make({ wetness: 0.7, puddleCoverage: 0.4 });
        const before = json(pass);
        const badUpdates: Record<string, PropertyValue>[] = [
            { unknownKey: 1 },
            { wetness: -0.1 },
            { wetness: 1.5 },
            { darkening: 2 },
            { gloss: -1 },
            { puddleCoverage: 1.1 },
            { puddleUpMin: 2 },
            { puddleRoughness: -0.1 },
            { seed: -1 },
            { seed: 1.5 },
            { skyOcclusion: "InvalidMode" },
        ];
        for (const bad of badUpdates) {
            expect(() => pass.setProperties(new Properties(bad)), JSON.stringify(bad)).toThrow();
            expect(json(pass)).toEqual(before);
        }
    });

    it("reflects vbuffer input and wetnessMap/wetNormal outputs; DeferredLighting requires paired wetness edges", () => {
        const pass = make();
        const refl = pass.reflect({ defaultTexDims: [256, 256], defaultTexFormat: ResourceFormat.RGBA32Float });
        expect(refl.getField("vbuffer")).toBeDefined();
        expect(refl.getField("wetnessMap")).toBeDefined();
        expect(refl.getField("wetNormal")).toBeDefined();

        const dl = createPass(kStubDevice, "DeferredLighting", new Properties({ shadowMode: "None" }));
        const partial = new RenderPassReflection();
        partial.addInput("wetnessMap", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => dl.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: partial,
        })).toThrow(/wetnessMap.*wetNormal/);
    });

    it("PathTracer.compile rejects cameraShutter+wetness, unpaired wetness, bad formats, mismatched dims, and arrayed/MS inputs", () => {
        const ptShutter = createPass(kStubDevice, "PathTracer", new Properties({ cameraShutter: true }));
        const shutterConn = new RenderPassReflection();
        shutterConn.addInput("wetnessMap", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        shutterConn.addInput("wetNormal", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => ptShutter.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: shutterConn,
        })).toThrow(/cameraShutter/);

        const pt = createPass(kStubDevice, "PathTracer", new Properties());
        const unpaired = new RenderPassReflection();
        unpaired.addInput("wetnessMap", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => pt.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: unpaired,
        })).toThrow(/wetnessMap.*wetNormal/);

        const badFmt = new RenderPassReflection();
        badFmt.addInput("wetnessMap", "").texture2D(256, 256).format(ResourceFormat.R32Float);
        badFmt.addInput("wetNormal", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => pt.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: badFmt,
        })).toThrow(/RGBA32Float or RGBA16Float/);

        const badSize = new RenderPassReflection();
        badSize.addInput("wetnessMap", "").texture2D(1, 1).format(ResourceFormat.RGBA32Float);
        badSize.addInput("wetNormal", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => pt.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: badSize,
        })).toThrow(/dimensions/);

        const arrayed = new RenderPassReflection();
        arrayed.addInput("wetnessMap", "").texture2D(256, 256, 1, 1, 2).format(ResourceFormat.RGBA32Float);
        arrayed.addInput("wetNormal", "").texture2D(256, 256).format(ResourceFormat.RGBA32Float);
        expect(() => pt.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: arrayed,
        })).toThrow(/single-sampled non-array Texture2D/);

        const valid = new RenderPassReflection();
        valid.addInput("wetnessMap", "").texture2D(256, 256).format(ResourceFormat.RGBA16Float);
        valid.addInput("wetNormal", "").texture2D(256, 256).format(ResourceFormat.RGBA16Float);
        expect(() => pt.compile({} as RenderContext, {
            defaultTexDims: [256, 256],
            defaultTexFormat: ResourceFormat.RGBA32Float,
            connectedResources: valid,
        })).not.toThrow();
    });

    it("rejects missing, stale, mismatched-producer, swapped, and wrong-V-buffer wetness provenance", () => {
        const producerA = new SurfaceWetness(kStubDevice, new Properties());
        const producerB = new SurfaceWetness(kStubDevice, new Properties());
        const vbA = {} as Texture, vbB = {} as Texture;
        const mapA = {} as Texture, normA = {} as Texture;
        const mapB = {} as Texture, normB = {} as Texture;

        // 1. Missing provenance (e.g. external or untracked textures) is rejected.
        const emptyRd = { dictionary: new Map(), executionDictionary: new Map() } as unknown as RenderData;
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", emptyRd, mapA, normA, vbA)).toThrow(/lack current-execution SurfaceWetness provenance/);
        expect(() => validateSurfaceWetnessProvenance("PathTracer", emptyRd, mapA, normA, vbA)).toThrow(/lack current-execution SurfaceWetness provenance/);

        // 2. Valid current-execution provenance passes.
        const rd = { dictionary: new Map(), executionDictionary: new Map() } as unknown as RenderData;
        const provA = { producer: producerA, vbuffer: vbA, wetnessMap: mapA, wetNormal: normA };
        const provB = { producer: producerB, vbuffer: vbA, wetnessMap: mapB, wetNormal: normB };
        const map = surfaceWetnessProvenanceMap(rd);
        map.set(mapA, provA);
        map.set(normA, provA);
        map.set(mapB, provB);
        map.set(normB, provB);
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", rd, mapA, normA, vbA)).not.toThrow();
        expect(() => validateSurfaceWetnessProvenance("PathTracer", rd, mapA, normA, vbA)).not.toThrow();

        // 3. Mismatched producers (wetnessMap from A, wetNormal from B) are rejected.
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", rd, mapA, normB, vbA)).toThrow(/same SurfaceWetness producer/);
        expect(() => validateSurfaceWetnessProvenance("PathTracer", rd, mapA, normB, vbA)).toThrow(/same SurfaceWetness producer/);

        // 4. Swapped wetnessMap / wetNormal from the same producer are rejected.
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", rd, normA, mapA, vbA)).toThrow(/matching pair/);

        // 5. Different V-buffer is rejected.
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", rd, mapA, normA, vbB)).toThrow(/different V-buffer/);
        expect(() => validateSurfaceWetnessProvenance("PathTracer", rd, mapA, normA, vbB)).toThrow(/different V-buffer/);

        // 6. Stale provenance from a prior frame (fresh executionDictionary on next execute) is rejected.
        const nextFrameRd = { dictionary: rd.dictionary, executionDictionary: new Map() } as unknown as RenderData;
        expect(() => validateSurfaceWetnessProvenance("DeferredLighting", nextFrameRd, mapA, normA, vbA)).toThrow(/lack current-execution SurfaceWetness provenance/);
        expect(() => validateSurfaceWetnessProvenance("PathTracer", nextFrameRd, mapA, normA, vbA)).toThrow(/lack current-execution SurfaceWetness provenance/);
    });
});
