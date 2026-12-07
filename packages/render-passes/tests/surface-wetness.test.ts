/** A405 (G71): SurfaceWetness pre-lighting render-graph pass property validation and reflection contract. */
import { describe, expect, it } from "vitest";
import { Properties, RenderPassReflection, ResourceFormat, createPass, type PropertyValue, type RenderContext } from "@web-falcor/falcor";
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
});
