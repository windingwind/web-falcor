/**
 * A221 batch b2: passes whose constructor needs real GPU objects (FullScreenPass, Texture, SampleGenerator, PixelDebug) run the
 * shared property contract against a module whose GPU factories are replaced by inert fakes. Only property handling is under test.
 */

import { describe, expect, it, vi } from "vitest";

vi.mock("@web-falcor/falcor", async (importOriginal) => {
    const original = await importOriginal<typeof import("@web-falcor/falcor")>();
    return {
        ...original,
        FullScreenPass: { create: () => ({}) },
        Texture: class {
            setSubresourceBlob(): void {}
        },
        SampleGenerator: { create: () => ({ getDefines: () => ({}) }) },
        PixelDebug: class {
            enabled = false;
        },
    };
});

const { Properties, createPass } = await import("@web-falcor/falcor");
const { describePropertyContract, kStubDevice } = await import("./helpers/propertyContract.js");

describePropertyContract("SideBySidePass", { splitLocation: 0.25, showTextLabels: true, leftLabel: "A", rightLabel: "B", imageLeftBound: 40 });
describePropertyContract("SplitScreenPass", { splitLocation: 0.25, showTextLabels: true, leftLabel: "A", rightLabel: "B" });
describePropertyContract("BSDFViewer", { materialID: 2, viewerMode: "Slice", useEnvMap: false });
describePropertyContract("BSDFOptimizer", { initMaterialID: 3, refMaterialID: 4 });

type Props = ConstructorParameters<typeof Properties>[0];
const make = (type: string, props: Props = {}) => createPass(kStubDevice, type, new Properties(props));

describe("A221 b2 device-backed validation", () => {
    it("comparison passes: splitLocation is -1 or a fraction, labels are strings, imageLeftBound is a pixel column", () => {
        for (const type of ["SideBySidePass", "SplitScreenPass"]) {
            const pass = make(type);
            const before = pass.getProperties().toJSON();
            expect(before).toEqual({ splitLocation: -1, showTextLabels: false, leftLabel: "Left side", rightLabel: "Right side" });
            for (const bad of [{ splitLocation: 1.5 }, { splitLocation: -2 }, { leftLabel: 5 }, { showTextLabels: "yes" }, { arrows: true }]) {
                expect(() => pass.setProperties(new Properties(bad as Props)), `${type} ${JSON.stringify(bad)}`).toThrow();
                expect(pass.getProperties().toJSON()).toEqual(before);
            }
        }
        expect(() => make("SideBySidePass", { imageLeftBound: -1 })).toThrow(/imageLeftBound/);
        expect(() => make("SplitScreenPass", { imageLeftBound: 1 })).toThrow(/unknown property 'imageLeftBound'/);
    });

    it("BSDFViewer: viewerMode takes names only, materialID is a non-negative integer", () => {
        const pass = make("BSDFViewer");
        expect(pass.getProperties().toJSON()).toEqual({ materialID: 0, viewerMode: "Material", useEnvMap: true });
        for (const bad of [{ viewerMode: 1 }, { viewerMode: "Volume" }, { materialID: -1 }, { materialID: 0.5 }]) {
            expect(() => pass.setProperties(new Properties(bad)), JSON.stringify(bad)).toThrow();
        }
    });

    it("BSDFOptimizer: material ids default to 0 and 1 and must be non-negative integers", () => {
        const pass = make("BSDFOptimizer");
        expect(pass.getProperties().toJSON()).toEqual({ initMaterialID: 0, refMaterialID: 1 });
        for (const bad of [{ initMaterialID: -1 }, { refMaterialID: 1.5 }, { refMaterialID: "2" }]) {
            expect(() => pass.setProperties(new Properties(bad)), JSON.stringify(bad)).toThrow();
        }
    });
});
