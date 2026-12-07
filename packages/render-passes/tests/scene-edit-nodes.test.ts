import { describe, expect, it } from "vitest";
import {
    Properties,
    createPass,
    kCompatSunAngularDiameterDeg,
    kDefaultPunctualLightRadius,
    kDefaultSunAngularDiameterDeg,
    sunAngularDiameterDegToHalfAngleRad,
    sunHalfAngleRadToAngularDiameterDeg,
    validatePunctualLightRadius,
    validateSunAngularDiameterDeg,
    type Device,
} from "@web-falcor/falcor";
import {
    LightEdit,
    MaterialEdit,
    convertLightingOpsToNodes,
    convertMaterialEditsToNodes,
    kelvinToLinearRgb,
} from "../src/index.js";

const mockDevice = {} as Device;

describe("LightSize shared definitions (A223 / A401)", () => {
    it("exports default 0 and COMPAT oracle 0.526 deg", () => {
        expect(kDefaultPunctualLightRadius).toBe(0);
        expect(kDefaultSunAngularDiameterDeg).toBe(0);
        expect(kCompatSunAngularDiameterDeg).toBeCloseTo(0.526, 6);
    });

    it("round-trips sun angular diameter degrees and half-angle radians", () => {
        const halfRad = sunAngularDiameterDegToHalfAngleRad(kCompatSunAngularDiameterDeg);
        expect(sunHalfAngleRadToAngularDiameterDeg(halfRad)).toBeCloseTo(kCompatSunAngularDiameterDeg, 6);
        expect(sunAngularDiameterDegToHalfAngleRad(0)).toBe(0);
        expect(() => validatePunctualLightRadius(-0.01)).toThrow(RangeError);
        expect(() => validateSunAngularDiameterDeg(-1)).toThrow(RangeError);
        expect(() => validateSunAngularDiameterDeg(91)).toThrow(RangeError);
    });
});

describe("MaterialEdit property contract (A223)", () => {
    it("is registered and round-trips validated properties", () => {
        const pass = createPass(mockDevice, "MaterialEdit", {
            targetMode: "All",
            preserveTextures: false,
            baseColor: [0.75, 0.75, 0.75],
            roughness: 0.7,
            metallic: 0,
            iridescenceFactor: 0.8,
            dispersion: 1.5,
        });
        expect(pass).toBeInstanceOf(MaterialEdit);
        const p = pass.getProperties();
        expect(p.get("targetMode")).toBe("All");
        expect(p.get("preserveTextures")).toBe(false);
        expect(p.get("baseColor")).toEqual([0.75, 0.75, 0.75]);
        expect(p.get("roughness")).toBe(0.7);
        expect(p.get("metallic")).toBe(0);
        expect(p.get("iridescenceFactor")).toBe(0.8);
        expect(p.get("dispersion")).toBe(1.5);
    });

    it("rejects unknown keys and out-of-range values atomically", () => {
        const pass = new MaterialEdit(mockDevice, new Properties({ targetMode: "Index", materialIndex: 2, roughness: 0.4 }));
        expect(() => pass.setProperties(new Properties({ bogusProp: 1 }))).toThrow(/unknown/i);
        expect(() => pass.setProperties(new Properties({ roughness: 1.5 }))).toThrow();
        expect(() => pass.setProperties(new Properties({ targetMode: "Invalid" }))).toThrow();
        expect(pass.getProperties().get("materialIndex")).toBe(2);
        expect(pass.getProperties().get("roughness")).toBe(0.4);
    });
});

describe("LightEdit property contract (A223)", () => {
    it("is registered and round-trips validated properties", () => {
        const pass = createPass(mockDevice, "LightEdit", {
            lightId: "user:key",
            action: "Add",
            lightType: "Sun",
            intensity: 3.5,
            colorTemperatureK: 5500,
            direction: [0, -1, -0.5],
            angularDiameterDeg: kCompatSunAngularDiameterDeg,
            castShadow: true,
        });
        expect(pass).toBeInstanceOf(LightEdit);
        const p = pass.getProperties();
        expect(p.get("lightId")).toBe("user:key");
        expect(p.get("action")).toBe("Add");
        expect(p.get("lightType")).toBe("Sun");
        expect(p.get("colorTemperatureK")).toBe(5500);
        expect(p.get("angularDiameterDeg")).toBeCloseTo(0.526, 6);
    });

    it("enforces mutual exclusion, ID patterns, cone ordering, and unknown-key rejection atomically", () => {
        const pass = new LightEdit(mockDevice, new Properties({ lightId: "scene:0", action: "Set", intensity: 2 }));
        expect(() => pass.setProperties(new Properties({ color: [1, 1, 1], colorTemperatureK: 4000 }))).toThrow(/mutually exclusive/i);
        expect(() => pass.setProperties(new Properties({ lightId: "bad_id" }))).toThrow(/invalid lightId/i);
        expect(() => pass.setProperties(new Properties({ action: "Add", lightId: "scene:0" }))).toThrow(/user:<name>/i);
        expect(() => pass.setProperties(new Properties({ innerConeDeg: 40, outerConeDeg: 20 }))).toThrow(/innerConeDeg/i);
        expect(() => pass.setProperties(new Properties({ direction: [0, 0, 0] }))).toThrow(/nonzero/i);
        expect(() => pass.setProperties(new Properties({ unknownFlag: true }))).toThrow(/unknown/i);
        // State untouched after failed updates.
        expect(pass.getProperties().get("lightId")).toBe("scene:0");
        expect(pass.getProperties().get("intensity")).toBe(2);
    });

    it("computes normalized warm/cool Kelvin RGB", () => {
        const warm = kelvinToLinearRgb(2700);
        const cool = kelvinToLinearRgb(10000);
        expect(warm[0]).toBeGreaterThan(warm[2]);
        expect(cool[2]).toBeGreaterThan(cool[0]);
    });
});

describe("Legacy ir.materials / ir.lighting converters (A223 Condition 4)", () => {
    it("converts ir.materials array to a chained MaterialEdit node sequence", () => {
        const chain = convertMaterialEditsToNodes([
            { index: 0, baseColor: [0.8, 0.2, 0.1, 1], roughness: 0.3 },
            { index: 2, metallic: 1.0 },
        ]);
        expect(chain.nodes).toHaveLength(2);
        expect(chain.edges).toEqual([["MaterialEdit0.state", "MaterialEdit1.inState"]]);
        expect(chain.tailPort).toBe("MaterialEdit1.state");
        // Every converted node constructs cleanly through createPass.
        for (const n of chain.nodes) {
            expect(createPass(mockDevice, n.type, n.properties)).toBeInstanceOf(MaterialEdit);
        }
    });

    it("converts ir.lighting ops to a chained LightEdit node sequence", () => {
        const chain = convertLightingOpsToNodes([
            { op: "enable_light", light_id: "scene:0", enabled: false },
            {
                op: "add_light",
                light: {
                    id: "user:key",
                    type: "sun",
                    direction: [0.3, -0.8, -0.5],
                    intensity: 4,
                    colorTemperatureK: 5200,
                    angularDiameterDeg: kCompatSunAngularDiameterDeg,
                },
            },
            { op: "set_light", light_id: "env:world", patch: { color: [0.2, 0.3, 0.5], groundColor: [0.1, 0.08, 0.06], intensity: 0.5 } },
        ]);
        expect(chain.nodes).toHaveLength(3);
        expect(chain.edges).toEqual([
            ["LightEdit0.state", "LightEdit1.inState"],
            ["LightEdit1.state", "LightEdit2.inState"],
        ]);
        expect(chain.tailPort).toBe("LightEdit2.state");
        for (const n of chain.nodes) {
            expect(createPass(mockDevice, n.type, n.properties)).toBeInstanceOf(LightEdit);
        }
    });
});
