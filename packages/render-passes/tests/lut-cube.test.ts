import { describe, expect, it } from "vitest";
import { Properties, createPass, type Device } from "@web-falcor/falcor";
import { Lut, parseCubeLut, sampleCubeLutCpu } from "../src/index.js";

const kStubDevice = {} as Device;

// 2x2x2 .cube LUT that swaps R <-> B and preserves G.
const kSwapRB2x2x2 = `
# Simple 2x2x2 channel-swap LUT
TITLE "Swap RB"
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
LUT_3D_SIZE 2
0 0 0
0 0 1
0 1 0
0 1 1
1 0 0
1 0 1
1 1 0
1 1 1
`.trim();

describe("A428 Lut: .cube 3D LUT parsing, CPU reference, and Lut pass contract", () => {
    it("parses valid .cube 3D LUTs and trilinearly interpolates accurately", () => {
        const lut = parseCubeLut(kSwapRB2x2x2);
        expect(lut.title).toBe("Swap RB");
        expect(lut.size).toBe(2);
        expect(lut.domainMin).toEqual([0, 0, 0]);
        expect(lut.domainMax).toEqual([1, 1, 1]);
        expect(lut.data.length).toBe(2 * 2 * 2 * 4);

        const out = sampleCubeLutCpu(lut, [0.2, 0.4, 0.8]);
        expect(out[0]).toBeCloseTo(0.8, 6);
        expect(out[1]).toBeCloseTo(0.4, 6);
        expect(out[2]).toBeCloseTo(0.2, 6);
    });

    it("rejects malformed .cube files (1D LUT, unknown keyword, bad count, inverted domain)", () => {
        expect(() => parseCubeLut("")).toThrow(/non-empty/i);
        expect(() => parseCubeLut("LUT_1D_SIZE 16\n0 0 0")).toThrow(/LUT_1D_SIZE/i);
        expect(() => parseCubeLut("LUT_3D_SIZE 2\nUNKNOWN_KEY 1\n0 0 0")).toThrow(/unknown keyword/i);
        expect(() => parseCubeLut("LUT_3D_SIZE 2\n0 0 0\n1 1 1")).toThrow(/expected 8 RGB entries/i);
        expect(() => parseCubeLut("LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\nDOMAIN_MAX 0.5 1 1\n" + "0 0 0\n".repeat(8))).toThrow(/DOMAIN_MAX/i);
    });

    it("Lut pass validates cubeData/cubeFile atomically, rejects unknown keys & conflicting params, and round-trips", () => {
        const pass = createPass(kStubDevice, "Lut", new Properties({ cubeData: kSwapRB2x2x2, strength: 0.75 })) as Lut;
        const props = pass.getProperties();
        expect(props.get("cubeData")).toBe(kSwapRB2x2x2);
        expect(props.get("strength")).toBe(0.75);
        expect(props.has("cubeFile")).toBe(false);

        // Round-trip via createPass(getProperties()).
        const rt = createPass(kStubDevice, "Lut", props);
        expect(rt.getProperties().toJSON()).toEqual(props.toJSON());

        // Atomic failure: invalid cubeData or conflicting cubeFile+cubeData or unknown key leaves previous state intact.
        const before = pass.getProperties().toJSON();
        expect(() => pass.setProperties(new Properties({ strength: 0.1, cubeData: "LUT_3D_SIZE 2\n0 0 0" }))).toThrow(/expected 8 RGB entries/i);
        expect(pass.getProperties().toJSON()).toEqual(before);

        expect(() => pass.setProperties(new Properties({ cubeFile: "luts/a.cube" }))).toThrow(/either 'cubeFile' or 'cubeData'/i);
        expect(pass.getProperties().toJSON()).toEqual(before);

        expect(() => pass.setProperties(new Properties({ strength: 0.2, bogusKey: 1 }))).toThrow(/unknown property 'bogusKey'/i);
        expect(pass.getProperties().toJSON()).toEqual(before);

        // Clearing cubeData and setting cubeFile succeeds cleanly.
        pass.setProperties(new Properties({ cubeData: "", cubeFile: "luts/custom.cube" }));
        expect(pass.getProperties().get("cubeFile")).toBe("luts/custom.cube");
        expect(pass.getProperties().has("cubeData")).toBe(false);
    });

    it("A444: Lut accepts cinematic, golden, and neutral built-in presets and rejects unknown names", () => {
        for (const name of ["cinematic", "golden", "neutral"] as const) {
            const p = createPass(kStubDevice, "Lut", new Properties({ name, strength: 0.9 })) as Lut;
            expect(p.getProperties().get("name")).toBe(name);
            expect(p.getProperties().get("strength")).toBe(0.9);
        }
        expect(() => createPass(kStubDevice, "Lut", new Properties({ name: "nonexistent_look" }))).toThrow(/expected one of/);
    });
});
