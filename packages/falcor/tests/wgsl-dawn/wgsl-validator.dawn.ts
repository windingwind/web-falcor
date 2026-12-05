/**
 * A253: Dawn controls for the WGSL validator (Tint, CPU adapter). NOT in the default vitest glob (the NEMO/VP landing runs vitest
 * on every package, and Dawn + lavapipe exist only in the vp01 runner): run with `npm run test:wgsl` in packages/falcor
 * (env: docs/a253-wgsl-validator.md). Without Dawn or a CPU adapter these FAIL, never skip.
 */

import { describe, expect, it } from "vitest";
import { fixupWgsl } from "../../src/Core/Program/WgslFixups.js";
import { WgslBatch } from "../helpers/wgsl-validator.js";

const kGood = "@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>; @compute @workgroup_size(1) fn main() { textureStore(t, vec2u(0), vec4f(1)); }";
// A196's Resolve: textureLoad on a write-only storage texture, which only the GPU rejected before this check.
const kA196 = "@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>; @compute @workgroup_size(1) fn main() { let v = textureLoad(t, vec2u(0)); textureStore(t, vec2u(1), v); }";
// Slang keeps '@interpolate' on an internal copy of a varying struct (no @location): production's fixupWgsl strips it.
const kInterpolate = [
    "struct VsOut { @builtin(position) pos: vec4f, @location(0) @interpolate(perspective) uv: vec2f, }",
    "struct Copy {",
    "    @interpolate(perspective) uv: vec2f,",
    "}",
    "@vertex fn vs() -> VsOut { var o: VsOut; o.pos = vec4f(0); o.uv = vec2f(0); return o; }",
].join("\n");

describe("WGSL validator (Tint via Dawn, CPU adapter)", () => {
    let hashes: Record<"good" | "a196" | "interpolate" | "fixed", string>;
    let result: Awaited<ReturnType<WgslBatch["run"]>>;
    it("validates a batch on a CPU adapter", async () => {
        const batch = new WgslBatch();
        hashes = { good: batch.add(kGood), a196: batch.add(kA196), interpolate: batch.add(kInterpolate), fixed: batch.add(fixupWgsl(kInterpolate)) };
        result = await batch.run();
        expect(result.adapter).toMatch(/llvmpipe|lavapipe/i);
        expect(result.validated).toBe(4);
    });
    it("accepts valid WGSL", () => {
        expect(result.errors.get(hashes.good)).toBeUndefined();
    });
    it("rejects A196's textureLoad on a write-only storage texture, with a line and the Tint message", () => {
        const errors = result.errors.get(hashes.a196)!;
        expect(errors).toHaveLength(1);
        expect(errors[0]).toMatch(/^1:\d+ no matching call to 'textureLoad\(texture_storage_2d<rgba8unorm, write>/);
    });
    it("rejects '@interpolate' without '@location' as emitted, and accepts it after production's fixupWgsl", () => {
        expect(result.errors.get(hashes.interpolate)!.join("\n")).toContain("'@interpolate' can only be used with '@location'");
        expect(result.errors.get(hashes.fixed)).toBeUndefined();
    });
});
