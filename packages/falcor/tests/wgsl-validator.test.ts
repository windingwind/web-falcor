/**
 * A253: controls for the WGSL validation in the all-shader CPU check (tests/shader-programs-compile.test.ts).
 * The validator tests need Dawn (see helpers/wgsl-validator.ts); they fail, never skip, without it.
 */

import { describe, expect, it } from "vitest";
import { fixupWgsl } from "../src/Core/Program/WgslFixups.js";
import { WgslBatch } from "./helpers/wgsl-validator.js";
import { classifyWgslErrors, normaliseWgslMessage, type KnownWgslFailure } from "./helpers/wgsl-known-failures.js";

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

describe("known WGSL failures (classifyWgslErrors)", () => {
    const entry = (over: Partial<KnownWgslFailure> = {}): KnownWgslFailure => ({
        program: "A.cs.slang:main",
        message: "texture_storage_Nd<rNfloat, read_write> cannot be used as an element type of an array",
        owner: "uni-engine",
        reason: "by design",
        expires: null,
        ...over,
    });
    const found = (error: string, ds = 1) => ({ program: "A.cs.slang:main", defineSet: ds, error });
    const arrayError = "12:3 texture_storage_2d<r32float, read_write> cannot be used as an element type of an array";

    it("normalises line numbers and digits", () => {
        expect(normaliseWgslMessage(arrayError)).toBe(entry().message);
    });
    it("a listed error is accepted, whatever the define set", () => {
        expect(classifyWgslErrors([found(arrayError, 313), found(arrayError, 315)], [entry()], "2026-12-05")).toEqual({ unexpected: [], stale: [], expired: [] });
    });
    it("an error that is not listed is unexpected, with its program, define set and text", () => {
        const r = classifyWgslErrors([found("4:1 no matching call to 'textureLoad(...)'", 7)], [], "2026-12-05");
        expect(r.unexpected).toEqual(["A.cs.slang:main [define set 7]: 4:1 no matching call to 'textureLoad(...)'"]);
    });
    it("the same message in another program is unexpected", () => {
        const other = { program: "B.cs.slang:main", defineSet: 1, error: arrayError };
        expect(classifyWgslErrors([other], [entry()], "2026-12-05").unexpected).toHaveLength(1);
    });
    it("a listed entry that no longer fails is stale", () => {
        const r = classifyWgslErrors([], [entry()], "2026-12-05");
        expect(r.stale).toEqual(["A.cs.slang:main: 'texture_storage_Nd<rNfloat, read_write> cannot be used as an element type of an array' no longer fails (owner uni-engine): remove the entry"]);
    });
    it("an entry past its expiry fails, one on its expiry day does not", () => {
        expect(classifyWgslErrors([found(arrayError)], [entry({ expires: "2026-12-01" })], "2026-12-05").expired).toHaveLength(1);
        expect(classifyWgslErrors([found(arrayError)], [entry({ expires: "2026-12-05" })], "2026-12-05").expired).toEqual([]);
    });
});
