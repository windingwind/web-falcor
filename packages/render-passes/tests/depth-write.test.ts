/**
 * DepthWrite on the CPU: the engine's depth convention, the view depth <-> NDC depth conversions (the float32 reference
 * of DepthWrite.cs.slang), the per-source background and range rules, and atomic property updates.
 */
import { describe, expect, it } from "vitest";
import { Camera, Properties, float3, type Device } from "@web-falcor/falcor";
import {
    DepthWrite,
    DepthWriteSource,
    depthProjectionFromCamera,
    fitDepthRange,
    kBackgroundDepth,
    ndcFromViewDepth,
    resolveClipPosition,
    resolveNdcDepth,
    resolveViewDepth,
    viewDepthFromNdc,
    type DepthProjection,
} from "../src/index.js";

// The engine camera's default depth range (Camera.ts).
const kNear = 0.1;
const kFar = 1000;
// float32 machine epsilon (2^-23).
const kFloatEpsilon = 2 ** -23;

function makeProjection(near = kNear, far = kFar): DepthProjection {
    const camera = new Camera();
    camera.setPosition(new float3(0, 1, 4));
    camera.setTarget(new float3(0, 0.5, 0));
    camera.setDepthRange(near, far);
    return depthProjectionFromCamera(camera);
}

/** float32 values spaced by `factor` from `from` up to (excluding) `to`. */
function geometricSamples(from: number, to: number, factor: number): number[] {
    const samples: number[] = [];
    for (let value = from; value < to; value *= factor) samples.push(Math.fround(value));
    return samples;
}

/** The pass touches the device only in execute(); property handling needs none. */
const kNoDevice = {} as Device;

describe("DepthWrite conversions", () => {
    const projection = makeProjection();

    it("uses standard Z: near plane 0, far plane 1, nearer is smaller", () => {
        expect(projection.depthScale).toBeCloseTo(kFar / (kNear - kFar), 6);
        expect(projection.depthOffset).toBeCloseTo((-kFar * kNear) / (kFar - kNear), 6);
        expect(ndcFromViewDepth(projection.nearZ, projection)).toBeCloseTo(0, 6);
        expect(ndcFromViewDepth(Math.fround(kFar), projection)).toBeCloseTo(1, 6);
        let previous = -Infinity;
        for (const viewDepth of geometricSamples(kNear, kFar, 1.01)) {
            const ndcDepth = ndcFromViewDepth(viewDepth, projection);
            expect(ndcDepth).toBeGreaterThanOrEqual(previous);
            previous = ndcDepth;
        }
    });

    it("round-trips view depth through NDC within 4 eps x depth / near (relative)", () => {
        // dd/d = dz x d / |m23| and |m23| is about near: the float32 NDC step limits the precision far from the camera.
        for (const viewDepth of geometricSamples(kNear, kFar, 1.003)) {
            const back = viewDepthFromNdc(ndcFromViewDepth(viewDepth, projection), projection);
            const relativeError = Math.abs(back - viewDepth) / viewDepth;
            expect(relativeError).toBeLessThanOrEqual((4 * kFloatEpsilon * viewDepth) / kNear);
        }
    });

    it("round-trips NDC depth through view depth within 4 float32 steps of 1", () => {
        for (let step = 0; step < 4096; step++) {
            const ndcDepth = Math.fround(step / 4096);
            const back = ndcFromViewDepth(viewDepthFromNdc(ndcDepth, projection), projection);
            expect(Math.abs(back - ndcDepth)).toBeLessThanOrEqual(4 * kFloatEpsilon);
        }
    });

    it("matches the clip-space depth of a projected point", () => {
        // clip z / clip w of perspective() at view depth d is the NDC depth of d.
        const clipZ = (viewDepth: number) => projection.depthScale * -viewDepth + projection.depthOffset;
        for (const viewDepth of [0.5, 2, 7.25, 40]) {
            expect(ndcFromViewDepth(viewDepth, projection)).toBeCloseTo(clipZ(viewDepth) / viewDepth, 6);
        }
    });
});

describe("DepthWrite sources", () => {
    const projection = makeProjection();

    it("LinearViewDepth: passes the view depth through and turns non-positive or non-finite values into background", () => {
        const viewDepth = Math.fround(3.7);
        const resolved = resolveViewDepth(viewDepth, projection);
        expect(Object.is(resolved.viewDepth, viewDepth)).toBe(true);
        expect(resolved.ndcDepth).toBe(ndcFromViewDepth(viewDepth, projection));
        for (const invalid of [0, -0, -2, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
            expect(resolveViewDepth(invalid, projection)).toEqual(kBackgroundDepth);
        }
    });

    it("LinearViewDepth: clamps in front of the near plane and drops depths beyond the far plane", () => {
        expect(resolveViewDepth(Math.fround(0.05), projection)).toEqual({ ndcDepth: 0, viewDepth: projection.nearZ });
        expect(resolveViewDepth(2 * kFar, projection)).toEqual(kBackgroundDepth);
    });

    it("NdcDepth: passes NDC depth in [0, 1) through bit for bit; 1 and beyond are background", () => {
        for (const ndcDepth of [0, Math.fround(0.25), Math.fround(0.999), Math.fround(1 - kFloatEpsilon / 2)]) {
            const resolved = resolveNdcDepth(ndcDepth, projection);
            expect(Object.is(resolved.ndcDepth, ndcDepth)).toBe(true);
            expect(resolved.viewDepth).toBe(viewDepthFromNdc(ndcDepth, projection));
        }
        for (const background of [1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
            expect(resolveNdcDepth(background, projection)).toEqual(kBackgroundDepth);
        }
        expect(resolveNdcDepth(-0.25, projection)).toEqual({ ndcDepth: 0, viewDepth: projection.nearZ });
    });

    it("VBuffer: NDC depth is clip z / clip w, view depth is clip w, points behind the eye are background", () => {
        const resolved = resolveClipPosition(Math.fround(4.5), Math.fround(4.6), projection);
        expect(resolved).toEqual({ ndcDepth: Math.fround(4.5 / 4.6), viewDepth: Math.fround(4.6) });
        expect(resolveClipPosition(0.5, 0, projection)).toEqual(kBackgroundDepth);
        expect(resolveClipPosition(0.5, -1, projection)).toEqual(kBackgroundDepth);
    });

    it("background is far-plane NDC depth and infinite view depth", () => {
        expect(kBackgroundDepth).toEqual({ ndcDepth: 1, viewDepth: Number.POSITIVE_INFINITY });
        expect(fitDepthRange(1, 5, projection)).toEqual(kBackgroundDepth);
    });
});

describe("DepthWrite properties", () => {
    it("defaults to LinearViewDepth and selects the source by name", () => {
        const pass = new DepthWrite(kNoDevice, new Properties({}));
        expect(pass.source).toBe(DepthWriteSource.LinearViewDepth);
        pass.setProperties(new Properties({ source: "VBuffer" }));
        expect(pass.source).toBe(DepthWriteSource.VBuffer);
        expect(pass.getProperties().toJSON()).toEqual({ source: "VBuffer" });
    });

    it("rejects invalid updates atomically and round-trips its properties", () => {
        const pass = new DepthWrite(kNoDevice, new Properties({ source: "NdcDepth" }));
        expect(() => pass.setProperties(new Properties({ source: "ReversedZ" }))).toThrow(
            "DepthWrite: property 'source' must be one of LinearViewDepth, NdcDepth, VBuffer, got \"ReversedZ\"",
        );
        expect(() => pass.setProperties(new Properties({ source: 2 }))).toThrow(/property 'source'/);
        expect(() => pass.setProperties(new Properties({ source: "VBuffer", clearDepth: 0 }))).toThrow(/unknown property 'clearDepth'/);
        expect(pass.source).toBe(DepthWriteSource.NdcDepth);
        pass.setProperties(pass.getProperties());
        expect(pass.source).toBe(DepthWriteSource.NdcDepth);
    });
});
