/**
 * A221 review fix B5: FLIPPass HDR auto-exposure on a black reference must not store non-finite exposure parameters, and
 * getProperties() must round-trip through createPass/setProperties afterwards (reader.number/integer reject Inf/NaN).
 * Also checks that a normal reference still solves and round-trips.
 */

import { Properties, RenderData, ResourceBindFlags, ResourceFormat, type Device } from "@web-falcor/falcor";
import { FLIPPass } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const size = 16;
const n = size * size;

function makeRenderData(device: Device, refData: Float32Array): RenderData {
    const mk = (data?: Float32Array, format = ResourceFormat.RGBA32Float, flags?: number) =>
        device.createTexture2D(size, size, format, 1, 1, data, flags);
    const mkDisplay = () => mk(undefined, ResourceFormat.RGBA8UnormSrgb, ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget);
    return new RenderData(
        new Map([
            ["testImage", mk(refData)],
            ["referenceImage", mk(refData)],
            ["errorMap", mk(undefined, ResourceFormat.RGBA32Float, ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)],
            ["errorMapDisplay", mkDisplay()],
            ["exposureMapDisplay", mkDisplay()],
        ]),
        [size, size],
    );
}

function expectFiniteRoundTrip(device: Device, pass: FLIPPass, label: string): void {
    const props = pass.getProperties().toJSON() as Record<string, number>;
    for (const key of ["startExposure", "stopExposure", "numExposures"]) {
        expectEq(Number.isFinite(props[key]), true, `${label}: ${key} finite (${props[key]})`);
    }
    // Neither construction nor an update from the exported properties may throw.
    const copy = new FLIPPass(device, new Properties(props));
    pass.setProperties(new Properties(props));
    expectEq(JSON.stringify(copy.getProperties().toJSON()), JSON.stringify(props), `${label}: round trip is a fixpoint`);
}

gpuTest("A221.FLIPPass.blackReferenceAutoExposureRoundTrip", async ({ device }) => {
    const black = new Float32Array(n * 4); // RGB = 0, alpha = 0: median and max luminance are 0
    const rd = makeRenderData(device, black);
    const pass = new FLIPPass(device, new Properties({ isHDR: true }));
    const ctx = device.renderContext;
    const before = pass.getExposureParameters();

    // Run several frames so the async luminance readback lands at least once.
    for (let i = 0; i < 5; i++) {
        pass.execute(ctx, rd);
        await new Promise((r) => setTimeout(r, 20));
    }
    const after = pass.getExposureParameters();
    expectEq(after.startExposure, before.startExposure, "black reference keeps startExposure");
    expectEq(after.numExposures, before.numExposures, "black reference keeps numExposures");
    expectEq(Number.isFinite(after.exposureDelta), true, "exposureDelta finite");
    expectFiniteRoundTrip(device, pass, "black reference");
});

gpuTest("A221.FLIPPass.mixedReferenceAutoExposureStillSolves", async ({ device }) => {
    const refData = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) refData.set(i % size < size / 2 ? [4, 4, 4, 1] : [0.5, 0.5, 0.5, 1], i * 4);
    const rd = makeRenderData(device, refData);
    const pass = new FLIPPass(device, new Properties({ isHDR: true }));
    const ctx = device.renderContext;
    for (let i = 0; i < 100 && pass.getExposureParameters().numExposures === 2 && pass.getExposureParameters().startExposure === 0; i++) {
        pass.execute(ctx, rd);
        await new Promise((r) => setTimeout(r, 10));
    }
    expectEq(pass.getExposureParameters().startExposure !== 0, true, "auto exposure solved for a valid reference");
    expectFiniteRoundTrip(device, pass, "mixed reference");
});
