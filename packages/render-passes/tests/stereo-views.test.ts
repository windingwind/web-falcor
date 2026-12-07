/**
 * StereoViews, CPU half: Camera's projection shift (off-axis frustum in the matrices and the ray basis), the stereo rig
 * (eye views, per-eye projection matrices, on-axis disparity) and atomic property updates. The rendered eyes are
 * covered by tests/gpu/suites/stereo-views.gpu.test.ts.
 */

import { describe, expect, it } from "vitest";
import "../src/PathTracer/PathTracer.js";
import { kStubDevice } from "./helpers/propertyContract.js";
import {
    Camera,
    MultiViewSubgraph,
    Properties,
    RenderGraph,
    createPass as createRegisteredPass,
    float3,
    float4,
    mulMatVec,
    poseDerivedViewCamera,
    type Device,
    type float4x4,
} from "@web-falcor/falcor";
import {
    StereoEye,
    StereoProjection,
    StereoViews,
    createStereoEyeViews,
    eyeProjectionShift,
    onAxisDisparityPixels,
    stereoLensOf,
    type StereoRigSettings,
} from "@web-falcor/render-passes";

// Camera matrices are float32: projected NDC coordinates agree with float64 references to about 1e-6.
const kNdcTolerance = 1e-5;
// Pixel columns of a 1920 pixel image from float32 projections.
const kPixelTolerance = 1e-3;
const kImageWidth = 1920;
const kImageHeight = 1080;

const kRig: StereoRigSettings = { interpupillaryDistance: 0.064, convergenceDistance: 2, projection: StereoProjection.OffAxis };

/** A scene camera looking down -z with +y up, at the given focal length. */
function mainCamera(): Camera {
    const camera = new Camera("Main");
    camera.setPosition(new float3(0.25, 1.5, 3));
    camera.setTarget(new float3(0.25, 1.5, -2));
    camera.setUpVector(new float3(0, 1, 0));
    camera.setAspectRatio(kImageWidth / kImageHeight);
    camera.setFocalLength(35);
    return camera;
}

/** The camera of `eye`, posed from `main` exactly as MultiViewSubgraph poses it. */
function eyeCamera(main: Camera, rig: StereoRigSettings, eye: StereoEye): Camera {
    const camera = new Camera(`Eye${eye}`);
    poseDerivedViewCamera(camera, main, createStereoEyeViews(rig, stereoLensOf(main))[eye]!);
    return camera;
}

/** NDC (x, y) of a world point. */
function projectToNdc(viewProj: float4x4, point: readonly [number, number, number]): [number, number] {
    const clip = mulMatVec(viewProj, new float4(point[0], point[1], point[2], 1));
    return [clip.x / clip.w, clip.y / clip.w];
}

function bitsOf(matrix: float4x4): number[] {
    return [...new Uint32Array(matrix.data.buffer, matrix.data.byteOffset, 16)];
}

describe("Camera projection shift", () => {
    it("moves projected points by the shift in NDC and leaves depth alone", () => {
        const symmetric = mainCamera();
        const shifted = mainCamera();
        shifted.setProjectionShift(0.125, -0.0625);
        const points: [number, number, number][] = [
            [0.25, 1.5, -1],
            [1.1, 0.4, -4],
            [-2, 2.5, -10],
        ];
        for (const point of points) {
            const [x, y] = projectToNdc(symmetric.getViewProjMatrix(), point);
            const [shiftedX, shiftedY] = projectToNdc(shifted.getViewProjMatrix(), point);
            expect(shiftedX - x).toBeCloseTo(0.125, 5);
            expect(shiftedY - y).toBeCloseTo(-0.0625, 5);
        }
        // Rows 2 and 3 (depth and w) are those of the symmetric projection.
        const shiftedProjection = shifted.getProjMatrix().data;
        expect([...shiftedProjection.slice(8)]).toEqual([...symmetric.getProjMatrix().data.slice(8)]);
    });

    it("shifts the ray basis with the raster projection, for pinhole rays through any pixel", () => {
        const camera = mainCamera();
        camera.setProjectionShift(-0.2, 0.05);
        const data = camera.getData();
        for (const [u, v] of [
            [0, 0],
            [0.7, -0.3],
            [-0.9, 0.95],
        ] as const) {
            // Camera.slang: the ray through NDC (u, v) is u * cameraU + v * cameraV + cameraW.
            const direction = [0, 1, 2].map(
                (axis) => u * data.cameraU.toArray()[axis]! + v * data.cameraV.toArray()[axis]! + data.cameraW.toArray()[axis]!,
            );
            const position = data.posW.toArray();
            const point: [number, number, number] = [0, 1, 2].map((axis) => position[axis]! + 0.37 * direction[axis]!) as [
                number,
                number,
                number,
            ];
            const [x, y] = projectToNdc(camera.getViewProjMatrix(), point);
            expect(Math.abs(x - u)).toBeLessThan(kNdcTolerance);
            expect(Math.abs(y - v)).toBeLessThan(kNdcTolerance);
        }
    });

    it("is bitwise the upstream camera without a shift, also after a shift was removed", () => {
        const reference = mainCamera();
        const camera = mainCamera();
        camera.setProjectionShift(0.3, 0.1);
        camera.getData();
        camera.setProjectionShift(0, 0);
        const [expected, actual] = [reference.getData(), camera.getData()];
        for (const name of ["viewMat", "projMat", "viewProjMat", "viewProjMatNoJitter", "invViewProj"] as const) {
            expect(bitsOf(actual[name]), name).toEqual(bitsOf(expected[name]));
        }
        expect(actual.cameraW.toArray()).toEqual(expected.cameraW.toArray());
    });
});

describe("Stereo rig", () => {
    it("puts both eyes at the scene camera at zero interpupillary distance, in every projection", () => {
        const main = mainCamera();
        for (const projection of [StereoProjection.OffAxis, StereoProjection.ToeIn, StereoProjection.Parallel]) {
            const rig: StereoRigSettings = { ...kRig, interpupillaryDistance: 0, projection };
            for (const eye of [StereoEye.Left, StereoEye.Right]) {
                const camera = eyeCamera(main, rig, eye);
                expect(bitsOf(camera.getViewMatrix())).toEqual(bitsOf(main.getViewMatrix()));
                expect(bitsOf(camera.getProjMatrix())).toEqual(bitsOf(main.getProjMatrix()));
            }
        }
    });

    it("gives off-axis eyes the asymmetric frusta that share the scene camera's window at the convergence distance", () => {
        const main = mainCamera();
        const lens = stereoLensOf(main);
        const tanHalfFovX = Math.tan(main.getFovY() / 2) * main.getAspectRatio();
        const halfSeparation = kRig.interpupillaryDistance / 2;
        for (const eye of [StereoEye.Left, StereoEye.Right]) {
            // The eye sits at side * IPD/2; the shared window [-C tan, C tan] at distance C, seen from the eye, spans
            // [l, r] = [-C tan - side * IPD/2, C tan - side * IPD/2]. glFrustum's third column entry is (r + l) / (r - l).
            const side = eye === StereoEye.Left ? -1 : 1;
            const windowLeft = -kRig.convergenceDistance * tanHalfFovX - side * halfSeparation;
            const windowRight = kRig.convergenceDistance * tanHalfFovX - side * halfSeparation;
            const expectedColumn = (windowRight + windowLeft) / (windowRight - windowLeft);
            const projection = eyeCamera(main, kRig, eye).getProjMatrix();
            expect(Math.abs(projection.get(0, 2) - expectedColumn)).toBeLessThan(1e-7);
            expect(projection.get(0, 0)).toBe(main.getProjMatrix().get(0, 0));
            expect(projection.get(1, 1)).toBe(main.getProjMatrix().get(1, 1));
            expect(projection.get(1, 2)).toBe(0);
            expect(eyeProjectionShift(kRig, lens, eye)).toBeCloseTo(-expectedColumn, 12);
        }
    });

    it("toes the eyes in towards the convergence point and keeps symmetric frusta", () => {
        const main = mainCamera();
        const rig: StereoRigSettings = { ...kRig, projection: StereoProjection.ToeIn };
        const convergencePoint: [number, number, number] = [0.25, 1.5, 3 - rig.convergenceDistance];
        for (const eye of [StereoEye.Left, StereoEye.Right]) {
            const camera = eyeCamera(main, rig, eye);
            const [x, y] = projectToNdc(camera.getViewProjMatrix(), convergencePoint);
            expect(Math.abs(x)).toBeLessThan(kNdcTolerance);
            expect(Math.abs(y)).toBeLessThan(kNdcTolerance);
            expect(camera.getProjMatrix().get(0, 2)).toBe(0);
        }
    });

    it("projects a point on the rig axis with the disparity of the rig formula (Parallel: baseline * focal / depth)", () => {
        const main = mainCamera();
        const lens = stereoLensOf(main);
        const focalPixels = kImageWidth / (2 * Math.tan(main.getFovY() / 2) * main.getAspectRatio());
        for (const projection of [StereoProjection.OffAxis, StereoProjection.ToeIn, StereoProjection.Parallel]) {
            const rig: StereoRigSettings = { ...kRig, projection };
            for (const depth of [0.8, 2, 7.5]) {
                const point: [number, number, number] = [0.25, 1.5, 3 - depth];
                const column = (eye: StereoEye): number => {
                    const [x] = projectToNdc(eyeCamera(main, rig, eye).getViewProjMatrix(), point);
                    return ((x + 1) / 2) * kImageWidth;
                };
                const disparity = column(StereoEye.Left) - column(StereoEye.Right);
                expect(Math.abs(disparity - onAxisDisparityPixels(rig, lens, kImageWidth, depth))).toBeLessThan(kPixelTolerance);
            }
        }
        const parallel: StereoRigSettings = { ...kRig, projection: StereoProjection.Parallel };
        expect(onAxisDisparityPixels(parallel, lens, kImageWidth, 4)).toBeCloseTo((kRig.interpupillaryDistance * focalPixels) / 4, 9);
        expect(onAxisDisparityPixels(kRig, lens, kImageWidth, kRig.convergenceDistance)).toBe(0);
    });
});

describe("MultiViewSubgraph.setViews", () => {
    it("replaces views of the same count after validating them, and rejects a different count", () => {
        const lens = stereoLensOf(mainCamera());
        const subgraph = new MultiViewSubgraph({} as Device, {
            views: createStereoEyeViews(kRig, lens),
            width: 8,
            height: 8,
            channels: { color: "G.posW" },
            buildGraph: (device) => new RenderGraph(device, "unused"),
            maxBytes: 1,
        });
        const wider = createStereoEyeViews({ ...kRig, interpupillaryDistance: 0.5 }, lens);
        subgraph.setViews(wider);
        expect(subgraph.views[StereoEye.Right]!.offset).toEqual([0.25, 0, 0]);
        expect(() => subgraph.setViews(wider.slice(0, 1))).toThrow(/needs 2 views/);
        expect(() => subgraph.setViews([wider[0]!, { ...wider[1]!, projectionShift: [Number.NaN, 0] }])).toThrow(/projectionShift/);
        expect(subgraph.views[StereoEye.Right]!.offset).toEqual([0.25, 0, 0]);
    });
});

describe("StereoViews properties", () => {
    // Properties need no GPU: the pass allocates on its first execute.
    const createPass = (properties: Record<string, unknown> = {}): StereoViews =>
        new StereoViews({} as Device, new Properties(properties as never));

    it("defaults to a 64 mm off-axis rig converging at 2 m, and round-trips its properties by name", () => {
        const pass = createPass();
        expect(pass.getProperties().toJSON()).toEqual({
            interpupillaryDistance: 0.064,
            convergenceDistance: 2,
            projection: "OffAxis",
            outputFormat: "RGBA32Float",
            viewBudgetMiB: 1024,
            eyePipeline: "RasterLit",
            rngMode: "WorldSpace",
            worldRngQuantizeScale: 1,
        });
        const configured = createPass({
            projection: "ToeIn",
            outputFormat: "RGBA8Unorm",
            interpupillaryDistance: 0.1,
            eyePipeline: "PathTraced",
            rngMode: "ScreenSpace",
            worldRngQuantizeScale: 1.5,
        });
        expect(createPass(configured.getProperties().toJSON()).getProperties().toJSON()).toEqual(configured.getProperties().toJSON());
    });

    it("rejects an update with one invalid value as a whole", () => {
        const pass = createPass({ interpupillaryDistance: 0.05 });
        const before = pass.getProperties().toJSON();
        expect(() => pass.setProperties(new Properties({ interpupillaryDistance: 0.2, convergenceDistance: 0 }))).toThrow(
            /convergenceDistance/,
        );
        expect(() => pass.setProperties(new Properties({ interpupillaryDistance: 0.2, projection: 1 }))).toThrow(/one of OffAxis/);
        expect(() => pass.setProperties(new Properties({ interpupillaryDistance: 0.2, eyeSeparation: 0.1 }))).toThrow(
            /unknown property 'eyeSeparation'/,
        );
        expect(() => pass.setProperties(new Properties({ outputFormat: "RGBA16Unorm" }))).toThrow(/outputFormat/);
        expect(() => pass.setProperties(new Properties({ eyePipeline: "InvalidPreset" }))).toThrow(/eyePipeline/);
        expect(() => pass.setProperties(new Properties({ rngMode: "PixelSpace" }))).toThrow(/rngMode/);
        expect(() => pass.setProperties(new Properties({ worldRngQuantizeScale: 0.1 }))).toThrow(/worldRngQuantizeScale/);
        expect(() => pass.setProperties(new Properties({ worldRngQuantizeScale: 8.0 }))).toThrow(/worldRngQuantizeScale/);
        expect(pass.getProperties().toJSON()).toEqual(before);
    });

    it("PathTracer rejects cameraShutter + rngMode='WorldSpace' atomically without mutating state", () => {
        expect(() => createRegisteredPass(kStubDevice, "PathTracer", new Properties({ cameraShutter: true, rngMode: "WorldSpace" }))).toThrow(
            /cameraShutter.*WorldSpace/,
        );
        const pt = createRegisteredPass(kStubDevice, "PathTracer", new Properties({ rngMode: "WorldSpace" }));
        const before = pt.getProperties().toJSON();
        expect(() => pt.setProperties(new Properties({ cameraShutter: true }))).toThrow(/cameraShutter.*WorldSpace/);
        expect(pt.getProperties().toJSON()).toEqual(before);
    });
});
