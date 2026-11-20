/**
 * Derived views (MultiViewSubgraph's CPU half): cube face bases, view poses relative to a main camera, the cameras
 * posed from them, and validation. The GPU behaviour (rendering, camera swap and restore, per-view history, resource
 * ownership) is covered by tests/gpu/suites/multi-view-subgraph.gpu.test.ts.
 */

import { describe, expect, it } from "vitest";
import type { Device } from "../src/Core/API/Device.js";
import { Profiler } from "../src/Core/API/Profiler.js";
import type { RenderContext } from "../src/Core/API/RenderContext.js";
import { RenderGraph } from "../src/RenderGraph/RenderGraph.js";
import { RenderPass } from "../src/RenderGraph/RenderPass.js";
import { RenderPassReflection } from "../src/RenderGraph/RenderPassReflection.js";
import { Camera } from "../src/Scene/Camera/Camera.js";
import { float3, float4 } from "../src/Utils/Math/Vector.js";
import { mulMatVec } from "../src/Utils/Math/Matrix.js";
import {
    CubeFace,
    createCubeFaceViews,
    cubeFaceTanHalfFov,
    deriveViewPose,
    kCubeFaceBases,
    poseDerivedViewCamera,
    validateDerivedViews,
    type CameraPose,
    type DerivedView,
    type Vector3,
} from "../src/RenderGraph/DerivedViews.js";

// Projections go through Camera's float32 matrices: device coordinates agree to about 1e-6.
const kProjectionTolerance = 1e-5;

const dot = (a: Vector3, b: Vector3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vector3, b: Vector3): Vector3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const subtract = (a: Vector3, b: Vector3): Vector3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const normalize = (v: Vector3): Vector3 => {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
};

/** A main camera looking down -z with +y up: its frame is the world frame. */
const kAxisAlignedMain: CameraPose = { position: [0.25, 1.5, -2], target: [0.25, 1.5, -7], up: [0, 1, 0] };
/** A main camera yawed, pitched and rolled away from the world axes. */
const kTiltedMain: CameraPose = { position: [1, 2, 3], target: [-2, 1.2, -1], up: [0.2, 1, 0.1] };

/** Unit directions spread over the sphere (golden-angle spiral), deterministic. */
function sphereDirections(count: number): Vector3[] {
    const golden = Math.PI * (3 - Math.sqrt(5));
    return Array.from({ length: count }, (_, i) => {
        const y = 1 - (2 * (i + 0.5)) / count;
        const radius = Math.sqrt(1 - y * y);
        return [radius * Math.cos(golden * i), y, radius * Math.sin(golden * i)] as Vector3;
    });
}

/** The basis of the main camera, rebuilt independently of DerivedViews: right, up, forward. */
function mainBasis(pose: CameraPose): { right: Vector3; up: Vector3; forward: Vector3 } {
    const forward = normalize(subtract(pose.target, pose.position));
    const right = normalize(cross(forward, pose.up));
    return { right, up: cross(right, forward), forward };
}

function cameraFromPose(pose: CameraPose): Camera {
    const camera = new Camera();
    camera.setPosition(new float3(...pose.position));
    camera.setTarget(new float3(...pose.target));
    camera.setUpVector(new float3(...pose.up));
    return camera;
}

describe("cube face bases", () => {
    it("are orthonormal, right-handed like Camera (right = forward x up) and follow the +X..-Z order", () => {
        kCubeFaceBases.forEach(({ forward, up, right }) => {
            for (const axis of [forward, up, right]) expect(dot(axis, axis)).toBe(1);
            expect(dot(forward, up)).toBe(0);
            // + 0 turns the -0 a cross product can produce into +0.
            expect(cross(forward, up).map((component) => component + 0)).toEqual(right);
        });
        expect(kCubeFaceBases[CubeFace.PositiveX]!.forward).toEqual([1, 0, 0]);
        expect(kCubeFaceBases[CubeFace.NegativeZ]!.forward).toEqual([0, 0, -1]);
        // The front face is the main camera itself: same right and up.
        expect(kCubeFaceBases[CubeFace.NegativeZ]!.right).toEqual([1, 0, 0]);
        expect(kCubeFaceBases[CubeFace.NegativeZ]!.up).toEqual([0, 1, 0]);
    });

    it("tile the sphere: every direction lies inside the 90 degree frustum of the face of its largest axis", () => {
        for (const direction of sphereDirections(2000)) {
            const containing = kCubeFaceBases.filter(({ forward, up, right }) => {
                const depth = dot(direction, forward);
                return depth > 0 && Math.abs(dot(direction, right) / depth) <= 1 && Math.abs(dot(direction, up) / depth) <= 1;
            });
            expect(containing.length).toBe(1);
            const axis = [0, 1, 2].reduce((best, candidate) =>
                Math.abs(direction[candidate]!) > Math.abs(direction[best]!) ? candidate : best,
            );
            const face = 2 * axis + (direction[axis]! < 0 ? 1 : 0);
            expect(containing[0]).toBe(kCubeFaceBases[face]);
        }
    });
});

describe("cube face views", () => {
    it("are six square 90 degree views by default", () => {
        const views = createCubeFaceViews();
        expect(views.map((view) => view.name)).toEqual(["+X", "-X", "+Y", "-Y", "+Z", "-Z"]);
        for (const view of views) {
            expect(view.fovYDegrees).toBeCloseTo(90, 12);
            expect(view.aspectRatio).toBe(1);
        }
        expect(() => validateDerivedViews(views)).not.toThrow();
    });

    it("widen by a guard band so the inner pixels cover exactly 90 degrees", () => {
        const resolution = 512;
        const guardBandPixels = 2;
        const tanHalfFov = cubeFaceTanHalfFov(resolution, guardBandPixels);
        expect(tanHalfFov).toBe(512 / 508);
        const [view] = createCubeFaceViews(tanHalfFov);
        expect(Math.tan((view!.fovYDegrees * Math.PI) / 360)).toBeCloseTo(tanHalfFov, 12);
        expect(() => cubeFaceTanHalfFov(4, 2)).toThrow(/resolution > 2 \* guardBandPixels/);
        expect(() => cubeFaceTanHalfFov(64.5, 1)).toThrow();
        expect(() => createCubeFaceViews(0.5)).toThrow(/tanHalfFov must be >= 1/);
    });
});

describe("derived view poses", () => {
    it("of an axis-aligned main camera are exactly the hand-written face poses (bitwise, positive zeros)", () => {
        const position = kAxisAlignedMain.position;
        createCubeFaceViews().forEach((view, face) => {
            const pose = deriveViewPose(kAxisAlignedMain, view);
            const basis = kCubeFaceBases[face]!;
            const expectedTarget = [0, 1, 2].map((axis) => position[axis]! + basis.forward[axis]!);
            expect(pose.position).toEqual(position);
            pose.target.forEach((value, axis) => expect(Object.is(value, expectedTarget[axis]! + 0)).toBe(true));
            pose.up.forEach((value, axis) => expect(Object.is(value, basis.up[axis]! + 0)).toBe(true));
        });
    });

    it("of a tilted main camera keep the view's local direction, up and offset in the main camera's frame", () => {
        const { right, up, forward } = mainBasis(kTiltedMain);
        const view: DerivedView = {
            name: "portal",
            forward: [1, 0.5, -2],
            up: [0, 1, 0.2],
            offset: [0.3, -0.1, 0.5],
            fovYDegrees: 50,
            aspectRatio: 2,
        };
        const pose = deriveViewPose(kTiltedMain, view);
        // Local coordinates of a world vector: (right, up, back) components.
        const toLocal = (v: Vector3): Vector3 => [dot(v, right), dot(v, up), -dot(v, forward)];
        const localOffset = toLocal(subtract(pose.position, kTiltedMain.position));
        const localForward = toLocal(subtract(pose.target, pose.position));
        const localUp = toLocal(pose.up);
        localOffset.forEach((value, axis) => expect(value).toBeCloseTo(view.offset![axis]!, 12));
        normalize(view.forward).forEach((value, axis) => expect(localForward[axis]).toBeCloseTo(value, 12));
        normalize(view.up).forEach((value, axis) => expect(localUp[axis]).toBeCloseTo(value, 12));
    });
});

describe("derived view cameras", () => {
    it("take the view's field of view, aspect ratio and depth range and leave the main camera untouched", () => {
        const main = cameraFromPose(kTiltedMain);
        main.setDepthRange(0.05, 250);
        main.setApertureRadius(0.02);
        const mainKey = main.getChangeKey();
        const mainData = JSON.stringify(main.getData());

        const camera = new Camera();
        poseDerivedViewCamera(camera, main, { name: "wide", forward: [0, 0, -1], up: [0, 1, 0], fovYDegrees: 75, aspectRatio: 1.5 });
        expect(camera.getFovY()).toBeCloseTo((75 * Math.PI) / 180, 12);
        expect(camera.getAspectRatio()).toBe(1.5);
        expect([camera.getNearPlane(), camera.getFarPlane()]).toEqual([0.05, 250]);
        expect(camera.getApertureRadius()).toBe(0);

        poseDerivedViewCamera(camera, main, {
            name: "near",
            forward: [0, 0, -1],
            up: [0, 1, 0],
            fovYDegrees: 75,
            aspectRatio: 1,
            nearZ: 0.5,
            farZ: 9,
        });
        expect([camera.getNearPlane(), camera.getFarPlane()]).toEqual([0.5, 9]);

        expect(main.getChangeKey()).toBe(mainKey);
        expect(JSON.stringify(main.getData())).toBe(mainData);
    });

    it("project directions onto each cube face where the face basis says (the contract TrueWideAngleProjection relies on)", () => {
        const main = cameraFromPose(kTiltedMain);
        const { right, up, forward } = mainBasis(kTiltedMain);
        const tanHalfFov = cubeFaceTanHalfFov(256, 1);
        const views = createCubeFaceViews(tanHalfFov);
        const faceCameras = views.map((view) => {
            const camera = new Camera();
            poseDerivedViewCamera(camera, main, view);
            return camera;
        });
        for (const local of sphereDirections(300)) {
            const axis = [0, 1, 2].reduce((best, candidate) => (Math.abs(local[candidate]!) > Math.abs(local[best]!) ? candidate : best));
            const face = 2 * axis + (local[axis]! < 0 ? 1 : 0);
            const basis = kCubeFaceBases[face]!;
            const depth = dot(local, basis.forward);
            const expectedX = dot(local, basis.right) / depth / tanHalfFov;
            const expectedY = dot(local, basis.up) / depth / tanHalfFov;
            // The same direction in world space, a few units away from the main camera.
            const world = [0, 1, 2].map(
                (i) => kTiltedMain.position[i]! + 4 * (right[i]! * local[0] + up[i]! * local[1] - forward[i]! * local[2]),
            );
            const clip = mulMatVec(faceCameras[face]!.getViewProjMatrix(), new float4(world[0]!, world[1]!, world[2]!, 1));
            expect(Math.abs(clip.x / clip.w - expectedX)).toBeLessThan(kProjectionTolerance);
            expect(Math.abs(clip.y / clip.w - expectedY)).toBeLessThan(kProjectionTolerance);
        }
    });
});

describe("derived view validation", () => {
    const valid: DerivedView = { name: "front", forward: [0, 0, -1], up: [0, 1, 0], fovYDegrees: 60, aspectRatio: 1 };
    const rejects = (views: readonly DerivedView[], message: RegExp) => expect(() => validateDerivedViews(views)).toThrow(message);

    it("accepts a plain view", () => {
        expect(() => validateDerivedViews([valid])).not.toThrow();
    });

    it("rejects empty, oversized and badly named view lists", () => {
        rejects([], /at least one view/);
        rejects(
            Array.from({ length: 257 }, (_, i) => ({ ...valid, name: `v${i}` })),
            /at most 256 views/,
        );
        rejects([{ ...valid, name: "" }], /non-empty string/);
        rejects([{ ...valid, name: "a/b" }], /without '\/'/);
        rejects([valid, valid], /duplicate name/);
    });

    it("rejects degenerate orientations", () => {
        rejects([{ ...valid, forward: [0, 0, 0] }], /forward must not be zero/);
        rejects([{ ...valid, up: [0, 0, 0] }], /up must not be zero/);
        rejects([{ ...valid, up: [0, 0, -3] }], /parallel/);
        rejects([{ ...valid, forward: [0, Number.NaN, -1] }], /forward must be three finite numbers/);
        rejects([{ ...valid, offset: [0, 1] as unknown as Vector3 }], /offset must be three finite numbers/);
    });

    it("rejects impossible projections", () => {
        rejects([{ ...valid, fovYDegrees: 0 }], /fovYDegrees must be in \(0, 180\)/);
        rejects([{ ...valid, fovYDegrees: 180 }], /fovYDegrees/);
        rejects([{ ...valid, aspectRatio: -1 }], /aspectRatio must be a positive number/);
        rejects([{ ...valid, nearZ: 0 }], /nearZ must be positive/);
        rejects([{ ...valid, nearZ: 2, farZ: 1 }], /farZ must exceed nearZ/);
    });
});

/** A pass without resources that runs `body` when executed. */
class CallbackPass extends RenderPass {
    constructor(private readonly mBody: (context: RenderContext) => void) {
        super(null as unknown as Device);
    }

    override reflect(): RenderPassReflection {
        return new RenderPassReflection();
    }

    override execute(context: RenderContext): void {
        this.mBody(context);
    }
}

describe("nested graph execution", () => {
    it("leaves the profiler frame to the outermost graph, so a subgraph's events stay inside the outer frame", () => {
        const clock = { time: 0 };
        const profiler = new Profiler(null, () => clock.time);
        // Graphs without resources touch only the context's profiler and encoder: a stand-in context suffices.
        const context = { device: { profilerHook: profiler }, getEncoder: () => null } as unknown as RenderContext;
        const inner = new RenderGraph(null as unknown as Device, "Inner");
        inner.addPass(new CallbackPass(() => (clock.time += 2)), "InnerPass");
        const outer = new RenderGraph(null as unknown as Device, "Outer");
        outer.addPass(new CallbackPass((ctx) => inner.execute(ctx)), "OuterPass");

        outer.execute(context);
        const execute = "/RenderGraphExe::execute()";
        expect(profiler.getEvents().map((event) => event.name)).toEqual([
            execute,
            `${execute}/OuterPass`,
            `${execute}/OuterPass${execute}`,
            `${execute}/OuterPass${execute}/InnerPass`,
        ]);
        expect(profiler.getEvents()[0]!.cpuTime).toBe(2);
    });
});
