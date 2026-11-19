/** Camera tracks must preserve projection history and fail before mutation. */
import { describe, expect, it } from "vitest";
import { Camera } from "../src/Scene/Camera/Camera.js";
import { CameraAnimation, bindCameraAnimation } from "../src/Scene/Camera/CameraAnimation.js";
import { ScalarCurve, Vector3Curve } from "../src/Scene/Animation/AnimationCurve.js";
import type { Scene } from "../src/Scene/Scene.js";
import { float3 } from "../src/Utils/Math/Vector.js";

describe("CameraAnimation", () => {
    it("animates pose, FOV, focus and aperture with physical units", () => {
        const camera = new Camera();
        const animation = new CameraAnimation({
            position: new Vector3Curve([
                { time: 0, value: new float3(0, 0, 5) },
                { time: 2, value: new float3(2, 0, 5) },
            ]),
            verticalFovRadians: new ScalarCurve([
                { time: 0, value: Math.PI / 4 },
                { time: 2, value: Math.PI / 2 },
            ]),
            focalDistance: new ScalarCurve([
                { time: 0, value: 2 },
                { time: 2, value: 6 },
            ]),
            apertureRadius: new ScalarCurve([
                { time: 0, value: 0 },
                { time: 2, value: 0.1 },
            ]),
        });
        animation.apply(camera, 1);
        expect(camera.getPosition().x).toBe(1);
        expect(camera.getFovY()).toBeCloseTo((3 * Math.PI) / 8, 12);
        expect(camera.getFocalDistance()).toBe(4);
        expect(camera.getApertureRadius()).toBe(0.05);
        camera.beginFrame();
        const previous = camera.getData().viewProjMatNoJitter.toArray();
        animation.apply(camera, 1.5);
        camera.beginFrame();
        expect(camera.getData().prevViewProjMatNoJitter.toArray()).toEqual(previous);
        expect(camera.getData().viewProjMatNoJitter.toArray()).not.toEqual(previous);
    });

    it("validates all channels before changing camera state", () => {
        const camera = new Camera();
        const original = camera.getPosition().clone();
        const animation = new CameraAnimation({
            position: new Vector3Curve([{ time: 0, value: new float3(3, 2, 1) }]),
            apertureRadius: new ScalarCurve([{ time: 0, value: -0.1 }]),
        });
        expect(() => animation.apply(camera, 0)).toThrow("apertureRadius");
        expect(camera.getPosition()).toEqual(original);
        expect(
            () =>
                new CameraAnimation({
                    focalLength: new ScalarCurve([{ time: 0, value: 24 }]),
                    verticalFovRadians: new ScalarCurve([{ time: 0, value: 1 }]),
                }),
        ).toThrow("not both");
    });

    it("rejects coincident targets and parallel up vectors", () => {
        const camera = new Camera();
        const coincident = new CameraAnimation({ target: new Vector3Curve([{ time: 0, value: camera.getPosition() }]) });
        expect(() => coincident.apply(camera, 0)).toThrow("nonzero");
        const parallel = new CameraAnimation({ up: new Vector3Curve([{ time: 0, value: new float3(0, 0, 1) }]) });
        expect(() => parallel.apply(camera, 0)).toThrow("parallel");
    });

    it("binds without disabling character animation and restores previous ownership", () => {
        const camera = new Camera();
        camera.animated = true;
        let callbackCount = 0;
        const originalCallback = (): void => {
            callbackCount++;
        };
        // Only the callback/controls/camera contract is needed; no GPU Scene is constructed.
        let controlsResetCount = 0;
        const scene = {
            camera,
            updateCallback: originalCallback,
            cameraControlsEnabled: true,
            animated: true,
            setCameraControlsEnabled(enabled: boolean): void {
                this.cameraControlsEnabled = enabled;
                if (!enabled) controlsResetCount++;
            },
        } as unknown as Scene;
        const animation = new CameraAnimation({ focalLength: new ScalarCurve([{ time: 0, value: 50 }]) });
        const binding = bindCameraAnimation(scene, animation);
        scene.updateCallback!(scene, 0);
        expect(camera.getFocalLength()).toBe(50);
        expect(callbackCount).toBe(1);
        expect(scene.animated).toBe(true);
        expect(camera.animated).toBe(false);
        expect(scene.cameraControlsEnabled).toBe(false);
        expect(controlsResetCount).toBe(1);
        binding.dispose();
        binding.dispose();
        expect(scene.updateCallback).toBe(originalCallback);
        expect(camera.animated).toBe(true);
        expect(scene.cameraControlsEnabled).toBe(true);
    });
});
