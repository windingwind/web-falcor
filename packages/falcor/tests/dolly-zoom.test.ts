/** Dolly zoom preserves projection scale and rejects invalid lenses atomically. */
import { describe, expect, it } from "vitest";
import { DollyZoom } from "../src/Scene/Camera/DollyZoom.js";
import { Camera } from "../src/Scene/Camera/Camera.js";
import { Vector3Curve } from "../src/Scene/Animation/AnimationCurve.js";
import { float3 } from "../src/Utils/Math/Vector.js";

const kPosition = new Vector3Curve([
    { time: 0, value: new float3(0, 1, 8) },
    { time: 1, value: new float3(0, 1, 4) },
]);
const kTarget = new Vector3Curve([{ time: 0, value: new float3(0, 1, 0) }]);

describe("DollyZoom", () => {
    it("preserves the pinhole target scale in any sampling order", () => {
        const zoom = new DollyZoom({ position: kPosition, target: kTarget, referenceFocalLength: 50 });
        const camera = new Camera();
        for (const time of [1, 0, 0.75, 0.25, 0.5]) {
            zoom.apply(camera, time);
            expect(camera.getFocalLength() / camera.getFocalDistance()).toBeCloseTo(50 / 8, 12);
        }
        expect(zoom.sample(camera, 1).focalLength).toBe(25);
    });
    it("rejects lens overflow before changing the camera", () => {
        const zoom = new DollyZoom({ position: kPosition, target: kTarget, referenceFocalLength: 50, minimumFocalLength: 30 });
        const camera = new Camera();
        const before = camera.getPosition().clone();
        expect(() => zoom.apply(camera, 1)).toThrow("lens limits");
        expect(camera.getPosition()).toEqual(before);
        expect(() => new DollyZoom({ position: kTarget, target: kTarget, referenceFocalLength: 50 })).toThrow("reference");
    });
});
