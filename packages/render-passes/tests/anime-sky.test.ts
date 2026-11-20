/** AnimeSky model: settings validation and the CPU reference of the sky (gradient, identity, wind drift, sun-facing rims). */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    SunSource,
    animeSkyDensity,
    animeSkyProperties,
    evaluateAnimeSky,
    isAnimeSkyIdentity,
    kDefaultAnimeSky,
    skyPixelDirection,
    readAnimeSkySettings,
    skyCamera,
    skyPlanePoint,
    skyPlaneSunDirection,
    type AnimeSkyFrame,
    type AnimeSkySettings,
    type SkyCamera,
} from "../src/Sky/AnimeSkyModel.js";
import { PropertyReader, type Vector3 } from "../src/Utils/PropertyReader.js";

const kPass = "AnimeSky";
const kSource: Vector3 = [0.31, 0.47, 0.83];
// A low sun towards +x: rims belong on the +x flanks of the clouds.
const kSun: Vector3 = normalize([0.9, 0.3, 0.1]);

function read(update: Record<string, unknown>, current: AnimeSkySettings = kDefaultAnimeSky): AnimeSkySettings {
    const reader = new PropertyReader(kPass, new Properties(update as never));
    const settings = readAnimeSkySettings(reader, kPass, current);
    reader.rejectUnknown();
    return settings;
}

function normalize(v: Vector3): Vector3 {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
}

// Looking straight up with a field of view of about 44 degrees.
const kUpCamera: SkyCamera = { right: [0.4, 0, 0], up: [0, 0, -0.4], forward: [0, 1, 0] };

/**
 * Shades a straight-up view lit by `sun` and returns, for rim pixels and for shadow-toned edge pixels, how much the
 * cloud's outward normal (minus the density gradient) faces `reference` in the sky plane (cosine, -1 to 1).
 */
function edgeFacing(settings: AnimeSkySettings, sun: Vector3, reference: Vector3, size = 96): { rim: number[]; shadowEdge: number[] } {
    const frame: AnimeSkyFrame = { settings, sun };
    const sunPlane = skyPlaneSunDirection(reference);
    const rim: number[] = [];
    const shadowEdge: number[] = [];
    for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
            const at = (dx: number, dy: number): Vector3 => skyPixelDirection(kUpCamera, x + dx, y + dy, size, size);
            const sample = evaluateAnimeSky(frame, at(0, 0), at(1, 0), at(0, 1), kSource);
            if (sample.cloudAlpha <= 0) continue;
            // The time is 0, so the uv of the pixel is its sky-plane point.
            const [u, v] = skyPlanePoint(settings, at(0, 0));
            const step = 1e-3;
            const gradient = [
                animeSkyDensity(settings, u + step, v) - animeSkyDensity(settings, u - step, v),
                animeSkyDensity(settings, u, v + step) - animeSkyDensity(settings, u, v - step),
            ];
            const facing = -(gradient[0]! * sunPlane[0] + gradient[1]! * sunPlane[1]) / (Math.hypot(gradient[0]!, gradient[1]!) || 1);
            if (sample.rimMask > 0.5) rim.push(facing);
            else if (sample.cloudAlpha < 0.9 && sample.litFraction < 0.5) shadowEdge.push(facing);
        }
    }
    return { rim, shadowEdge };
}

const mean = (values: readonly number[]): number => values.reduce((sum, value) => sum + value, 0) / values.length;

describe("AnimeSky settings", () => {
    it("round-trips the defaults through the property form", () => {
        const properties = animeSkyProperties(kDefaultAnimeSky);
        expect(properties["sunSource"]).toBe("KeyLight");
        expect(read(properties)).toEqual(kDefaultAnimeSky);
    });

    it("reads an art-directed update and keeps the rest", () => {
        const settings = read({ coverage: 0.7, sunSource: "Explicit", sunDirection: [1, 0.2, 0], rimColour: [1.5, 0.6, 0.3], time: 12 });
        expect(settings).toMatchObject({ coverage: 0.7, sunSource: SunSource.Explicit, sunDirection: [1, 0.2, 0], time: 12 });
        expect(settings.rimColour).toEqual([1.5, 0.6, 0.3]);
        expect(settings.billowScale).toBe(kDefaultAnimeSky.billowScale);
    });

    it("rejects invalid values with the property name and range", () => {
        expect(() => read({ coverage: 1.5 })).toThrow("AnimeSky: property 'coverage' must be a finite number in [0, 1], got 1.5");
        expect(() => read({ octaves: 2.5 })).toThrow(/'octaves' must be an integer in \[1, 8\]/);
        expect(() => read({ sunSource: 1 })).toThrow(/'sunSource' must be one of KeyLight, Explicit/);
        expect(() => read({ litColour: [1, -0.1, 0] })).toThrow(/'litColour' must be three finite numbers/);
        expect(() => read({ sunDirection: [0, 0, 0] })).toThrow("AnimeSky: property 'sunDirection' must be a non-zero vector, got [0,0,0]");
        expect(() => read({ coverag: 0.5 })).toThrow(/unknown property 'coverag'/);
    });

    it("is the identity only with no clouds, no gradient and no glow", () => {
        expect(isAnimeSkyIdentity(kDefaultAnimeSky)).toBe(false);
        expect(isAnimeSkyIdentity(read({ coverage: 0, gradientAmount: 0, sunGlow: 0 }))).toBe(true);
        expect(isAnimeSkyIdentity(read({ coverage: 0, gradientAmount: 0 }))).toBe(false);
    });
});

describe("AnimeSky CPU reference", () => {
    it("returns the source unchanged at zero settings", () => {
        const settings = read({ coverage: 0, gradientAmount: 0, sunGlow: 0 });
        const frame: AnimeSkyFrame = { settings, sun: kSun };
        for (const direction of [kSun, normalize([0, 1, 0]), normalize([0.3, 0.2, -1]), normalize([0, -1, 0.2])]) {
            expect(evaluateAnimeSky(frame, direction, direction, direction, kSource).color).toEqual(kSource);
        }
    });

    it("paints the zenith and horizon colours and blends them over the source by gradientAmount", () => {
        const painted = read({ coverage: 0, sunGlow: 0, gradientAmount: 1, zenithColour: [0, 0.1, 0.6], horizonColour: [0.8, 0.7, 0.9] });
        const at = (settings: AnimeSkySettings, direction: Vector3): Vector3 =>
            evaluateAnimeSky({ settings, sun: kSun }, direction, direction, direction, kSource).color;
        const expectColour = (actual: Vector3, expected: Vector3): void =>
            actual.forEach((channel, index) => expect(channel).toBeCloseTo(expected[index]!, 12));
        expectColour(at(painted, [0, 1, 0]), [0, 0.1, 0.6]);
        expectColour(at(painted, [1, 0, 0]), [0.8, 0.7, 0.9]);
        const half = at({ ...painted, gradientAmount: 0.5 }, [0, 1, 0]);
        expectColour(half, [0, 1, 2].map((index) => 0.5 * kSource[index]! + 0.5 * painted.zenithColour[index]!) as Vector3);
    });

    it("drifts the clouds with the wind: the density at time t is the field at plane(d) - wind * t", () => {
        const settings = read({ coverage: 0.6, wind: [0.05, -0.02], time: 7 });
        const direction = normalize([0.2, 1, -0.3]);
        const sample = evaluateAnimeSky({ settings, sun: kSun }, direction, direction, direction, kSource);
        const [u, v] = skyPlanePoint(settings, direction);
        expect(sample.density).toBe(animeSkyDensity(settings, u - 0.05 * 7, v + 0.02 * 7));
    });

    it("puts rims on the sun-facing edges and the shadow tone on the opposite ones, and follows the sun", () => {
        const settings = read({ coverage: 0.5, scale: 1, edgeSharpness: 0.6, rimWidth: 0.02, silverLining: 0 });
        const towards = edgeFacing(settings, kSun, kSun);
        expect(towards.rim.length).toBeGreaterThan(50);
        expect(towards.shadowEdge.length).toBeGreaterThan(50);
        expect(mean(towards.rim)).toBeGreaterThan(0.5);
        expect(mean(towards.shadowEdge)).toBeLessThan(-0.3);
        // The sun at the opposite azimuth: measured against the original sun, the rims now sit on the far edges.
        const opposite: Vector3 = [-kSun[0], kSun[1], -kSun[2]];
        const away = edgeFacing(settings, opposite, kSun);
        expect(away.rim.length).toBeGreaterThan(50);
        expect(mean(away.rim)).toBeLessThan(-0.5);
        expect(mean(away.shadowEdge)).toBeGreaterThan(0.3);
    });

    it("looks along the scene camera's axis through the frame centre", () => {
        const camera = skyCamera(null, 64, 32);
        const centre = skyPixelDirection(camera, 31.5, 15.5, 64, 32);
        centre.forEach((component, index) => expect(component).toBeCloseTo([0, 0, -1][index]!, 12));
    });
});
