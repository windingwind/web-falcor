/**
 * AnimeSky tests on synthetic views of the stylize test scene (floor and two boxes, one directional light): the sky is
 * seen straight up, at a low angle, or behind the geometry through the G-buffer. Expectations come from the sky-plane
 * model rather than from the shader: the CPU reference evaluateAnimeSky() for exact values, the projected sun direction
 * for which side of a silhouette carries the rim, the one-pixel anti-aliasing ramp for edge widths, the wind offset
 * for drift, and the gradient formula for the painted sky. Measured numbers are printed as "# ...".
 */

import { Properties, float3, type Device, type RenderGraph, type Scene, type Texture } from "@web-falcor/falcor";
import {
    AnimeSky,
    PropertyReader,
    evaluateAnimeSky,
    kDefaultAnimeSky,
    skyPixelDirection,
    readAnimeSkySettings,
    skyCamera,
    skyPlaneSunDirection,
    type AnimeSkySettings,
    type SkyCamera,
    type Vector2,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coverage, rgbaTexture } from "./fx-helpers.js";
import { bitwiseEqual, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";
import {
    diagnosticAlpha,
    kDiagnosticTones,
    mean,
    measureEdgeFacing,
    pixelFootprint,
    rgbAt,
    screenVector,
    transitionWidth,
} from "./anime-sky-helpers.js";

const kSize = 128;
// A low afternoon sun; its sky-plane direction points along +x, slightly towards +z.
const kSun: Vector3 = normalize([0.8, 0.35, 0.3]);
// GPU float32 against the float64 reference: a pixel counts as matching within this colour error.
const kReferenceTolerance = 2e-3;
// Share of pixels allowed off the reference: hash-cell or tone-boundary crossings that float32 rounding moves.
const kReferenceOutlierShare = 0.005;

function normalize(v: readonly number[]): Vector3 {
    const length = Math.hypot(v[0]!, v[1]!, v[2]!);
    return [v[0]! / length, v[1]! / length, v[2]! / length];
}

/** Points the scene camera from `position` at `target` with the given up vector (aspect 1). */
function lookAt(scene: Scene, position: Vector3, target: Vector3, up: Vector3 = [0, 1, 0]): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(...target));
    scene.camera.setUpVector(new float3(...up));
    scene.camera.setAspectRatio(1);
}

/** A scene whose camera looks straight up from above the boxes (only sky in view). */
function makeUpwardScene(device: Device): Scene {
    const scene = makeScene(device);
    lookAt(scene, [0, 3, 0], [0, 4, 0], [0, 0, -1]);
    return scene;
}

/** A scene whose camera looks at the sky just above the horizon (towards -z, 20 degrees up). */
function makeLowScene(device: Device): Scene {
    const scene = makeScene(device);
    lookAt(scene, [0, 3, 0], [0, 3 + Math.tan((20 * Math.PI) / 180), -1]);
    return scene;
}

/** The pass's settings for a property update over the defaults (validated as the pass does). */
function settingsOf(properties: Record<string, unknown>): AnimeSkySettings {
    return readAnimeSkySettings(new PropertyReader("AnimeSky", new Properties(properties as never)), "AnimeSky", kDefaultAnimeSky);
}

/** A smooth sky-blue input with varying alpha, as a sky pass would hand over. */
function skyInput(device: Device): { texture: Texture; data: Float32Array } {
    const data = new Float32Array(kSize * kSize * 4);
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) data.set([0.2 + 0.002 * x, 0.35 + 0.002 * y, 0.8, 0.5 + 0.003 * x], (y * kSize + x) * 4);
    }
    return { texture: rgbaTexture(device, kSize, kSize, data), data };
}

/** Renders AnimeSky alone (no posW: every pixel is sky) and reads dst. */
async function renderSky(device: Device, scene: Scene, properties: Record<string, unknown>, color?: Texture): Promise<Float32Array> {
    const inputs: Record<string, Texture> = color ? { "S.color": color } : {};
    const graph = buildGraph(device, scene, [["AnimeSky", "S", properties]], [], ["S.dst"], kSize, kSize, inputs);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("S.dst")!);
}

/** Executes a G-buffer graph until the scene shows up (the first frames may be empty while resources build). */
async function executeUntilScene(device: Device, graph: RenderGraph): Promise<void> {
    for (let attempt = 0; attempt < 5; attempt++) {
        graph.execute(device.renderContext);
        if ((await coverage(device, graph)) > 0.05) return;
    }
}

/** CPU reference of a whole frame: rgb per pixel for the camera, settings and sun; `source` gives the input colour. */
function referenceFrame(settings: AnimeSkySettings, camera: SkyCamera, sun: Vector3, source: (x: number, y: number) => Vector3): Vector3[] {
    const frame: Vector3[] = [];
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const at = (dx: number, dy: number): Vector3 => skyPixelDirection(camera, x + dx, y + dy, kSize, kSize);
            frame.push(evaluateAnimeSky({ settings, sun }, at(0, 0), at(1, 0), at(0, 1), source(x, y)).color);
        }
    }
    return frame;
}

/** Pixels whose rgb differs from the reference by more than kReferenceTolerance, and the largest error elsewhere. */
function compareToReference(output: Float32Array, reference: readonly Vector3[]): { outliers: number; maximumError: number } {
    let outliers = 0;
    let maximumError = 0;
    reference.forEach((expected, index) => {
        const error = Math.max(...expected.map((channel, c) => Math.abs(output[index * 4 + c]! - channel)));
        if (error > kReferenceTolerance) outliers++;
        else maximumError = Math.max(maximumError, error);
    });
    return { outliers, maximumError };
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("AnimeSky.geometryPassesThroughBackgroundChanges", async ({ device }) => {
    const scene = makeScene(device);
    lookAt(scene, [2.6, 1.2, 3.4], [0, 1.0, -0.3]);
    const properties = { sunSource: "Explicit", sunDirection: kSun, coverage: 0.6 };
    const passes: PassDecl[] = [["AnimeSky", "S", properties]];
    const edges: [string, string][] = [
        ["G.diffuseOpacity", "S.color"],
        ["G.posW", "S.posW"],
    ];
    const graph = buildGraph(device, scene, passes, edges, ["S.dst", "G.diffuseOpacity"], kSize, kSize);
    await executeUntilScene(device, graph);
    const output = await read(device, graph.getOutput("S.dst")!);
    const source = await read(device, graph.getOutput("G.diffuseOpacity")!);
    const position = await read(device, graph.getOutput("G.posW")!);
    const settings = settingsOf(properties);
    const reference = referenceFrame(settings, skyCamera(scene, kSize, kSize), kSun, (x, y) => rgbAt(source, kSize, x, y));
    let geometry = 0;
    let geometryKept = 0;
    let background = 0;
    let backgroundChanged = 0;
    let backgroundOutliers = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        const same = [0, 1, 2, 3].every((c) => Object.is(output[index * 4 + c], source[index * 4 + c]));
        if (position[index * 4 + 3] !== 0) {
            geometry++;
            if (same) geometryKept++;
            continue;
        }
        background++;
        if (!same) backgroundChanged++;
        const error = Math.max(...reference[index]!.map((channel, c) => Math.abs(output[index * 4 + c]! - channel)));
        if (error > kReferenceTolerance) backgroundOutliers++;
    }
    log(
        `AnimeSky behind geometry: geometry px ${geometry} (bitwise kept ${geometryKept}), background px ${background} ` +
            `(changed ${backgroundChanged}, off reference ${backgroundOutliers})`,
    );
    expectEq(geometry > 0.2 * kSize * kSize && background > 0.2 * kSize * kSize, true, "view shows geometry and sky");
    expectEq(geometryKept, geometry, "geometry pixels pass color through bit for bit");
    expectEq(backgroundChanged, background, "every background pixel changes (painted gradient)");
    expectEq(backgroundOutliers <= kReferenceOutlierShare * background, true, "background matches the CPU reference");
});

gpuTest("AnimeSky.identityAtZeroSettings", async ({ device }) => {
    const scene = makeScene(device);
    lookAt(scene, [2.6, 1.2, 3.4], [0, 1.0, -0.3]);
    // HDR values and alpha varying per pixel.
    const data = new Float32Array(kSize * kSize * 4);
    for (let index = 0; index < kSize * kSize; index++) {
        data.set([((index * 7) % 11) * 0.37, ((index * 13) % 5) * 1.9, (index % 17) * 0.011, (index % 4) / 4], index * 4);
    }
    const input = rgbaTexture(device, kSize, kSize, data);
    const zero = { coverage: 0, gradientAmount: 0, sunGlow: 0, edgeSharpness: 0.3, time: 9 };
    for (const withPosition of [false, true]) {
        const edges: [string, string][] = withPosition ? [["G.posW", "S.posW"]] : [];
        const graph = buildGraph(device, scene, [["AnimeSky", "S", zero]], edges, ["S.dst"], kSize, kSize, { "S.color": input });
        await executeUntilScene(device, graph);
        const same = bitwiseEqual(await read(device, graph.getOutput("S.dst")!), data);
        log(`AnimeSky identity (posW ${withPosition}): bitwise ${same}`);
        expectEq(same, true, `zero settings return color bit for bit (posW ${withPosition})`);
    }
});

gpuTest("AnimeSky.matchesCpuReference", async ({ device }) => {
    const sky = skyInput(device);
    const cases: { label: string; scene: Scene; properties: Record<string, unknown> }[] = [
        { label: "defaults, low view", scene: makeLowScene(device), properties: { sunSource: "Explicit", sunDirection: kSun } },
        {
            label: "upward, soft, seeded, drifted",
            scene: makeUpwardScene(device),
            properties: {
                sunSource: "Explicit",
                sunDirection: kSun,
                scale: 1,
                coverage: 0.6,
                edgeSharpness: 0.4,
                seed: 7,
                wind: [0.05, -0.02],
                time: 12,
            },
        },
        {
            label: "upward, billows, silver, glow, tinted gradient",
            scene: makeUpwardScene(device),
            properties: {
                sunSource: "Explicit",
                sunDirection: [-0.2, 0.9, 0.3],
                scale: 0.8,
                billowStrength: 0.5,
                billowScale: 5,
                octaves: 5,
                rimWidth: 0.01,
                silverLining: 2,
                sunGlow: 1.5,
                sunGlowExponent: 8,
                gradientAmount: 0.5,
                gradientExponent: 1.5,
                litBias: -0.02,
                toneSoftness: 0.03,
            },
        },
    ];
    for (const { label, scene, properties } of cases) {
        const output = await renderSky(device, scene, properties, sky.texture);
        const settings = settingsOf(properties);
        const sun = normalize(properties["sunDirection"] as number[]);
        const reference = referenceFrame(settings, skyCamera(scene, kSize, kSize), sun, (x, y) => rgbAt(sky.data, kSize, x, y));
        const { outliers, maximumError } = compareToReference(output, reference);
        let cloudy = 0;
        let alphaKept = 0;
        for (let index = 0; index < kSize * kSize; index++) {
            const changed = [0, 1, 2].some((c) => Math.abs(reference[index]![c]! - sky.data[index * 4 + c]!) > 0.05);
            if (changed) cloudy++;
            if (output[index * 4 + 3] === sky.data[index * 4 + 3]) alphaKept++;
        }
        log(`AnimeSky reference (${label}): px off ${outliers}/${kSize * kSize}, max err elsewhere ${maximumError.toExponential(2)}`);
        expectEq(outliers <= kReferenceOutlierShare * kSize * kSize, true, `matches the CPU reference (${label})`);
        expectEq(cloudy > 0.05 * kSize * kSize, true, `the sky visibly changes (${label})`);
        expectEq(alphaKept, kSize * kSize, `alpha passes through (${label})`);
    }
});

/** Diagnostic settings for the rim tests: soft edges so the opacity gradient spans the rim band. */
const kRimProperties = { ...kDiagnosticTones, sunSource: "Explicit", scale: 1, coverage: 0.5, edgeSharpness: 0, rimWidth: 0.02 };

gpuTest("AnimeSky.rimFacesTheSunShadowOpposite", async ({ device }) => {
    const scene = makeUpwardScene(device);
    const properties = { ...kRimProperties, sunDirection: kSun };
    const output = await renderSky(device, scene, properties);
    const facing = measureEdgeFacing(output, settingsOf(properties), skyCamera(scene, kSize, kSize), kSize, skyPlaneSunDirection(kSun));
    log(
        `AnimeSky rim facing: rim px ${facing.rim.length} (mean cos to sun ${mean(facing.rim).toFixed(3)}), ` +
            `shadow edge px ${facing.shadowEdge.length} (mean ${mean(facing.shadowEdge).toFixed(3)})`,
    );
    expectEq(facing.rim.length > 200 && facing.shadowEdge.length > 200, true, "rims and shadow edges in view");
    expectEq(mean(facing.rim) > 0.4, true, "rims sit on silhouette edges that face the sun");
    expectEq(facing.rim.filter((cosine) => cosine > 0).length > 0.9 * facing.rim.length, true, "nearly all rim pixels face the sun");
    expectEq(mean(facing.shadowEdge) < -0.3, true, "the shadow tone sits on the edges facing away");
});

gpuTest("AnimeSky.oppositeSunFlipsRimSide", async ({ device }) => {
    const scene = makeUpwardScene(device);
    const camera = skyCamera(scene, kSize, kSize);
    const opposite: Vector3 = [-kSun[0], kSun[1], -kSun[2]];
    const towards = await renderSky(device, scene, { ...kRimProperties, sunDirection: kSun });
    const away = await renderSky(device, scene, { ...kRimProperties, sunDirection: opposite });
    // Facing measured against the original sun in both frames.
    const original = skyPlaneSunDirection(kSun);
    const settings = settingsOf({ ...kRimProperties, sunDirection: opposite });
    const flipped = measureEdgeFacing(away, settings, camera, kSize, original);
    const isRim = (frame: Float32Array, index: number): boolean =>
        frame[index * 4]! > 0.5 * diagnosticAlpha(frame, kSize, index % kSize, Math.floor(index / kSize));
    let rimBefore = 0;
    let rimBoth = 0;
    for (let index = 0; index < kSize * kSize; index++) {
        if (!isRim(towards, index)) continue;
        rimBefore++;
        if (isRim(away, index)) rimBoth++;
    }
    log(
        `AnimeSky opposite sun: rim px ${flipped.rim.length} (mean cos to the original sun ${mean(flipped.rim).toFixed(3)}), ` +
            `shadow edge mean ${mean(flipped.shadowEdge).toFixed(3)}; rim px kept ${rimBoth}/${rimBefore}`,
    );
    expectEq(flipped.rim.length > 200, true, "rims in view");
    expectEq(mean(flipped.rim) < -0.4, true, "rims move to the edges facing away from the original sun");
    expectEq(mean(flipped.shadowEdge) > 0.3, true, "the shadow tone moves to the edges facing the original sun");
    expectEq(rimBoth < 0.1 * rimBefore, true, "rim pixels change sides");
});

gpuTest("AnimeSky.edgeSharpnessNarrowsTransition", async ({ device }) => {
    const scene = makeUpwardScene(device);
    const white = [1, 1, 1];
    const widths: number[] = [];
    for (const edgeSharpness of [0, 0.5, 0.9, 1]) {
        const properties = { ...kDiagnosticTones, litColour: white, shadowColour: white, rimColour: white, scale: 1, edgeSharpness };
        const output = await renderSky(device, scene, properties);
        // White clouds over black: the red channel is the opacity.
        widths.push(transitionWidth((x, y) => output[(y * kSize + x) * 4]!, kSize));
    }
    log(`AnimeSky transition width (px) at edgeSharpness 0, 0.5, 0.9, 1: ${widths.map((width) => width.toFixed(2)).join(", ")}`);
    expectEq(
        widths.every((width, index) => index === 0 || width < widths[index - 1]!),
        true,
        "sharper edges are narrower",
    );
    // At edgeSharpness 1 the opacity ramp spans one pixel of density change: (0.02, 0.98) covers 0.96 px.
    expectEq(widths[3]! > 0.7 && widths[3]! < 1.3, true, "hard silhouettes are anti-aliased over about one pixel");
    expectEq(widths[0]! > 5 * widths[3]!, true, "soft edges are several times wider");
});

gpuTest("AnimeSky.windDriftShiftsPattern", async ({ device }) => {
    const scene = makeUpwardScene(device);
    const white = [1, 1, 1];
    // A near-flat plane (minimum curvature) looked at straight up maps pixels to uv almost linearly.
    const base = { ...kDiagnosticTones, litColour: white, shadowColour: white, rimColour: white, scale: 1, curvature: 1e-3 };
    const settings = settingsOf(base);
    const footprint = pixelFootprint(settings, skyCamera(scene, kSize, kSize), kSize / 2, kSize / 2, kSize);
    // Wind chosen so the clouds move by (5, 3) pixels over 10 time units: uv offset = footprint * (5, 3).
    const expected: Vector2 = [5, 3];
    const duration = 10;
    const offset: Vector2 = [
        footprint[0][0] * expected[0] + footprint[1][0] * expected[1],
        footprint[0][1] * expected[0] + footprint[1][1] * expected[1],
    ];
    const wind = [offset[0] / duration, offset[1] / duration];
    const before = await renderSky(device, scene, { ...base, wind, time: 0 });
    const after = await renderSky(device, scene, { ...base, wind, time: duration });
    const recovered = screenVector(footprint, offset);
    // Sum of squared differences between `after` and `before` shifted by (dx, dy), over an interior window.
    const kSearch = 8;
    const difference = (dx: number, dy: number): number => {
        let sum = 0;
        for (let y = kSearch; y < kSize - kSearch; y++) {
            for (let x = kSearch; x < kSize - kSearch; x++)
                sum += (after[(y * kSize + x) * 4]! - before[((y - dy) * kSize + (x - dx)) * 4]!) ** 2;
        }
        return sum;
    };
    let best = { dx: 0, dy: 0, value: Infinity };
    let secondBest = Infinity;
    for (let dy = -kSearch; dy <= kSearch; dy++) {
        for (let dx = -kSearch; dx <= kSearch; dx++) {
            const value = difference(dx, dy);
            if (value < best.value) {
                secondBest = best.value;
                best = { dx, dy, value };
            } else secondBest = Math.min(secondBest, value);
        }
    }
    const unshifted = difference(0, 0);
    log(
        `AnimeSky wind drift: expected shift (${recovered.map((v) => v.toFixed(3)).join(", ")}) px, best match (${best.dx}, ${best.dy}) ` +
            `SSD ${best.value.toExponential(2)}, next best ${secondBest.toExponential(2)}, unshifted ${unshifted.toExponential(2)}`,
    );
    expectEq(best.dx === expected[0] && best.dy === expected[1], true, "the pattern moves by the wind offset");
    expectEq(best.value < 0.01 * secondBest, true, "the shifted frames coincide");
});

gpuTest("AnimeSky.gradientEndpointsMatchParameters", async ({ device }) => {
    const sky = skyInput(device);
    const zenithColour = [0.02, 0.15, 0.65];
    const horizonColour = [0.7, 0.8, 0.95];
    const painted = { coverage: 0, sunGlow: 0, gradientAmount: 1, gradientExponent: 1, zenithColour, horizonColour };
    // Straight up: the centre pixels look at the zenith.
    const up = await renderSky(device, makeUpwardScene(device), painted, sky.texture);
    const centre = rgbAt(up, kSize, kSize / 2, kSize / 2);
    const zenithError = Math.max(...centre.map((channel, c) => Math.abs(channel - zenithColour[c]!)));
    // Level view: the rows below the frame centre look below the horizon and get the horizon colour.
    const levelScene = makeScene(device);
    lookAt(levelScene, [0, 3, 0], [0, 3, -1]);
    const level = await renderSky(device, levelScene, painted, sky.texture);
    let horizonError = 0;
    for (let y = kSize / 2; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            horizonError = Math.max(horizonError, ...rgbAt(level, kSize, x, y).map((channel, c) => Math.abs(channel - horizonColour[c]!)));
        }
    }
    // Everywhere, and blended half over the input: lerp(input, lerp(horizon, zenith, d.y ^ exponent), amount).
    const blendedProperties = { ...painted, gradientAmount: 0.5, gradientExponent: 0.5 };
    const lowScene = makeLowScene(device);
    const blended = await renderSky(device, lowScene, blendedProperties, sky.texture);
    const camera = skyCamera(lowScene, kSize, kSize);
    let blendError = 0;
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const t = Math.sqrt(Math.max(skyPixelDirection(camera, x, y, kSize, kSize)[1], 0));
            const expected = [0, 1, 2].map((c) => {
                const gradient = horizonColour[c]! + (zenithColour[c]! - horizonColour[c]!) * t;
                return 0.5 * sky.data[(y * kSize + x) * 4 + c]! + 0.5 * gradient;
            });
            blendError = Math.max(blendError, ...rgbAt(blended, kSize, x, y).map((channel, c) => Math.abs(channel - expected[c]!)));
        }
    }
    log(
        `AnimeSky gradient: zenith error ${zenithError.toExponential(2)}, horizon error ${horizonError.toExponential(2)}, ` +
            `half blend max error ${blendError.toExponential(2)}`,
    );
    // The centre pixel is half a pixel off the axis: its elevation sine differs from 1 by about 1e-5.
    expectEq(zenithError < 1e-4, true, "the zenith gets zenithColour");
    expectEq(horizonError < 1e-6, true, "the horizon and below get horizonColour");
    expectEq(blendError < 1e-5, true, "gradientAmount blends the painted gradient over the input");
});

gpuTest("AnimeSky.keyLightDrivesSun", async ({ device }) => {
    const scene = makeUpwardScene(device);
    const keyLight = scene.activeLights[0]!.dirW!;
    const towardsLight: Vector3 = normalize([-keyLight.x, -keyLight.y, -keyLight.z]);
    const shared = { coverage: 0.55, scale: 1, sunGlow: 1 };
    const fromLight = await renderSky(device, scene, { ...shared, sunSource: "KeyLight", sunDirection: [0, 1, 0] });
    const explicit = await renderSky(device, scene, { ...shared, sunSource: "Explicit", sunDirection: towardsLight });
    const otherSun = await renderSky(device, scene, { ...shared, sunSource: "Explicit", sunDirection: kSun });
    const pass = new AnimeSky(device, new Properties({ sunSource: "KeyLight" }));
    pass.setScene(scene);
    const resolved = pass.sunDirection;
    log(
        `AnimeSky key light: resolved sun ${resolved.map((v) => v.toFixed(4)).join(", ")}, matches explicit ${bitwiseEqual(fromLight, explicit)}`,
    );
    expectEq(
        Math.max(...resolved.map((v, i) => Math.abs(v - towardsLight[i]!))) < 1e-6,
        true,
        "KeyLight resolves to the directional light",
    );
    expectEq(bitwiseEqual(fromLight, explicit), true, "KeyLight renders as the explicit light direction");
    expectEq(bitwiseEqual(fromLight, otherSun), false, "another sun direction changes the sky");
});

gpuTest("AnimeSky.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = makeLowScene(device);
    const sky = skyInput(device);
    const properties = { sunSource: "Explicit", sunDirection: kSun, coverage: 0.6, time: 4 };
    const first = await renderSky(device, scene, properties, sky.texture);
    const second = await renderSky(device, scene, properties, sky.texture);
    const graph = buildGraph(device, scene, [["AnimeSky", "S", properties]], [], ["S.dst"], kSize, kSize, { "S.color": sky.texture });
    const at = async (time: number): Promise<Float32Array> => {
        graph.getPass("S")!.setProperties(new Properties({ time }));
        graph.execute(device.renderContext);
        return read(device, graph.getOutput("S.dst")!);
    };
    const atFour = await at(4);
    const later = await at(30);
    const again = await at(4);
    let moved = 0;
    for (let index = 0; index < kSize * kSize; index++) if (atFour[index * 4] !== later[index * 4]) moved++;
    log(
        `AnimeSky determinism: fresh graphs bitwise ${bitwiseEqual(first, second)}, live graph = fresh ${bitwiseEqual(first, atFour)}, ` +
            `time 4 -> 30 moved ${moved} px, back to 4 bitwise ${bitwiseEqual(atFour, again)}`,
    );
    expectEq(bitwiseEqual(first, second), true, "fresh graphs repeat bit for bit");
    expectEq(bitwiseEqual(first, atFour) && bitwiseEqual(atFour, again), true, "the same time reproduces bit for bit");
    expectEq(moved > 100, true, "a new time moves the clouds");
});

gpuTest("AnimeSky.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new AnimeSky(device, new Properties({ coverage: 0.6, sunSource: "Explicit", rimColour: [1, 0.7, 0.4] }));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { coverage: 0.2, edgeSharpness: 1.5 },
        { time: 3, octaves: 0 },
        { seed: 2, sunSource: "Moon" },
        { scale: 2, sunSource: 1 },
        { litColour: [1, 1], gradientAmount: 0.2 },
        { rimColour: [1, -1, 0] },
        { sunDirection: [0, 0, 0], coverage: 0.3 },
        { wind: [Number.NaN, 0] },
        { coverage: 0.4, coverag: 0.4 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), before, `state unchanged after ${JSON.stringify(update)}`);
    }
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "getProperties round-trips through setProperties");
    expectEq(
        throws(() => new AnimeSky(device, new Properties({ coverage: -1 } as never))),
        true,
        "the constructor validates too",
    );
});
