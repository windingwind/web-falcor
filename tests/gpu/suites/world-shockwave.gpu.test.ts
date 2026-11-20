/**
 * WorldShockwave tests on synthetic frames: a camera, per pixel a colour and the distance to a back wall (z = -4),
 * and a shell expanding around (0, 1, 0). Expectations come from the shell model, not from the kernel: the radius
 * speed x (time - startTime) projected through the camera, and the host mirror of the ray integrals
 * (ShockwaveShell.ts integrateShockwave):
 *  - the projected outer edge of the shell follows radius(t);
 *  - pixels outside the shell's projection copy the input bit for bit, from two camera poses;
 *  - before the start time and after the fade the pass is the identity;
 *  - an occluder in front of the shell keeps its pixels and does not smear into it;
 *  - the deflection is the world-space integral of the shell, and the shared composite reads the shifted colour;
 *  - the glow and the dimming follow the shell density along the ray;
 *  - cold and consecutive renders match at explicit times; updates are atomic.
 */
import { Properties, type Scene } from "@web-falcor/falcor";
import {
    WorldShockwave,
    integrateShockwave,
    kDefaultWorldShockwaveSettings,
    readWorldShockwaveSettings,
    shockwaveState,
    type WorldShockwaveSettings,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, read } from "./stylize-helpers.js";
import {
    DistortionFixture,
    cameraRay,
    focalPixels,
    kFrameHeight,
    kFrameWidth,
    linearColor,
    paintFrame,
    pixelIndex,
    planeDistance,
    poseScene,
    samePixel,
    saveToneMapped,
    setCameraPose,
    throws,
    type CameraPose,
    type Frame,
} from "./world-distortion-helpers.js";

const kCenter = { x: (kFrameWidth - 1) / 2, y: (kFrameHeight - 1) / 2 };
const kCameraDistance = 6;
const kPoseFront: CameraPose = { position: [0, 1, kCameraDistance], target: [0, 1, 0] };
const kPoseSide: CameraPose = { position: [4, 2.5, 3.5], target: [0, 1, -0.5] };
const kWallLevel = -4;
/** A shell from (0, 1, 0) at 2 units/s from t = 0.25, fading out linearly by radius 3. */
const kWave: Record<string, unknown> = {
    center: [0, 1, 0],
    startTime: 0.25,
    speed: 2,
    thickness: 0.3,
    maxRadius: 3,
    strength: 0.02,
    falloff: 1,
    time: 1,
};
// Float32 kernel against the double-precision mirror.
const kDeflectionTolerance = 2e-3;

function waveSettings(update: Record<string, unknown>): WorldShockwaveSettings {
    return readWorldShockwaveSettings(new Properties(update as never), kDefaultWorldShockwaveSettings);
}

/** The back wall in the linear test colour; `occluder` may put a green card in front of a pixel. */
function wallFrame(scene: Scene, occluder?: (x: number, y: number) => number | null): Frame {
    return paintFrame(scene, (ray, x, y) => {
        const near = occluder?.(x, y) ?? null;
        if (near !== null) return { color: [0, 1, 0], distance: near };
        return { color: linearColor(x, y), distance: planeDistance(ray, 2, kWallLevel) };
    });
}

/** The visible ray of a pixel crosses the shell by more than a boundary band, or misses it with margin. */
function classify(scene: Scene, settings: WorldShockwaveSettings, frame: Frame, x: number, y: number): "inside" | "outside" | "band" {
    const ray = cameraRay(scene, x, y);
    const distance = frame.distance[pixelIndex(x, y)]!;
    const grown = { ...settings, thickness: settings.thickness + 2e-3 };
    if (integrateShockwave(grown, ray.origin, ray.direction, distance).length === 0) return "outside";
    const shrunk = { ...settings, thickness: settings.thickness - 0.05 };
    if (integrateShockwave(shrunk, ray.origin, ray.direction, distance).length > 0.05) return "inside";
    return "band";
}

gpuTest("WorldShockwave.radiusFollowsTime", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldShockwave(device, new Properties(kWave as never)), scene);
    const settings = waveSettings(kWave);
    const tanHalfY = Math.tan(0.5 * scene.camera.getFovY());
    const tanHalfX = tanHalfY * (kFrameWidth / kFrameHeight);
    try {
        const frame = wallFrame(scene);
        // Radii 0.7, 1.2 and 1.7: the shell stays inside the frame vertically.
        for (const time of [0.6, 0.85, 1.1]) {
            (fixture.pass as WorldShockwave).setTime(time);
            const output = await fixture.render(frame);
            await saveToneMapped(`world-shockwave-t${time}`, output.destination);
            // The outer sphere (radius + half thickness) seen from distance 6 subtends asin((R + h) / 6).
            const outerRadius = shockwaveState(settings, time).radius + 0.5 * settings.thickness;
            const tangent = Math.tan(Math.asin(outerRadius / kCameraDistance));
            const expected = { horizontal: (tangent / tanHalfX) * (kFrameWidth / 2), vertical: (tangent / tanHalfY) * (kFrameHeight / 2) };
            const crosses = (x: number, y: number): boolean => output.deflection[pixelIndex(x, y) * 4 + 3]! > 0;
            // The last pixel from the centre (in pixel units) whose centre ray still meets the shell, in four directions.
            const reach = (stepX: number, stepY: number): number => {
                let steps = 0;
                while (crosses(kCenter.x + (steps + 1) * stepX, kCenter.y + (steps + 1) * stepY)) steps++;
                return steps;
            };
            const reaches = { right: reach(1, 0), left: reach(-1, 0), down: reach(0, 1), up: reach(0, -1) };
            log(
                `t ${time}: R ${shockwaveState(settings, time).radius.toFixed(3)}, edge ${expected.horizontal.toFixed(2)} / ${expected.vertical.toFixed(2)} px, reach ${JSON.stringify(reaches)}`,
            );
            for (const [direction, steps] of Object.entries(reaches)) {
                const edge = direction === "right" || direction === "left" ? expected.horizontal : expected.vertical;
                expectEq(
                    steps <= edge + 1e-3 && edge < steps + 1 + 1e-3,
                    true,
                    `t ${time} ${direction}: the shell edge lies at ${edge} px`,
                );
            }
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.pixelsOutsideTheShellProjectionAreIdentical", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldShockwave(device, new Properties({ ...kWave, shimmerBlur: 1 } as never)), scene);
    const settings = waveSettings(kWave);
    try {
        for (const [poseName, pose] of [
            ["front", kPoseFront],
            ["side", kPoseSide],
        ] as const) {
            setCameraPose(scene, pose);
            const frame = wallFrame(scene);
            const output = await fixture.render(frame);
            await saveToneMapped(`world-shockwave-${poseName}`, output.destination);
            let outside = 0;
            let outsideChanged = 0;
            let inside = 0;
            let insideChanged = 0;
            for (let y = 0; y < kFrameHeight; y++) {
                for (let x = 0; x < kFrameWidth; x++) {
                    const index = pixelIndex(x, y);
                    const kind = classify(scene, settings, frame, x, y);
                    const changed = !samePixel(output.destination, frame.color, index);
                    if (kind === "outside") {
                        outside++;
                        if (changed || output.offset[index * 2] !== 0 || output.offset[index * 2 + 1] !== 0) outsideChanged++;
                    } else if (kind === "inside") {
                        inside++;
                        if (changed) insideChanged++;
                    }
                }
            }
            log(`${poseName}: outside ${outside} px (${outsideChanged} changed), inside ${inside} px (${insideChanged} changed)`);
            expectEq(outside > 2000 && inside > 1000, true, `${poseName}: both pixel classes are populated`);
            expectEq(outsideChanged, 0, `${poseName}: pixels outside the shell's projection are bit-identical`);
            expectEq(insideChanged > 0.9 * inside, true, `${poseName}: pixels whose rays cross the shell are distorted`);
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.beforeStartAndAfterFadeAreIdentity", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const glowing = { ...kWave, ringColour: [0.5, 0.3, 0.1], attenuation: 0.5 };
    const fixture = new DistortionFixture(device, new WorldShockwave(device, new Properties(glowing as never)), scene);
    const pass = fixture.pass as WorldShockwave;
    // The fade ends when the radius reaches maxRadius: at startTime + maxRadius / speed.
    const fadeEnd = 0.25 + 3 / 2;
    try {
        const frame = paintFrame(scene, (ray, x, y) => ({
            color: linearColor(x, y),
            distance: planeDistance(ray, 2, kWallLevel),
            alpha: ((2 * x + y) % 7) / 6,
        }));
        const cases: [string, Record<string, unknown>][] = [
            ["before the start", { time: 0.2 }],
            ["at the end of the fade", { time: fadeEnd }],
            ["after the fade", { time: fadeEnd + 0.5 }],
            ["without bending, glow or dimming", { time: 1, strength: 0, ringColour: [0, 0, 0], attenuation: 0 }],
        ];
        for (const [label, update] of cases) {
            pass.setProperties(new Properties(update as never));
            const output = await fixture.render(frame);
            expectEq(bitwiseEqual(output.destination, frame.color), true, `${label}: every pixel is copied bit for bit`);
            expectEq(
                output.offset.every((value) => value === 0),
                true,
                `${label}: nothing is shifted`,
            );
        }
        pass.setProperties(new Properties({ ...glowing, time: 1 } as never));
        const active = await fixture.render(frame);
        expectEq(bitwiseEqual(active.destination, frame.color), false, "the same shell mid-flight is visible (control)");
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.occludedShellLeavesForegroundUntouched", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldShockwave(device, new Properties({ ...kWave, maxOffset: 4 } as never)), scene);
    const settings = waveSettings(kWave);
    // A green card at distance 2 covers the left half of the frame, in front of the shell (which starts beyond 3).
    const kCardColumns = 64;
    const kCardDistance = 2;
    try {
        const frame = wallFrame(scene, (x) => (x < kCardColumns ? kCardDistance : null));
        const output = await fixture.render(frame);
        await saveToneMapped("world-shockwave-occluded", output.destination);
        let hiddenShell = 0;
        let cardChanged = 0;
        let distortedBehind = 0;
        let maximumGreenBehind = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                const index = pixelIndex(x, y);
                if (x < kCardColumns) {
                    const ray = cameraRay(scene, x, y);
                    if (integrateShockwave(settings, ray.origin, ray.direction, Infinity).length > 0) hiddenShell++;
                    if (!samePixel(output.destination, frame.color, index)) cardChanged++;
                    continue;
                }
                if (!samePixel(output.destination, frame.color, index)) distortedBehind++;
                maximumGreenBehind = Math.max(maximumGreenBehind, output.destination[index * 4 + 1]!);
            }
        }
        const backgroundGreen = linearColor(0, kFrameHeight - 1)[1];
        log(
            `card: ${hiddenShell} px hide the shell, ${cardChanged} changed; behind: ${distortedBehind} distorted, max green ${maximumGreenBehind}`,
        );
        expectEq(hiddenShell > 500, true, "the card hides part of the shell");
        expectEq(cardChanged, 0, "pixels in front of the shell are bit-identical");
        expectEq(distortedBehind > 500, true, "the visible part of the shell is distorted");
        expectEq(maximumGreenBehind <= backgroundGreen + 1e-6, true, `no card colour is refracted into the shell (${maximumGreenBehind})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.deflectionAndCompositeMatchTheShell", async ({ device }) => {
    const scene = poseScene(device, kPoseSide);
    const kMaxOffset = 3;
    const fixture = new DistortionFixture(
        device,
        new WorldShockwave(device, new Properties({ ...kWave, maxOffset: kMaxOffset } as never)),
        scene,
    );
    const settings = waveSettings(kWave);
    try {
        const frame = wallFrame(scene);
        const output = await fixture.render(frame);
        const data = scene.camera.getData();
        const right = [data.cameraU.x, data.cameraU.y, data.cameraU.z];
        const up = [data.cameraV.x, data.cameraV.y, data.cameraV.z];
        const focal = focalPixels(scene);
        let compared = 0;
        let largest = 0;
        let worstDeflection = 0;
        let worstOffset = 0;
        let worstColour = 0;
        let clamped = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                if (classify(scene, settings, frame, x, y) !== "inside") continue;
                const index = pixelIndex(x, y);
                const ray = cameraRay(scene, x, y);
                const expected = integrateShockwave(settings, ray.origin, ray.direction, frame.distance[index]!);
                const theta = [0, 1, 2].map((axis) => output.deflection[index * 4 + axis]!);
                largest = Math.max(largest, Math.hypot(...expected.deflection));
                worstDeflection = Math.max(worstDeflection, Math.hypot(...theta.map((value, axis) => value - expected.deflection[axis]!)));
                // Offset: focal pixels x deflection on the normalised screen axes (y down), clamped to maxOffset.
                const raw = [
                    (focal * theta.reduce((sum, value, axis) => sum + value * right[axis]!, 0)) / Math.hypot(...right),
                    (-focal * theta.reduce((sum, value, axis) => sum + value * up[axis]!, 0)) / Math.hypot(...up),
                ];
                const magnitude = Math.hypot(raw[0]!, raw[1]!);
                const scale = magnitude > kMaxOffset ? kMaxOffset / magnitude : 1;
                if (scale < 1) clamped++;
                const offset = [output.offset[index * 2]!, output.offset[index * 2 + 1]!];
                worstOffset = Math.max(worstOffset, Math.abs(offset[0]! - raw[0]! * scale), Math.abs(offset[1]! - raw[1]! * scale));
                // The wall lies behind the whole shell, so the colour is the bilinear lookup at the shift.
                const sampleX = x + offset[0]!;
                const sampleY = y + offset[1]!;
                if (sampleX >= 0 && sampleY >= 0 && sampleX <= kFrameWidth - 1 && sampleY <= kFrameHeight - 1) {
                    const colour = linearColor(sampleX, sampleY);
                    for (let channel = 0; channel < 3; channel++) {
                        worstColour = Math.max(worstColour, Math.abs(output.destination[index * 4 + channel]! - colour[channel]!));
                    }
                }
                compared++;
            }
        }
        log(
            `${compared} px: largest deflection ${largest.toExponential(3)} rad, errors: deflection ${worstDeflection.toExponential(2)}, offset ${worstOffset.toExponential(2)} px, colour ${worstColour.toExponential(2)}; ${clamped} clamped`,
        );
        expectEq(compared > 1000 && largest > 0 && clamped > 0, true, "the shell is in view, with shifts up to the clamp");
        expectEq(worstDeflection <= kDeflectionTolerance * largest, true, "the kernel integrates the world-space shell");
        expectEq(worstOffset < 1e-3, true, "the shift is the projected deflection, clamped to maxOffset");
        expectEq(worstColour < 1e-5, true, "the colour is read bilinearly at the shifted position");
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.ringAndAttenuationFollowTheShellDensity", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const ringColour: [number, number, number] = [0.5, 0.3, 0.1];
    const kAttenuation = 1.5;
    const glowOnly = { ...kWave, strength: 0, ringColour, attenuation: kAttenuation };
    const fixture = new DistortionFixture(device, new WorldShockwave(device, new Properties(glowOnly as never)), scene);
    const settings = waveSettings(glowOnly);
    const { fade } = shockwaveState(settings);
    try {
        const frame = wallFrame(scene);
        const output = await fixture.render(frame);
        await saveToneMapped("world-shockwave-ring", output.destination);
        let worstRelative = 0;
        let compared = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                if (classify(scene, settings, frame, x, y) !== "inside") continue;
                const index = pixelIndex(x, y);
                const ray = cameraRay(scene, x, y);
                const density = integrateShockwave(settings, ray.origin, ray.direction, frame.distance[index]!).density;
                const transmittance = Math.exp(-kAttenuation * fade * density);
                for (let channel = 0; channel < 3; channel++) {
                    const expected = frame.color[index * 4 + channel]! * transmittance + ringColour[channel]! * fade * density;
                    worstRelative = Math.max(worstRelative, Math.abs(output.destination[index * 4 + channel]! - expected) / expected);
                }
                compared++;
            }
        }
        // The centre ray crosses the shell radially twice: density 2 (up to the midpoint rule's error).
        const centre = pixelIndex(kCenter.x, kCenter.y);
        const centreRed = output.destination[centre * 4]!;
        const expectedCentreRed = frame.color[centre * 4]! * Math.exp(-kAttenuation * fade * 2) + ringColour[0] * fade * 2;
        log(
            `${compared} px: worst relative error ${worstRelative.toExponential(2)}; centre red ${centreRed} vs two radial crossings ${expectedCentreRed}`,
        );
        expectEq(compared > 1000, true, "the shell is in view");
        expectEq(worstRelative < 1e-4, true, "glow and dimming follow the density along the ray");
        expectEq(Math.abs(centreRed - expectedCentreRed) < 1e-3 * expectedCentreRed, true, "two radial crossings count as density 2");
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldShockwave.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const props = { ...kWave, center: [0, 0.5, -0.3], ringColour: [0.2, 0.15, 0.1], attenuation: 0.4, shimmerBlur: 1 };
    const outputs = ["W.dst", "W.offset"];
    const graph = (): ReturnType<typeof buildGraph> =>
        buildGraph(
            device,
            scene,
            [["WorldShockwave", "W", props]],
            [
                ["G.diffuseOpacity", "W.color"],
                ["G.posW", "W.posW"],
            ],
            [...outputs, "G.diffuseOpacity"],
            kSize,
            kSize,
        );
    const results = await coldVsConsecutive(device, scene, graph, outputs, ["camera-reset", "prime", "explicit", "none"]);
    for (const result of results) {
        log(
            `WorldShockwave cold vs consecutive [${result.method}]: ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
        // The pass keeps no state, so even without a cut the consecutive shot equals the cold one.
        expectEq(result.equalFrames, result.frames, `cold = consecutive after ${result.method}`);
    }

    // Explicit time: one graph steps through a clip's frame times; a fresh graph at one of them renders the same bits.
    const kFrameTimes = [0.5, 0.75, 1, 1.25];
    const clip = graph();
    const pass = clip.getPass("W") as WorldShockwave;
    const clipFrames: Float32Array[] = [];
    for (const time of kFrameTimes) {
        pass.setTime(time);
        clip.execute(device.renderContext);
        clipFrames.push(await read(device, clip.getOutput("W.dst")!));
    }
    const fresh = buildGraph(
        device,
        scene,
        [["WorldShockwave", "W", { ...props, time: kFrameTimes[2] }]],
        [
            ["G.diffuseOpacity", "W.color"],
            ["G.posW", "W.posW"],
        ],
        ["W.dst", "G.diffuseOpacity"],
        kSize,
        kSize,
    );
    fresh.execute(device.renderContext);
    expectEq(
        bitwiseEqual(await read(device, fresh.getOutput("W.dst")!), clipFrames[2]!),
        true,
        "a fresh graph at t = 1 matches the clip's frame",
    );
    expectEq(bitwiseEqual(clipFrames[1]!, clipFrames[2]!), false, "the shell moves between frames (control)");
    const source = await read(device, fresh.getOutput("G.diffuseOpacity")!);
    expectEq(bitwiseEqual(clipFrames[2]!, source), false, "the shell is visible in the scene (control)");
});

gpuTest("WorldShockwave.invalidPropertiesKeepPreviousState", ({ device }) => {
    const pass = new WorldShockwave(device, new Properties({ ...kWave, ringColour: [1, 0.5, 0.2] } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { speed: 0 },
        { speed: -2 },
        { thickness: 0 },
        { maxRadius: Number.NaN },
        { strength: 0.06 },
        { falloff: 9 },
        { center: [0, 1] },
        { ringColour: [1, -0.5, 0] },
        { ringColour: "white" },
        { attenuation: -1 },
        { startTime: Number.POSITIVE_INFINITY },
        { stepCount: 0 },
        { maxOffset: 65 },
        { time: "now" },
        { radius: 1 },
        // A valid change in the same update must not be applied either.
        { speed: 5, thickness: -1 },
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
});
