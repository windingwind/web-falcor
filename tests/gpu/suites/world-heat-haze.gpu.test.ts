/**
 * WorldHeatHaze tests on synthetic frames: a camera, per pixel a colour and the distance to a floor (y = 0) and a back
 * wall (z = -3), and a box or ellipsoid of hot air standing on the floor. Expectations come from the host mirror of the
 * field (HeatHazeField.ts integrateHeatHaze: the region along each ray, the depth clip and the noise integral) and from
 * the camera projection, not from the kernel:
 *  - pixels whose visible ray misses the region copy the input bit for bit, from two camera poses;
 *  - strength 0 is the identity;
 *  - an occluder in front of the region keeps its pixels and does not smear into the haze;
 *  - the deflection is the world-space integral of the field (two poses, and the same ray from two camera positions);
 *  - the composite reads the colour at the projected shift;
 *  - explicit time advects the noise and replays exactly; cold and consecutive renders match; updates are atomic.
 */
import { Properties, type Scene } from "@web-falcor/falcor";
import {
    WorldHeatHaze,
    integrateHeatHaze,
    readWorldHeatHazeSettings,
    kDefaultWorldHeatHazeSettings,
    type WorldVector3,
    type WorldHeatHazeSettings,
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

const kPoseFront: CameraPose = { position: [0, 1.4, 4], target: [0, 0.5, 0] };
const kPoseSide: CameraPose = { position: [3.2, 1.8, 2.6], target: [0, 0.4, -0.3] };
const kWallLevel = -3;
/** A box of hot air on the floor, strong enough for shifts of several pixels at this frame size. */
const kHaze: Record<string, unknown> = {
    center: [0, 0.6, 0],
    halfExtent: [1.4, 0.6, 0.9],
    verticalFade: 0.5,
    edgeSoftness: 0.25,
    strength: 4e-3,
    frequency: 3,
    octaves: 2,
    flowVelocity: [0.1, 0.9, 0],
    time: 2.75,
    seed: 21,
};
// Float32 kernel against the double-precision mirror: the noise gradient is continuous, so only rounding differs.
const kDeflectionTolerance = 2e-3;

function hazeSettings(update: Record<string, unknown>): WorldHeatHazeSettings {
    return readWorldHeatHazeSettings(new Properties(update as never), kDefaultWorldHeatHazeSettings);
}

/** The settings with the region grown (positive) or shrunk (negative) by `margin` on every side. */
function withMargin(settings: WorldHeatHazeSettings, margin: number): WorldHeatHazeSettings {
    return { ...settings, halfExtent: settings.halfExtent.map((value) => value + margin) as WorldVector3 };
}

/** Floor and back wall in the linear test colour; `occluder` may override a pixel. */
function roomFrame(scene: Scene, occluder?: (x: number, y: number) => number | null): Frame {
    return paintFrame(scene, (ray, x, y) => {
        const near = occluder?.(x, y) ?? null;
        if (near !== null) return { color: [0, 1, 0], distance: near };
        const distances = [planeDistance(ray, 1, 0), planeDistance(ray, 2, kWallLevel)].filter((value) => value !== null);
        return { color: linearColor(x, y), distance: distances.length > 0 ? Math.min(...distances) : null };
    });
}

/** The visible ray of a pixel crosses the region by more than a boundary band, or misses it with margin. */
function classify(scene: Scene, settings: WorldHeatHazeSettings, frame: Frame, x: number, y: number): "inside" | "outside" | "band" {
    const ray = cameraRay(scene, x, y);
    const distance = frame.distance[pixelIndex(x, y)]!;
    if (integrateHeatHaze(withMargin(settings, 1e-3), ray.origin, ray.direction, distance).length === 0) return "outside";
    if (integrateHeatHaze(withMargin(settings, -0.05), ray.origin, ray.direction, distance).length > 0.05) return "inside";
    return "band";
}

gpuTest("WorldHeatHaze.raysMissingTheRegionAreBitIdentical", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldHeatHaze(device, new Properties(kHaze as never)), scene);
    try {
        for (const shape of ["Box", "Ellipsoid"]) {
            for (const [poseName, pose] of [
                ["front", kPoseFront],
                ["side", kPoseSide],
            ] as const) {
                for (const shimmerBlur of [0, 2]) {
                    setCameraPose(scene, pose);
                    fixture.setProperties({ shape, shimmerBlur });
                    const settings = hazeSettings({ ...kHaze, shape });
                    const frame = roomFrame(scene);
                    const output = await fixture.render(frame);
                    if (shimmerBlur === 0) await saveToneMapped(`world-heat-haze-${shape.toLowerCase()}-${poseName}`, output.destination);
                    let outside = 0;
                    let outsideChanged = 0;
                    let inside = 0;
                    let insideChanged = 0;
                    let offsetSum = 0;
                    for (let y = 0; y < kFrameHeight; y++) {
                        for (let x = 0; x < kFrameWidth; x++) {
                            const index = pixelIndex(x, y);
                            const kind = classify(scene, settings, frame, x, y);
                            const changed = !samePixel(output.destination, frame.color, index);
                            if (kind === "outside") {
                                outside++;
                                const offsetIsZero = output.offset[index * 2] === 0 && output.offset[index * 2 + 1] === 0;
                                if (changed || !offsetIsZero) outsideChanged++;
                            } else if (kind === "inside") {
                                inside++;
                                if (changed) insideChanged++;
                                offsetSum += Math.hypot(output.offset[index * 2]!, output.offset[index * 2 + 1]!);
                            }
                        }
                    }
                    const label = `${shape} ${poseName} blur ${shimmerBlur}`;
                    log(
                        `${label}: outside ${outside} px (${outsideChanged} changed), inside ${inside} px (${insideChanged} changed), mean shift ${(offsetSum / inside).toFixed(2)} px`,
                    );
                    expectEq(outside > 2000 && inside > 500, true, `${label}: both pixel classes are populated`);
                    expectEq(outsideChanged, 0, `${label}: pixels whose rays miss the region are bit-identical`);
                    expectEq(insideChanged > 0.95 * inside, true, `${label}: pixels whose rays cross the region are distorted`);
                }
            }
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.zeroStrengthIsIdentity", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(
        device,
        new WorldHeatHaze(device, new Properties({ ...kHaze, strength: 0, shimmerBlur: 2 } as never)),
        scene,
    );
    try {
        // Alpha varies per pixel: the pass must carry it through untouched.
        const frame = paintFrame(scene, (ray, x, y) => ({
            color: linearColor(x, y),
            distance: planeDistance(ray, 2, kWallLevel),
            alpha: ((x + 3 * y) % 5) / 4,
        }));
        const zeroStrength = await fixture.render(frame);
        expectEq(bitwiseEqual(zeroStrength.destination, frame.color), true, "strength 0 copies every pixel bit for bit");
        expectEq(
            zeroStrength.offset.every((value) => value === 0),
            true,
            "strength 0 shifts nothing",
        );
        fixture.setProperties({ strength: 4e-3, maxOffset: 0, shimmerBlur: 0 });
        const zeroReach = await fixture.render(frame);
        expectEq(bitwiseEqual(zeroReach.destination, frame.color), true, "maxOffset 0 without blur copies every pixel");
        fixture.setProperties({ maxOffset: 16 });
        const active = await fixture.render(frame);
        expectEq(bitwiseEqual(active.destination, frame.color), false, "the same haze with strength is visible (control)");
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.occludedHazeLeavesForegroundUntouched", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldHeatHaze(device, new Properties(kHaze as never)), scene);
    const settings = hazeSettings(kHaze);
    // A green card at distance 2 covers the left half of the frame, in front of the region (which starts beyond 3).
    const kCardColumns = 64;
    const kCardDistance = 2;
    try {
        const frame = roomFrame(scene, (x) => (x < kCardColumns ? kCardDistance : null));
        const output = await fixture.render(frame);
        await saveToneMapped("world-heat-haze-occluded", output.destination);
        let hiddenHaze = 0;
        let cardChanged = 0;
        let distortedBehind = 0;
        let maximumGreenBehind = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                const index = pixelIndex(x, y);
                const ray = cameraRay(scene, x, y);
                if (x < kCardColumns) {
                    if (integrateHeatHaze(settings, ray.origin, ray.direction, Infinity).length > 0) hiddenHaze++;
                    if (!samePixel(output.destination, frame.color, index)) cardChanged++;
                    continue;
                }
                if (!samePixel(output.destination, frame.color, index)) distortedBehind++;
                maximumGreenBehind = Math.max(maximumGreenBehind, output.destination[index * 4 + 1]!);
            }
        }
        const backgroundGreen = linearColor(0, kFrameHeight - 1)[1];
        log(
            `card: ${hiddenHaze} px hide the region, ${cardChanged} changed; behind: ${distortedBehind} distorted, max green ${maximumGreenBehind}`,
        );
        expectEq(hiddenHaze > 1000, true, "the card hides part of the region");
        expectEq(cardChanged, 0, "pixels in front of the region are bit-identical");
        expectEq(distortedBehind > 1000, true, "the visible part of the region is distorted");
        expectEq(maximumGreenBehind <= backgroundGreen + 1e-6, true, `no card colour is refracted into the haze (${maximumGreenBehind})`);
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.deflectionIsAFunctionOfWorldPosition", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldHeatHaze(device, new Properties(kHaze as never)), scene);
    const settings = hazeSettings(kHaze);
    try {
        for (const [poseName, pose] of [
            ["front", kPoseFront],
            ["side", kPoseSide],
        ] as const) {
            setCameraPose(scene, pose);
            const frame = roomFrame(scene);
            const output = await fixture.render(frame);
            let largest = 0;
            let worstError = 0;
            let compared = 0;
            for (let y = 0; y < kFrameHeight; y++) {
                for (let x = 0; x < kFrameWidth; x++) {
                    if (classify(scene, settings, frame, x, y) !== "inside") continue;
                    const index = pixelIndex(x, y);
                    const ray = cameraRay(scene, x, y);
                    const expected = integrateHeatHaze(settings, ray.origin, ray.direction, frame.distance[index]!);
                    const actual = [0, 1, 2].map((axis) => output.deflection[index * 4 + axis]!);
                    largest = Math.max(largest, Math.hypot(...expected.deflection));
                    worstError = Math.max(worstError, Math.hypot(...actual.map((value, axis) => value - expected.deflection[axis]!)));
                    const lengthError = Math.abs(output.deflection[index * 4 + 3]! - expected.length);
                    worstError = Math.max(worstError, lengthError * largest);
                    compared++;
                }
            }
            log(
                `${poseName}: ${compared} px, largest deflection ${largest.toExponential(3)} rad, worst error ${worstError.toExponential(3)}`,
            );
            expectEq(compared > 1000 && largest > 0, true, `${poseName}: the region is in view`);
            expectEq(worstError <= kDeflectionTolerance * largest, true, `${poseName}: the kernel integrates the world-space field`);
        }

        // The same world ray seen from two camera positions on it: the centre pixel's ray is the camera's forward axis.
        const center = { x: (kFrameWidth - 1) / 2, y: (kFrameHeight - 1) / 2 };
        setCameraPose(scene, kPoseFront);
        const far = (await fixture.render(roomFrame(scene))).deflection.slice(pixelIndex(center.x, center.y) * 4).slice(0, 4);
        const direction = cameraRay(scene, center.x, center.y).direction;
        const kAdvance = 2;
        const nearPosition = kPoseFront.position.map((value, axis) => value + kAdvance * direction[axis]!) as WorldVector3;
        setCameraPose(scene, { position: nearPosition, target: kPoseFront.target });
        const near = (await fixture.render(roomFrame(scene))).deflection.slice(pixelIndex(center.x, center.y) * 4).slice(0, 4);
        const difference = Math.hypot(far[0]! - near[0]!, far[1]! - near[1]!, far[2]! - near[2]!);
        log(
            `same ray from two positions: |theta| ${Math.hypot(far[0]!, far[1]!, far[2]!).toExponential(3)}, difference ${difference.toExponential(3)}`,
        );
        expectEq(Math.hypot(far[0]!, far[1]!, far[2]!) > 0, true, "the centre ray crosses the region");
        expectEq(
            difference <= 1e-4 * Math.hypot(far[0]!, far[1]!, far[2]!),
            true,
            "moving the camera along a ray keeps that ray's deflection",
        );
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.compositeReadsTheShiftedColour", async ({ device }) => {
    // The region floats in front of the wall alone, so every tap lies behind it; the colour is linear in the pixel
    // position, so the bilinear lookup at the shifted position is exactly linearColor there.
    // Shifts reach about 1 px at this frame size; a small limit makes the clamp visible too.
    const kMaxOffset = 0.75;
    const floating = { ...kHaze, center: [0, 1, 0], strength: 8e-3, maxOffset: kMaxOffset };
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldHeatHaze(device, new Properties(floating as never)), scene);
    try {
        const frame = paintFrame(scene, (ray, x, y) => ({ color: linearColor(x, y), distance: planeDistance(ray, 2, kWallLevel) }));
        const output = await fixture.render(frame);
        await saveToneMapped("world-heat-haze-composite", output.destination);
        const data = scene.camera.getData();
        const right = [data.cameraU.x, data.cameraU.y, data.cameraU.z];
        const up = [data.cameraV.x, data.cameraV.y, data.cameraV.z];
        const rightLength = Math.hypot(...right);
        const upLength = Math.hypot(...up);
        const focal = focalPixels(scene);
        let shifted = 0;
        let clamped = 0;
        let worstOffset = 0;
        let worstColour = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                const index = pixelIndex(x, y);
                const theta = [0, 1, 2].map((axis) => output.deflection[index * 4 + axis]!);
                if (theta.every((value) => value === 0)) continue;
                const raw = [
                    (focal * theta.reduce((sum, value, axis) => sum + value * right[axis]!, 0)) / rightLength,
                    (-focal * theta.reduce((sum, value, axis) => sum + value * up[axis]!, 0)) / upLength,
                ];
                const magnitude = Math.hypot(raw[0]!, raw[1]!);
                const scale = magnitude > kMaxOffset ? kMaxOffset / magnitude : 1;
                if (scale < 1) clamped++;
                const expectedOffset = [raw[0]! * scale, raw[1]! * scale];
                const actualOffset = [output.offset[index * 2]!, output.offset[index * 2 + 1]!];
                worstOffset = Math.max(worstOffset, ...actualOffset.map((value, axis) => Math.abs(value - expectedOffset[axis]!)));
                // Compare the colour where all four bilinear taps lie inside the frame (no edge clamp).
                const sampleX = x + actualOffset[0]!;
                const sampleY = y + actualOffset[1]!;
                if (sampleX < 0 || sampleY < 0 || sampleX > kFrameWidth - 1 || sampleY > kFrameHeight - 1) continue;
                const expectedColour = linearColor(sampleX, sampleY);
                for (let channel = 0; channel < 3; channel++) {
                    worstColour = Math.max(worstColour, Math.abs(output.destination[index * 4 + channel]! - expectedColour[channel]!));
                }
                shifted++;
            }
        }
        log(
            `composite: ${shifted} px compared (${clamped} clamped to maxOffset), worst offset error ${worstOffset.toExponential(2)} px, worst colour error ${worstColour.toExponential(2)}`,
        );
        expectEq(shifted > 1000 && clamped > 0, true, "shifted and clamped pixels are present");
        expectEq(worstOffset < 1e-3, true, "offset = focal pixels x deflection on the screen axes, clamped to maxOffset");
        expectEq(worstColour < 1e-5, true, "the colour is read bilinearly at the shifted position");
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.explicitTimeAdvectsAndReplays", async ({ device }) => {
    const scene = poseScene(device, kPoseFront);
    const fixture = new DistortionFixture(device, new WorldHeatHaze(device, new Properties(kHaze as never)), scene);
    const settings = hazeSettings(kHaze);
    try {
        const frame = roomFrame(scene);
        const pass = fixture.pass as WorldHeatHaze;
        pass.setTime(0);
        const first = await fixture.render(frame);
        pass.setTime(0.5);
        const later = await fixture.render(frame);
        pass.setTime(0);
        const replay = await fixture.render(frame);
        expectEq(bitwiseEqual(replay.destination, first.destination), true, "rendering time 0 again repeats it bit for bit");
        let changedInside = 0;
        let changedOutside = 0;
        for (let y = 0; y < kFrameHeight; y++) {
            for (let x = 0; x < kFrameWidth; x++) {
                const kind = classify(scene, settings, frame, x, y);
                const changed = !samePixel(later.destination, first.destination, pixelIndex(x, y));
                if (kind === "outside" && changed) changedOutside++;
                if (kind === "inside" && changed) changedInside++;
            }
        }
        log(`time 0 -> 0.5: ${changedInside} region pixels changed, ${changedOutside} outside`);
        expectEq(changedInside > 1000, true, "the haze moves with time");
        expectEq(changedOutside, 0, "time leaves the rest of the frame alone");

        // A fresh pass at time 0.5 renders what the pass that had seen time 0 rendered at 0.5.
        const cold = new DistortionFixture(device, new WorldHeatHaze(device, new Properties({ ...kHaze, time: 0.5 } as never)), scene);
        try {
            const coldOutput = await cold.render(frame);
            expectEq(bitwiseEqual(coldOutput.destination, later.destination), true, "cold = consecutive at an explicit time");
            expectEq(bitwiseEqual(coldOutput.deflection, later.deflection), true, "deflection too");
        } finally {
            cold.dispose();
        }
    } finally {
        fixture.dispose();
    }
});

gpuTest("WorldHeatHaze.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const props = { ...kHaze, center: [0, 0.6, -0.3], halfExtent: [1.6, 0.6, 1.2], time: 1.5, shimmerBlur: 1 };
    const outputs = ["H.dst", "H.offset"];
    const graph = (): ReturnType<typeof buildGraph> =>
        buildGraph(
            device,
            scene,
            [["WorldHeatHaze", "H", props]],
            [
                ["G.diffuseOpacity", "H.color"],
                ["G.posW", "H.posW"],
            ],
            [...outputs, "G.diffuseOpacity"],
            kSize,
            kSize,
        );
    const results = await coldVsConsecutive(device, scene, graph, outputs, ["camera-reset", "prime", "explicit", "none"]);
    for (const result of results) {
        log(
            `WorldHeatHaze cold vs consecutive [${result.method}]: ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
        // The pass keeps no state, so even without a cut the consecutive shot equals the cold one.
        expectEq(result.equalFrames, result.frames, `cold = consecutive after ${result.method}`);
    }
    const check = graph();
    check.execute(device.renderContext);
    const distorted = await read(device, check.getOutput("H.dst")!);
    const source = await read(device, check.getOutput("G.diffuseOpacity")!);
    expectEq(bitwiseEqual(distorted, source), false, "the haze is visible in the cold-vs-consecutive scene (control)");
});

gpuTest("WorldHeatHaze.invalidPropertiesKeepPreviousState", ({ device }) => {
    const pass = new WorldHeatHaze(device, new Properties({ ...kHaze, shape: "Ellipsoid" } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { strength: -1e-3 },
        { strength: 1 },
        { shape: "Cylinder" },
        { shape: 0 },
        { center: [0, 1] },
        { halfExtent: [1, -1, 1] },
        { flowVelocity: [0, "up", 0] },
        { octaves: 5 },
        { frequency: Number.POSITIVE_INFINITY },
        { stepCount: 1.5 },
        { maxOffset: -1 },
        { shimmerBlur: 17 },
        { time: Number.NaN },
        { seed: 2 ** 32 },
        // The noise domain check spans several properties: this drift leaves it.
        { time: 1e5 },
        { region: "Box" },
        // A valid change in the same update must not be applied either.
        { strength: 1e-3, octaves: 0 },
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
