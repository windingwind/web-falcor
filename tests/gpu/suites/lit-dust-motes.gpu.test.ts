/**
 * LitDustMotes GPU tests. Particles come from the emitter-binding hook (its records are tested in
 * particle-emitter-bindings.gpu.test.ts); here the per-mote radiance the lighting kernel writes is checked against the
 * float64 CPU reference moteRadiance (LitDustMotesModel.ts), with the light visibility computed on the CPU by an
 * analytic ray-box test against the stylize scene's two boxes, and a spot light's cone by dustLightSample. Stated
 * bounds:
 *  - visibility equals the CPU ray test for at least 99% of the motes (motes within float32 reach of a shadow edge);
 *  - radiance within 1e-3 relative (+ 1e-6 absolute) of the CPU formula for at least 99% of the motes;
 *  - layer rgb and coverage within 2e-4 of a CPU splat of the GPU radiance on at least 99.5% of the pixels.
 * Determinism: no history, so fresh graphs, other render orders and other shots give the same bits.
 */
import {
    LightType,
    Properties,
    Scene,
    float2,
    float3,
    float4,
    seededUniform,
    type Buffer,
    type Device,
    type RenderGraph,
} from "@web-falcor/falcor";
import {
    LitDustMotes,
    PropertyReader,
    decodeParticleRecords,
    dustLightSample,
    kDefaultDustEmitter,
    kDefaultDustLighting,
    kNoParticleDepth,
    kSplatFixedPointScale,
    kStreamMoteSize,
    moteRadiance,
    particleToPixel,
    particleView,
    particleViewDepth,
    readDustLightingSettings,
    readParticleEmitterSettings,
    type DustLightSample,
    type DustLightingSettings,
    type ParticleRecordData,
    type ParticleView,
    type Vector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, kPoseA, setPose, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kBoxA, kBoxB, kLightDirW, kSize, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";

const kPixelCount = kSize * kSize;
const kMatchShare = 0.99;
const kRelativeTolerance = 1e-3;
const kAbsoluteTolerance = 1e-6;
const kCoverageTolerance = 2e-4;
const kOffShare = 0.005;
const kSky: Vector3 = [0.02, 0.02, 0.03];
/** Intensity of the stylize scene's directional light (makeScene). */
const kSunIntensity: Vector3 = [3, 3, 3];
const kLayerOutputs = ["D.color", "D.depth"];

/** Dust filling the space around the two boxes: 600 motes per second living 4 s, drifting slowly. */
const kDust: Readonly<Record<string, unknown>> = {
    position: [0, 0.9, -0.3],
    boxHalfExtent: [1.6, 0.85, 1.3],
    rate: 600,
    lifetime: 4,
    seed: 12,
    time: 7.3,
    size: 0.03,
    glint: 2,
    glintSharpness: 4,
    tumbleRate: 0.7,
    anisotropy: 0.5,
    ambient: [0.02, 0.02, 0.02],
    softDepthFade: 0,
    visibility: "RayTraced",
};

function settingsOf(properties: Readonly<Record<string, unknown>>): DustLightingSettings {
    const reader = new PropertyReader("LitDustMotes", new Properties(properties as never));
    readParticleEmitterSettings(reader, kDefaultDustEmitter);
    const lighting = readDustLightingSettings(reader, kDefaultDustLighting);
    reader.rejectUnknown();
    return lighting;
}

/** G-buffer (+ CascadedShadowMap "CSM" when `shadowMap`) + the pass "D" + DepthComposite "C" (additive). */
function dustGraph(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>, shadowMap = false): RenderGraph {
    const passes: PassDecl[] = [
        ["LitDustMotes", "D", { ...properties }],
        ["DepthComposite", "C", { alphaMode: "additive" }],
    ];
    const edges: [string, string][] = [
        ["G.posW", "D.posW"],
        ["G.diffuseOpacity", "C.src"],
        ["G.posW", "C.posW"],
        ["D.color", "C.layer"],
        ["D.depth", "C.layerDepth"],
    ];
    if (shadowMap) {
        passes.unshift(["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 1024 }]);
        edges.push(["CSM.shadowMap", "D.shadowMap"], ["CSM.cascadeData", "D.cascadeData"]);
    }
    return buildGraph(device, scene, passes, edges, [...kLayerOutputs, "C.dst", "G.diffuseOpacity"], kSize, kSize);
}

async function preparedScene(device: Device, scene: Scene = makeScene(device, kSky)): Promise<Scene> {
    await warmUp(device, scene);
    scene.camera.resetHistory();
    return scene;
}

/** Floor and a spot light 3 m up pointing straight down with a 25-degree cone (no penumbra), no other light. */
function spotScene(device: Device): Scene {
    const size = 6;
    const vertex = (x: number, z: number) => ({
        position: new float3(x, 0, z),
        normal: new float3(0, 1, 0),
        tangent: new float4(1, 0, 0, 1),
        texCrd: new float2(0, 0),
    });
    const floor = {
        vertices: [vertex(-size, size), vertex(size, size), vertex(size, -size), vertex(-size, -size)],
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: 0,
    };
    const scene = new Scene(
        device,
        [floor],
        [{ basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.6, 0, 0) } }],
        [
            {
                type: LightType.Point,
                posW: new float3(...kSpotPosition),
                dirW: new float3(0, -1, 0),
                intensity: new float3(...kSpotIntensity),
                openingAngle: kSpotAngle,
                penumbraAngle: 0,
            },
        ],
    );
    setPose(scene, kPoseA);
    return scene;
}
const kSpotPosition: Vector3 = [0, 3, -0.3];
const kSpotIntensity: Vector3 = [20, 18, 15];
const kSpotAngle = (25 * Math.PI) / 180;

async function readFloats(device: Device, buffer: Buffer): Promise<Float32Array> {
    const raw = await device.renderContext.readBuffer(buffer);
    return new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4).slice();
}

interface Frame {
    readonly color: Float32Array;
    readonly depth: Float32Array;
    readonly posW: Float32Array;
    readonly records: ParticleRecordData[];
    readonly radiance: Float32Array;
    readonly graph: RenderGraph;
}

async function readFrame(device: Device, graph: RenderGraph): Promise<Frame> {
    const pass = graph.getPass("D") as unknown as LitDustMotes;
    const recordFloats = await readFloats(device, pass.records!);
    const bits = new Uint32Array(recordFloats.buffer);
    return {
        color: await read(device, graph.getOutput("D.color")!),
        depth: await read(device, graph.getOutput("D.depth")!),
        posW: await read(device, graph.getOutput("G.posW")!),
        records: decodeParticleRecords(bits, pass.slotCount),
        radiance: await readFloats(device, pass.moteRadiance!),
        graph,
    };
}

async function renderFrame(device: Device, scene: Scene, properties: Readonly<Record<string, unknown>>, shadowMap = false): Promise<Frame> {
    const graph = dustGraph(device, scene, properties, shadowMap);
    graph.execute(device.renderContext);
    return readFrame(device, graph);
}

function sameFrame(a: Frame, b: Frame): boolean {
    return bitwiseEqual(a.color, b.color) && bitwiseEqual(a.depth, b.depth);
}

/** Slab test: does the ray from `origin` along `direction` hit the box at a positive distance? */
function rayHitsBox(origin: Vector3, direction: Vector3, [low, high]: readonly [readonly number[], readonly number[]]): boolean {
    let near = 0;
    let far = Infinity;
    for (let axis = 0; axis < 3; axis++) {
        const inverse = 1 / direction[axis]!;
        let t0 = (low[axis]! - origin[axis]!) * inverse;
        let t1 = (high[axis]! - origin[axis]!) * inverse;
        if (t0 > t1) [t0, t1] = [t1, t0];
        near = Math.max(near, t0);
        far = Math.min(far, t1);
    }
    return near <= far;
}

/** Distance from a point to the surface of a box (0 inside); motes this close to a box are left out of the shadow check. */
function boxDistance(point: Vector3, [low, high]: readonly [readonly number[], readonly number[]]): number {
    const outside = [0, 1, 2].map((axis) => Math.max(low[axis]! - point[axis]!, 0, point[axis]! - high[axis]!));
    return Math.hypot(...outside);
}

function viewDirection(view: ParticleView, position: Vector3): Vector3 {
    const offset = [0, 1, 2].map((axis) => position[axis]! - view.cameraPosition[axis]!);
    const length = Math.hypot(...offset);
    return offset.map((component) => component / length) as Vector3;
}

function closeTo(gpu: number, cpu: number): boolean {
    return Math.abs(gpu - cpu) <= kRelativeTolerance * Math.abs(cpu) + kAbsoluteTolerance;
}

gpuTest("LitDustMotes.directionalShadowMatchesCpu", async ({ device }) => {
    const scene = await preparedScene(device);
    const lighting = settingsOf(kDust);
    const frame = await renderFrame(device, scene, kDust);
    const view = particleView(scene, kSize, kSize);
    const sun: DustLightSample = dustLightSample([0, 0, 0], {
        kind: "directional",
        direction: [...kLightDirW] as Vector3,
        intensity: kSunIntensity,
    });
    let compared = 0;
    let visibilityMatches = 0;
    let radianceMatches = 0;
    let lit = 0;
    let shadowed = 0;
    frame.records.forEach((record, slot) => {
        if (!(record.lifetime > 0)) return;
        // Motes inside or within 2 cm of a box: inside rays and grazing origins are not what this test is about.
        if (boxDistance(record.position, kBoxA) < 0.02 || boxDistance(record.position, kBoxB) < 0.02) return;
        compared++;
        const occluded = rayHitsBox(record.position, sun.toLight, kBoxA) || rayHitsBox(record.position, sun.toLight, kBoxB);
        const visibility = occluded ? 0 : 1;
        if (visibility === 1) lit++;
        else shadowed++;
        if (frame.radiance[slot * 4 + 3] === visibility) visibilityMatches++;
        const expected = moteRadiance(lighting, record.identity, record.age, viewDirection(view, record.position), sun, visibility);
        if ([0, 1, 2].every((channel) => closeTo(frame.radiance[slot * 4 + channel]!, expected[channel]!))) radianceMatches++;
    });
    log(
        `LitDustMotes sun: compared ${compared} motes (lit ${lit}, shadowed ${shadowed}); visibility matches ${visibilityMatches}, radiance matches ${radianceMatches}`,
    );
    expectEq(lit > 100 && shadowed > 100, true, "control: motes on both sides of the box shadows");
    expectEq(visibilityMatches >= kMatchShare * compared, true, "ray-traced visibility = CPU ray-box test");
    expectEq(radianceMatches >= kMatchShare * compared, true, "mote radiance = CPU formula (HG phase, glint, ambient, shadow)");
});

gpuTest("LitDustMotes.spotConeMatchesCpu", async ({ device }) => {
    const scene = await preparedScene(device, spotScene(device));
    const properties = { ...kDust, visibility: "None", lightIndex: 0, glint: 0, boxHalfExtent: [1.6, 1.2, 1.6], position: [0, 1.3, -0.3] };
    const lighting = settingsOf(properties);
    const frame = await renderFrame(device, scene, properties);
    const view = particleView(scene, kSize, kSize);
    let compared = 0;
    let matches = 0;
    let inside = 0;
    frame.records.forEach((record, slot) => {
        if (!(record.lifetime > 0)) return;
        const sample = dustLightSample(record.position, {
            kind: "point",
            position: kSpotPosition,
            direction: [0, -1, 0],
            intensity: kSpotIntensity,
            openingAngle: kSpotAngle,
        });
        // Leave out motes within 0.2 degrees of the cone edge (float32 cosine).
        const cosTheta = -sample.toLight[1];
        if (Math.abs(Math.acos(Math.min(cosTheta, 1)) - kSpotAngle) < 0.0035) return;
        compared++;
        if (sample.radiance[0] > 0) inside++;
        const expected = moteRadiance(lighting, record.identity, record.age, viewDirection(view, record.position), sample, 1);
        if ([0, 1, 2].every((channel) => closeTo(frame.radiance[slot * 4 + channel]!, expected[channel]!))) matches++;
    });
    log(`LitDustMotes spot: compared ${compared} motes, inside the cone ${inside}, radiance matches ${matches}`);
    expectEq(inside > 50 && compared - inside > 200, true, "control: motes inside and outside the cone");
    expectEq(
        matches >= kMatchShare * compared,
        true,
        "motes are lit inside the spot cone with the inverse-square falloff, ambient outside",
    );
});

gpuTest("LitDustMotes.shadowMapAgreesWithRayTraced", async ({ device }) => {
    const scene = await preparedScene(device);
    const traced = await renderFrame(device, scene, kDust);
    const mapped = await renderFrame(device, scene, { ...kDust, visibility: "ShadowMap" }, true);
    let compared = 0;
    let agree = 0;
    let shadowed = 0;
    traced.records.forEach((record, slot) => {
        if (!(record.lifetime > 0)) return;
        if (boxDistance(record.position, kBoxA) < 0.05 || boxDistance(record.position, kBoxB) < 0.05) return;
        compared++;
        const rayVisible = traced.radiance[slot * 4 + 3]! > 0.5;
        const mapVisible = mapped.radiance[slot * 4 + 3]! > 0.5;
        if (!rayVisible) shadowed++;
        if (rayVisible === mapVisible) agree++;
    });
    log(`LitDustMotes shadow map: compared ${compared}, shadowed (rays) ${shadowed}, agreement ${(agree / compared).toFixed(4)}`);
    expectEq(shadowed > 100, true, "control: shadowed motes");
    // PCF and the shadow-map resolution soften the edges; away from them both agree.
    expectEq(agree >= 0.95 * compared, true, "shadow-map visibility agrees with ray-traced visibility");
});

gpuTest("LitDustMotes.glintsOnlyInsideShafts", async ({ device }) => {
    const scene = await preparedScene(device);
    const withGlint = await renderFrame(device, scene, kDust);
    const withoutGlint = await renderFrame(device, scene, { ...kDust, glint: 0 });
    const later = await renderFrame(device, scene, { ...kDust, time: (kDust["time"] as number) + 0.25 });
    let litChanged = 0;
    let shadowedChanged = 0;
    let lit = 0;
    let twinkled = 0;
    withGlint.records.forEach((record, slot) => {
        if (!(record.lifetime > 0)) return;
        const visible = withGlint.radiance[slot * 4 + 3]! > 0.5;
        const differs = withGlint.radiance[slot * 4] !== withoutGlint.radiance[slot * 4];
        if (visible) {
            lit++;
            if (differs) litChanged++;
            // A quarter second later the flake has tumbled: its brightness changes by more than 10%.
            const now = withGlint.radiance[slot * 4]!;
            const then = later.radiance[slot * 4]!;
            if (Math.abs(then - now) > 0.1 * now) twinkled++;
        } else if (differs) {
            shadowedChanged++;
        }
    });
    log(
        `LitDustMotes glints: lit ${lit}, changed by the glint ${litChanged}; shadowed changed ${shadowedChanged}; twinkled within 0.25 s ${twinkled}`,
    );
    expectEq(litChanged > 0.9 * lit, true, "lit motes carry the glint");
    expectEq(shadowedChanged, 0, "shadowed motes do not glint");
    expectEq(twinkled > 0.3 * lit, true, "lit motes twinkle as their flakes tumble and they cross the shafts");
});

gpuTest("LitDustMotes.depthOcclusionMatchesCpuSplat", async ({ device }) => {
    const scene = await preparedScene(device);
    let allMatch = true;
    const lines: string[] = [];
    for (const softDepthFade of [0, 0.15]) {
        const properties = { ...kDust, softDepthFade };
        const lighting = settingsOf(properties);
        const frame = await renderFrame(device, scene, properties);
        const view = particleView(scene, kSize, kSize);
        const sceneDepth = new Float64Array(kPixelCount).map((_, pixel) =>
            frame.posW[pixel * 4 + 3] === 0
                ? kNoParticleDepth
                : particleViewDepth(view, [frame.posW[pixel * 4]!, frame.posW[pixel * 4 + 1]!, frame.posW[pixel * 4 + 2]!]),
        );
        const expected = new Float64Array(kPixelCount * 4);
        let hidden = 0;
        frame.records.forEach((record, slot) => {
            if (!(record.lifetime > 0)) return;
            const depth = particleViewDepth(view, record.position);
            if (depth < lighting.near) return;
            const diameter = lighting.size * 2 ** (lighting.sizeVariation * (2 * seededUniform(record.identity, 0, kStreamMoteSize) - 1));
            const projected = (0.5 * diameter * view.focalPixels) / depth;
            const radius = Math.min(Math.max(projected, 0.75), lighting.maxSpriteRadius);
            const peak = lighting.opacity * Math.min(1, (projected * projected) / (radius * radius));
            const [cx, cy] = particleToPixel(view, record.position);
            for (let y = Math.max(Math.floor(cy - radius), 0); y <= Math.min(Math.floor(cy + radius), kSize - 1); y++) {
                for (let x = Math.max(Math.floor(cx - radius), 0); x <= Math.min(Math.floor(cx + radius), kSize - 1); x++) {
                    const normalised = Math.hypot(x + 0.5 - cx, y + 0.5 - cy) / radius;
                    if (normalised >= 1) continue;
                    const surface = sceneDepth[y * kSize + x]!;
                    const visibility =
                        softDepthFade > 0 ? Math.min(Math.max((surface - depth) / softDepthFade, 0), 1) : depth < surface ? 1 : 0;
                    if (visibility < 1) hidden++;
                    const weight = peak * (1 - normalised * normalised) ** 2 * visibility;
                    const coverage = Math.floor(weight * kSplatFixedPointScale + 0.5);
                    if (coverage === 0) continue;
                    for (let channel = 0; channel < 3; channel++) {
                        expected[(y * kSize + x) * 4 + channel]! +=
                            Math.floor(Math.fround(frame.radiance[slot * 4 + channel]!) * weight * kSplatFixedPointScale + 0.5) /
                            kSplatFixedPointScale;
                    }
                    expected[(y * kSize + x) * 4 + 3]! += coverage / kSplatFixedPointScale;
                }
            }
        });
        let off = 0;
        let litPixels = 0;
        for (let pixel = 0; pixel < kPixelCount; pixel++) {
            const alpha = Math.min(expected[pixel * 4 + 3]!, 1);
            if (alpha > 0) litPixels++;
            const errors = [0, 1, 2].map((channel) => Math.abs(frame.color[pixel * 4 + channel]! - expected[pixel * 4 + channel]!));
            if (Math.max(...errors, Math.abs(frame.color[pixel * 4 + 3]! - alpha)) > kCoverageTolerance) off++;
        }
        allMatch &&= litPixels > 300 && hidden > 50 && off <= kOffShare * kPixelCount;
        lines.push(`fade ${softDepthFade}: lit px ${litPixels}, hidden samples ${hidden}, off ${off}`);
    }
    log(`LitDustMotes depth: ${lines.join("; ")}`);
    expectEq(allMatch, true, "layer = CPU splat of the mote radiance with the (soft) depth test; the boxes hide part of the motes");
});

gpuTest("LitDustMotes.seededDeterminismAndHistoryFreeTime", async ({ device }) => {
    const scene = await preparedScene(device);
    const time = kDust["time"] as number;
    const first = await renderFrame(device, scene, kDust);
    const second = await renderFrame(device, scene, kDust);
    const otherSeed = await renderFrame(device, scene, { ...kDust, seed: 13 });
    const graph = dustGraph(device, scene, { ...kDust, time: time - 2 });
    const pass = graph.getPass("D") as unknown as LitDustMotes;
    for (const earlier of [time - 2, time - 1]) {
        pass.setTime(earlier);
        graph.execute(device.renderContext);
    }
    pass.setTime(time);
    graph.execute(device.renderContext);
    const sequenced = await readFrame(device, graph);
    const lit = first.color.filter((value, index) => index % 4 === 3 && value > 0).length;
    const historyFree = sameFrame(sequenced, first) || sameFrame(sequenced, second);
    log(
        `LitDustMotes seeds: fresh graphs bitwise ${sameFrame(first, second)}; lit px ${lit}; other seed differs ${!sameFrame(first, otherSeed)}; ` +
            `t after t-2, t-1 = t direct ${historyFree}`,
    );
    expectEq(lit > 300, true, "control: the layer shows motes");
    expectEq(sameFrame(first, second), true, "two fresh graphs give the same layer bit for bit");
    expectEq(sameFrame(first, otherSeed), false, "another seed gives other motes");
    expectEq(historyFree, true, "time t evaluates to the same bits with or without earlier frames");
});

gpuTest("LitDustMotes.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const outputs = ["C.dst", ...kLayerOutputs];
    const results = await coldVsConsecutive(device, scene, () => dustGraph(device, scene, kDust), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results) {
        log(
            `LitDustMotes cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames} (cold drift ${result.coldDrift})`,
        );
    }
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("LitDustMotes.zeroCountOrOpacityIsIdentity", async ({ device }) => {
    const scene = await preparedScene(device);
    let identical = true;
    const results: string[] = [];
    for (const [name, update] of [
        ["no particles", { rate: 0 }],
        ["opacity 0", { opacity: 0 }],
    ] as const) {
        const frame = await renderFrame(device, scene, { ...kDust, ...update });
        const composite = await read(device, frame.graph.getOutput("C.dst")!);
        const source = await read(device, frame.graph.getOutput("G.diffuseOpacity")!);
        const empty = frame.color.every((value) => value === 0);
        const noDepth = frame.depth.every((value, index) => index % 4 !== 0 || value === Math.fround(kNoParticleDepth));
        const same = bitwiseEqual(composite, source);
        identical &&= empty && noDepth && same;
        results.push(`${name}: empty ${empty}, no depth ${noDepth}, composite = src ${same}`);
    }
    log(`LitDustMotes identity: ${results.join("; ")}`);
    expectEq(identical, true, "no particles or opacity 0: empty layer, DepthComposite output = scene colour bit for bit");
});

gpuTest("LitDustMotes.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const pass = new LitDustMotes(device, new Properties({ ...kDust } as never));
    const before = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { visibility: "Raytraced" },
        { visibility: 2 },
        { lightIndex: -2 },
        { anisotropy: 1 },
        { glintSharpness: 0 },
        { ambient: [-1, 0, 0] },
        { albedo: [1, 1] },
        { rate: -1 },
        { dustDensity: 1 },
        // A valid change in the same update must not be applied either.
        { brightness: 2, tumbleRate: -1 },
    ];
    let rejectedAll = true;
    let unchanged = true;
    for (const update of invalidUpdates) {
        rejectedAll &&= throws(() => pass.setProperties(new Properties(update as never)));
        unchanged &&= JSON.stringify(pass.getProperties().toJSON()) === before;
    }
    pass.setProperties(pass.getProperties());
    const roundTrip = JSON.stringify(pass.getProperties().toJSON()) === before;
    log(`LitDustMotes atomic: rejected all ${rejectedAll}, unchanged ${unchanged}, round trip ${roundTrip}`);
    expectEq(rejectedAll && unchanged, true, "every invalid update throws and leaves the settings unchanged");
    expectEq(roundTrip, true, "getProperties round-trips through setProperties");
});

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}
