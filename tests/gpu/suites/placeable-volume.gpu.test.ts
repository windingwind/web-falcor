/**
 * PlaceableVolume tests. Most run on synthetic frames: the camera sits at the origin looking down -z, the colour is
 * uploaded, and posW is either background (w = 0) or an opaque plane computed per pixel, so every expectation follows
 * from the documented model on the CPU (box chords, Beer-Lambert, the fire ramp integrated finely) rather than from
 * the implementation. The procedural, determinism and GridVolume tests use a G-buffer of the stylize test scene.
 */

import {
    LightType,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    Scene,
    float2,
    float3,
    float4,
    initScripting,
    inverse,
    runSceneScript,
    type Device,
    type Texture,
} from "@web-falcor/falcor";
import { PlaceableVolume, boxWorldToField, fireEmission, packVolumeField, type VolumeField } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive } from "./fx-helpers.js";
import { bitwiseEqual, kSize, log, makeScene, read, type V3 } from "./stylize-helpers.js";

const kWidth = 96;
const kHeight = 96;
const kBackground: V3 = [0.5, 0.7, 0.9];
// The placed box of the synthetic tests: 1 m on a side, 4 m in front of the camera.
const kBoxCenter: V3 = [0, 0, -4];
const kBoxSize: V3 = [1, 1, 1];
// Float32 products of 64 per-step exponentials against one exponential of the summed depth.
const kTransmittanceTolerance = 2e-5;
// Pixels whose ray grazes a box edge: the chord changes faster there than the f32 / f64 ray directions agree.
const kSilhouetteChordJump = 1e-3;

type Vec3 = [number, number, number];

/** A frame of inputs: colour and posW, RGBA32Float, row-major from the top. */
interface Frame {
    readonly color: Float32Array;
    readonly position: Float32Array;
}

/** A scene used for its camera only: at the origin looking down -z, square aspect. */
function cameraScene(device: Device): Scene {
    const scene = makeScene(device);
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(kWidth / kHeight);
    return scene;
}

/** Camera ray of a pixel centre, as PlaceableVolume.cs.slang's pixelRay computes it (in double precision). */
function pixelRay(scene: Scene, x: number, y: number, offset = 0): Vec3 {
    const inverseViewProj = inverse(scene.camera.getViewProjMatrix());
    const ndc = [((x + 0.5 + offset) / kWidth) * 2 - 1, 1 - ((y + 0.5 + offset) / kHeight) * 2, 0, 1];
    const world = [0, 1, 2, 3].map((row) => [0, 1, 2, 3].reduce((sum, k) => sum + inverseViewProj.get(row, k) * ndc[k]!, 0));
    const point = [world[0]! / world[3]!, world[1]! / world[3]!, world[2]! / world[3]!];
    const length = Math.hypot(...point);
    return [point[0]! / length, point[1]! / length, point[2]! / length];
}

/** Entry and exit distances of a camera ray (from the origin) through the placed box, [0, 0] when it misses. */
function boxSpan(direction: Vec3, center: V3 = kBoxCenter, size: V3 = kBoxSize): [number, number] {
    const toField = boxWorldToField({ center, size, rotation: [0, 0, 0] });
    const origin = [0, 1, 2].map((row) => toField.get(row, 3));
    const dir = [0, 1, 2].map(
        (row) => toField.get(row, 0) * direction[0] + toField.get(row, 1) * direction[1] + toField.get(row, 2) * direction[2],
    );
    let near = -Infinity;
    let far = Infinity;
    for (let axis = 0; axis < 3; axis++) {
        const t0 = (0 - origin[axis]!) / dir[axis]!;
        const t1 = (1 - origin[axis]!) / dir[axis]!;
        near = Math.max(near, Math.min(t0, t1));
        far = Math.min(far, Math.max(t0, t1));
    }
    return near < far && far > 0 ? [Math.max(near, 0), far] : [0, 0];
}

/** A uniform colour over background posW (w = 0), or over an opaque plane z = planeZ where `covered(x, y)`. */
function makeFrame(scene: Scene, color: V3, planeZ?: number, covered: (x: number, y: number) => boolean = () => true): Frame {
    const colors = new Float32Array(kWidth * kHeight * 4);
    const positions = new Float32Array(kWidth * kHeight * 4);
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const i = (y * kWidth + x) * 4;
            colors.set([...color, 1], i);
            if (planeZ !== undefined && covered(x, y)) {
                const d = pixelRay(scene, x, y);
                const t = planeZ / d[2];
                positions.set([d[0] * t, d[1] * t, d[2] * t, 1], i);
            }
        }
    }
    return { color: colors, position: positions };
}

/** A field of constant density (temperature 0). */
function constantField(density: number, resolution = 8): VolumeField {
    const voxels = resolution ** 3;
    return { width: resolution, height: resolution, depth: resolution, density: new Float32Array(voxels).fill(density) };
}

/** The pass in a one-pass graph fed with uploaded inputs. */
class VolumeFixture {
    readonly pass: PlaceableVolume;
    readonly graph: RenderGraph;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        properties: Record<string, unknown>,
        field?: VolumeField,
    ) {
        this.pass = new PlaceableVolume(mDevice, new Properties(properties as never));
        if (field) this.pass.setField(field);
        this.graph = new RenderGraph(mDevice, "PlaceableVolumeTest");
        this.graph.onResize(kWidth, kHeight);
        this.graph.addPass(this.pass, "V");
        this.graph.markOutput("V.dst");
        this.graph.setScene(scene);
    }

    async render(frame: Frame): Promise<Float32Array> {
        this.release();
        this.mInputs = [frame.color, frame.position].map((data) =>
            this.mDevice.createTexture2D(kWidth, kHeight, ResourceFormat.RGBA32Float, 1, 1, data, ResourceBindFlags.ShaderResource),
        );
        this.graph.setInput("V.color", this.mInputs[0]!);
        this.graph.setInput("V.posW", this.mInputs[1]!);
        this.graph.execute(this.mDevice.renderContext);
        return read(this.mDevice, this.graph.getOutput("V.dst")!);
    }

    dispose(): void {
        this.pass.dispose(this.mDevice.renderContext);
        this.release();
    }

    private release(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** Box placement of the synthetic tests, scattering and ambient off (pure absorption). */
const kAbsorbingBox = {
    source: "Field",
    center: kBoxCenter,
    size: kBoxSize,
    albedo: [0, 0, 0],
    ambient: [0, 0, 0],
    shadowSteps: 0,
};

/** True when the chord of pixel (x, y) is stable under a 1/100 pixel shift (not on the box's silhouette). */
function awayFromSilhouette(scene: Scene, x: number, y: number): boolean {
    const chord = (offset: number): number => {
        const [near, far] = boxSpan(pixelRay(scene, x, y, offset));
        return far - near;
    };
    return Math.abs(chord(0.01) - chord(-0.01)) < kSilhouetteChordJump;
}

gpuTest("PlaceableVolume.constantBoxTransmittance", async ({ device }) => {
    const scene = cameraScene(device);
    const sigma = 1.5;
    const fixture = new VolumeFixture(device, scene, { ...kAbsorbingBox, densityScale: sigma }, constantField(1));
    const frame = makeFrame(scene, kBackground);
    const output = await fixture.render(frame);
    let inside = 0;
    let worst = 0;
    let outsideChanged = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const [near, far] = boxSpan(pixelRay(scene, x, y));
            const i = (y * kWidth + x) * 4;
            if (far === 0) {
                if (!bitwiseEqual(output.subarray(i, i + 4), frame.color.subarray(i, i + 4))) outsideChanged++;
                continue;
            }
            if (!awayFromSilhouette(scene, x, y)) continue;
            inside++;
            const expected = Math.exp(-sigma * (far - near));
            for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(output[i + c]! / Math.fround(kBackground[c]!) - expected));
        }
    }
    log(
        `PlaceableVolume constant box: ${inside} px inside, max |T - exp(-sigma L)| ${worst.toExponential(2)}, ${outsideChanged} px outside changed`,
    );
    expectEq(inside > 200, true, "the box covers the frame centre");
    expectEq(worst < kTransmittanceTolerance, true, "transmittance is exp(-sigma * chord)");
    expectEq(outsideChanged, 0, "rays that miss the box keep the colour");
    fixture.dispose();
});

/**
 * Emission along the view axis: temperature varies linearly with depth through the box (a 1 x 1 x 16 field; field +z
 * is world +z, so the face nearest the camera is hottest), density 0, so each pixel receives the line integral of the
 * fire ramp.
 */
gpuTest("PlaceableVolume.fireEmissionIntegral", async ({ device }) => {
    const scene = cameraScene(device);
    const depth = 16;
    const temperature = Float32Array.from({ length: depth }, (_v, z) => (z + 0.5) / depth);
    const field: VolumeField = { width: 1, height: 1, depth, density: new Float32Array(depth), temperature };
    const strength = 2;
    const steps = 256;
    const fixture = new VolumeFixture(device, scene, { ...kAbsorbingBox, medium: "Fire", emissionStrength: strength, steps }, field);
    const output = await fixture.render(makeFrame(scene, [0, 0, 0]));
    // The documented model: temperature interpolated linearly between voxel centres along w, clamped in the first and
    // last half voxel, then the ramp; integrated with a fine midpoint rule.
    const temperatureAt = (w: number): number => {
        const position = Math.min(Math.max(w * depth - 0.5, 0), depth - 1);
        const lower = Math.floor(position);
        const upper = Math.min(lower + 1, depth - 1);
        return temperature[lower]! + (temperature[upper]! - temperature[lower]!) * (position - lower);
    };
    const toField = boxWorldToField({ center: kBoxCenter, size: kBoxSize, rotation: [0, 0, 0] });
    const kReferenceSteps = 20000;
    let checked = 0;
    let worst = 0;
    for (let y = 4; y < kHeight; y += 4) {
        for (let x = 4; x < kWidth; x += 4) {
            const direction = pixelRay(scene, x, y);
            const [near, far] = boxSpan(direction);
            if (far === 0 || !awayFromSilhouette(scene, x, y)) continue;
            const dt = (far - near) / kReferenceSteps;
            const expected = new Float64Array(3);
            for (let step = 0; step < kReferenceSteps; step++) {
                const t = near + (step + 0.5) * dt;
                const w =
                    toField.get(2, 2) * direction[2] * t +
                    toField.get(2, 0) * direction[0] * t +
                    toField.get(2, 1) * direction[1] * t +
                    toField.get(2, 3);
                const emitted = fireEmission(temperatureAt(w));
                for (let c = 0; c < 3; c++) expected[c] = expected[c]! + emitted[c]! * strength * dt;
            }
            const i = (y * kWidth + x) * 4;
            for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(output[i + c]! - expected[c]!) / Math.max(expected[c]!, 1e-3));
            checked++;
        }
    }
    log(`PlaceableVolume fire emission: ${checked} px, max relative error ${worst.toExponential(2)}`);
    expectEq(checked > 10, true, "pixels through the box were checked");
    // A 256-step midpoint rule against a fine one over a piecewise-linear integrand with kinks.
    expectEq(worst < 2e-3, true, "emission equals the CPU line integral of the ramp");
    fixture.dispose();
});

gpuTest("PlaceableVolume.depthOcclusion", async ({ device }) => {
    const scene = cameraScene(device);
    const sigma = 1.5;
    const fixture = new VolumeFixture(device, scene, { ...kAbsorbingBox, densityScale: sigma }, constantField(1));
    // Left half: an opaque plane 2 m in front of the box; right half: a plane through the box's middle (z = -4).
    const leftHalf = (x: number): boolean => x < kWidth / 2;
    const front = makeFrame(scene, kBackground, -2, leftHalf);
    const cut = makeFrame(scene, kBackground, -4, (x) => !leftHalf(x));
    const position = front.position.map((value, i) => (leftHalf((i >> 2) % kWidth) ? value : cut.position[i]!));
    const output = await fixture.render({ color: front.color, position });
    let hiddenChanged = 0;
    let cutChecked = 0;
    let worst = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const i = (y * kWidth + x) * 4;
            if (leftHalf(x)) {
                if (!bitwiseEqual(output.subarray(i, i + 4), front.color.subarray(i, i + 4))) hiddenChanged++;
                continue;
            }
            const direction = pixelRay(scene, x, y);
            const [near, far] = boxSpan(direction);
            if (far === 0 || !awayFromSilhouette(scene, x, y)) continue;
            // The plane at z = -4 ends the ray halfway through the box.
            const surface = -4 / direction[2];
            const expected = Math.exp(-sigma * Math.max(Math.min(far, surface) - near, 0));
            worst = Math.max(worst, Math.abs(output[i]! / Math.fround(kBackground[0]) - expected));
            cutChecked++;
        }
    }
    log(
        `PlaceableVolume depth: ${hiddenChanged} px changed behind the near plane; cut plane ${cutChecked} px, max error ${worst.toExponential(2)}`,
    );
    expectEq(hiddenChanged, 0, "a volume behind an opaque surface is invisible (bitwise)");
    expectEq(cutChecked > 100 && worst < kTransmittanceTolerance, true, "a surface inside the volume ends the march");
    fixture.dispose();
});

/** Lit G-buffer graph of the stylize scene: the diffuse albedo stands in for the lit colour. */
function sceneGraph(device: Device, scene: Scene, properties: Record<string, unknown>): RenderGraph {
    return buildGraph(
        device,
        scene,
        [["PlaceableVolume", "V", properties]],
        [
            ["G.diffuseOpacity", "V.color"],
            ["G.posW", "V.posW"],
        ],
        ["V.dst", "G.diffuseOpacity"],
        kSize,
        kSize,
    );
}

/** A fire standing on the floor between the two boxes of the stylize scene, seeded and at an explicit time. */
const kSceneFire = {
    medium: "Fire",
    center: [-0.1, 0.6, -0.2],
    size: [0.8, 1.2, 0.8],
    resolution: 32,
    seed: 5,
    time: 1.3,
    densityScale: 6,
};

async function renderOnce(device: Device, scene: Scene, properties: Record<string, unknown>): Promise<Float32Array> {
    const graph = sceneGraph(device, scene, properties);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("V.dst")!);
}

gpuTest("PlaceableVolume.zeroDensityIdentity", async ({ device }) => {
    const scene = makeScene(device);
    const results: string[] = [];
    let ok = true;
    for (const [label, properties] of [
        ["smoke", { densityScale: 0 }],
        ["fire without emission", { ...kSceneFire, densityScale: 0, emissionStrength: 0 }],
    ] as const) {
        const graph = sceneGraph(device, scene, properties);
        graph.execute(device.renderContext);
        const same = bitwiseEqual(await read(device, graph.getOutput("V.dst")!), await read(device, graph.getOutput("G.diffuseOpacity")!));
        results.push(`${label} ${same}`);
        ok &&= same;
    }
    log(`PlaceableVolume identity (dst = color bitwise): ${results.join(", ")}`);
    expectEq(ok, true, "density 0 without emission leaves the colour untouched");
});

gpuTest("PlaceableVolume.freshGraphRepeat", async ({ device }) => {
    const scene = makeScene(device);
    const first = await renderOnce(device, scene, kSceneFire);
    const second = await renderOnce(device, scene, kSceneFire);
    const colorGraph = sceneGraph(device, scene, { densityScale: 0 });
    colorGraph.execute(device.renderContext);
    const color = await read(device, colorGraph.getOutput("G.diffuseOpacity")!);
    const otherSeed = await renderOnce(device, scene, { ...kSceneFire, seed: 6 });
    const later = await renderOnce(device, scene, { ...kSceneFire, time: 1.4 });
    const smoke = await renderOnce(device, scene, { ...kSceneFire, medium: "Smoke" });
    const changed = (image: Float32Array): number => {
        let count = 0;
        for (let i = 0; i < image.length; i += 4) if (image[i] !== first[i] || image[i + 1] !== first[i + 1]) count++;
        return count;
    };
    log(
        `PlaceableVolume repeat: fresh graphs equal ${bitwiseEqual(first, second)}; px differing from seed 5 / t 1.3: seed 6 ${changed(otherSeed)}, t 1.4 ${changed(later)}, smoke ${changed(smoke)}; fire vs colour ${changed(color)}`,
    );
    expectEq(bitwiseEqual(first, second), true, "two fresh graphs render the same frame bit for bit");
    expectEq(changed(color) > 100, true, "the fire shows");
    expectEq(changed(otherSeed) > 50 && changed(later) > 50, true, "the seed and the explicit time change the flame");
    expectEq(changed(smoke) > 50, true, "smoke differs from fire");
});

gpuTest("PlaceableVolume.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const outputs = ["V.dst"];
    const results = await coldVsConsecutive(device, scene, () => sceneGraph(device, scene, kSceneFire), outputs, [
        "camera-reset",
        "prime",
        "explicit",
        "none",
    ]);
    for (const result of results)
        log(`PlaceableVolume cold vs consecutive [${result.method}]: X frames bitwise equal ${result.equalFrames}/${result.frames}`);
    // The pass keeps no state, so even without a cut the consecutive frames equal the cold ones.
    for (const result of results) expectEq(result.equalFrames, result.frames, `cold = consecutive (${result.method})`);
});

gpuTest("PlaceableVolume.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = makeScene(device);
    const graph = sceneGraph(device, scene, kSceneFire);
    graph.execute(device.renderContext);
    const before = await read(device, graph.getOutput("V.dst")!);
    const pass = graph.getPass("V") as PlaceableVolume;
    const rejected: string[] = [];
    for (const update of [
        { seed: 9, time: -1 },
        { seed: 9, medium: "Plasma" },
        { seed: 9, size: [1, 0, 1] },
        { seed: 9, lightDirection: [0, 0, 0] },
        { seed: 9, unknownProperty: 1 },
    ]) {
        try {
            pass.setProperties(new Properties(update as never));
        } catch (error) {
            rejected.push(String(error).slice(0, 60));
        }
    }
    graph.execute(device.renderContext);
    const after = await read(device, graph.getOutput("V.dst")!);
    log(`PlaceableVolume rejected ${rejected.length}/5: ${rejected.join(" | ")}`);
    expectEq(rejected.length, 5, "every invalid update throws");
    expectEq(bitwiseEqual(before, after), true, "the seed of a rejected update was not applied");
});

/** A GridVolume box on a node (SceneBuilder.addGridVolume with nodeID), seen by the pass at the node. */
gpuTest("PlaceableVolume.gridVolumeAtNode", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const node: Vec3 = [1.5, 0.5, -3];
    const scene = await runSceneScript(
        device,
        `
v = GridVolume('box')
v.densityGrid = Grid.createBox(0.6, 0.6, 0.6, 0.05)
v.densityScale = 2.0
t = Transform()
t.translation = float3(${node.join(", ")})
node = sceneBuilder.addNode('volumeNode', t)
sceneBuilder.addGridVolume(v, node)
`,
        "",
    );
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(kWidth / kHeight);
    const fixture = new VolumeFixture(device, scene, {
        source: "GridVolume",
        albedo: [0, 0, 0],
        ambient: [0, 0, 0],
        shadowSteps: 0,
        densityScale: 1,
    });
    const output = await fixture.render(makeFrame(scene, kBackground));
    // Projected rectangle of the box at the node (grid bounds shifted by the node translation), 1 px margin.
    const local = scene.gridVolumes[0]!.densityGrid!.worldBounds;
    const viewProj = scene.camera.getViewProjMatrix();
    const project = (p: number[]): [number, number] => {
        const clip = [0, 1, 3].map((row) => [0, 1, 2].reduce((sum, k) => sum + viewProj.get(row, k) * p[k]!, viewProj.get(row, 3)));
        return [((clip[0]! / clip[2]! + 1) / 2) * kWidth, ((1 - clip[1]! / clip[2]!) / 2) * kHeight];
    };
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) =>
        project([0, 1, 2].map((k) => (c & (1 << k) ? local.max[k]! : local.min[k]!) + node[k]!)),
    );
    const [x0, x1] = [Math.min(...corners.map((p) => p[0])) - 1, Math.max(...corners.map((p) => p[0])) + 1];
    const [y0, y1] = [Math.min(...corners.map((p) => p[1])) - 1, Math.max(...corners.map((p) => p[1])) + 1];
    let changed = 0;
    let outside = 0;
    for (let y = 0; y < kHeight; y++) {
        for (let x = 0; x < kWidth; x++) {
            const i = (y * kWidth + x) * 4;
            if (output[i] === Math.fround(kBackground[0])) continue;
            changed++;
            if (x + 0.5 < x0 || x + 0.5 > x1 || y + 0.5 < y0 || y + 0.5 > y1) outside++;
        }
    }
    const [cx, cy] = project([...node]).map(Math.floor);
    const centre = output[(cy! * kWidth + cx!) * 4]! / Math.fround(kBackground[0]);
    log(`PlaceableVolume GridVolume: ${changed} px changed, ${outside} outside the box at the node; centre T ${centre.toFixed(4)}`);
    expectEq(changed > 30, true, "the grid volume shows");
    expectEq(outside, 0, "it shows only where the node put it");
    // About 0.6 m of density up to 1 (thinner in the 0.15 m fog band) at densityScale 2: T between exp(-1.2) and 1.
    expectEq(centre > Math.exp(-1.2) - 1e-3 && centre < 0.9, true, "the centre is attenuated by the grid's density");
    fixture.dispose();
    scene.destroy();
});

gpuTest("PlaceableVolume.jitterSceneShadowsMultiScatterAndFieldEdge", async ({ device }) => {
    const scene = makeScene(device);

    // 1. Multi-scattering octaves (1 -> 2 -> 4) on a dense self-shadowed backlit smoke box:
    //    strictly increasing radiance with geometric convergence.
    const camScene = cameraScene(device);
    const octaveMeans: number[] = [];
    for (const oct of [1, 2, 4]) {
        const fixture = new VolumeFixture(
            device,
            camScene,
            {
                source: "Field",
                medium: "Smoke",
                center: kBoxCenter,
                size: kBoxSize,
                densityScale: 4,
                albedo: [0.9, 0.9, 0.9],
                anisotropy: 0.6,
                ambient: [0, 0, 0],
                lightType: "Directional",
                lightDirection: [0.2, -0.3, 1.0], // backlit: light travels +z toward camera
                lightIntensity: [4, 4, 4],
                steps: 32,
                shadowSteps: 16,
                multiScatterOctaves: oct,
            },
            constantField(1),
        );
        const out = await fixture.render(makeFrame(camScene, [0, 0, 0]));
        let sum = 0;
        for (let i = 0; i < out.length; i += 4) sum += out[i]!;
        octaveMeans.push(sum / (kWidth * kHeight));
        fixture.dispose();
    }
    log(`PlaceableVolume multiScatterOctaves 1/2/4 mean R: ${octaveMeans.map((x) => x.toFixed(5)).join(" / ")}`);
    expectEq(octaveMeans[1]! > octaveMeans[0]! * 1.1 && octaveMeans[2]! > octaveMeans[1]!, true, "multi-scatter octaves 1 < 2 < 4");
    expectEq(octaveMeans[2]! - octaveMeans[1]! < octaveMeans[1]! - octaveMeans[0]!, true, "multi-scatter octaves converge geometrically");

    // 2. Ray-march jitter: deterministic across fresh graphs and distinct from fixed midpoint on coarse steps.
    const jitProps = { ...kSceneFire, steps: 8, jitter: true };
    const j1 = await renderOnce(device, scene, jitProps);
    const j2 = await renderOnce(device, scene, jitProps);
    const noJit = await renderOnce(device, scene, { ...kSceneFire, steps: 8, jitter: false });
    let jitDiff = 0;
    for (let i = 0; i < j1.length; i += 4) if (j1[i] !== noJit[i]) jitDiff++;
    log(`PlaceableVolume jitter: fresh repeat bitwise=${bitwiseEqual(j1, j2)}, differs from unjittered=${jitDiff} px`);
    expectEq(bitwiseEqual(j1, j2), true, "jittered march is deterministic across fresh graphs");
    expectEq(jitDiff > 50, true, "jitter changes coarse-step samples to break banding");

    // 3. Scene shadows (visMode: "RayTraced" vs "None"): smoke box placed behind kBoxA in the stylize scene
    //    is darkened by kBoxA's shadow when visMode="RayTraced".
    const shadowProps = {
        source: "Procedural",
        medium: "Smoke",
        center: [-0.6, 0.5, -0.4],
        size: [2.2, 1.2, 2.2],
        resolution: 24,
        densityScale: 3,
        albedo: [0.9, 0.9, 0.9],
        ambient: [0, 0, 0],
        lightType: "Directional",
        lightDirection: [-0.5, -0.7, -0.5],
        lightIntensity: [4, 4, 4],
        steps: 32,
        shadowSteps: 8,
    };
    const unshadowed = await renderOnce(device, scene, { ...shadowProps, visMode: "None" });
    const shadowed = await renderOnce(device, scene, { ...shadowProps, visMode: "RayTraced" });
    let sumNone = 0, sumRT = 0, darkerPx = 0;
    for (let i = 0; i < unshadowed.length; i += 4) {
        sumNone += unshadowed[i]!;
        sumRT += shadowed[i]!;
        if (shadowed[i]! < unshadowed[i]! - 1e-3) darkerPx++;
    }
    log(`PlaceableVolume scene shadows: mean None=${(sumNone / (kSize * kSize)).toFixed(4)} vs RayTraced=${(sumRT / (kSize * kSize)).toFixed(4)}, darkerPx=${darkerPx}`);
    expectEq(sumRT < sumNone && darkerPx > 50, true, "scene geometry casts shadows into PlaceableVolume under visMode=RayTraced");

    // 4. Explicit `field` Texture3D graph edge matches imperative setField() bit-for-bit, and rejects malformed inputs.
    const vf = constantField(1);
    const tex3d = device.createTexture3D(vf.width, vf.height, vf.depth, ResourceFormat.RGBA32Float, 1, ResourceBindFlags.ShaderResource);
    tex3d.setSubresourceBlob(0, 0, packVolumeField(vf));
    const edgeProps = { source: "Field", medium: "Smoke", center: kBoxCenter, size: kBoxSize, densityScale: 2, albedo: [0.8, 0.8, 0.8], steps: 32, shadowSteps: 8 };
    const fixImp = new VolumeFixture(device, camScene, edgeProps, vf);
    const outImp = await fixImp.render(makeFrame(camScene, kBackground));
    const fixEdge = new VolumeFixture(device, camScene, edgeProps);
    fixEdge.graph.setInput("V.field", tex3d);
    const outEdge = await fixEdge.render(makeFrame(camScene, kBackground));
    expectEq(bitwiseEqual(outImp, outEdge), true, "explicit field Texture3D edge matches setField() bit-for-bit");
    fixImp.dispose();
    fixEdge.dispose();
    tex3d.destroy();

    // 5. ShadowMap fail-closed & map-owner matching (map owner + second light + partially wired + live switch):
    const csmDir = scene.activeLights[0]!.dirW!;
    const ownerProps = {
        ...shadowProps,
        lightDirection: [csmDir.x, csmDir.y, csmDir.z] as [number, number, number],
    };
    const ownerNone = await renderOnce(device, scene, { ...ownerProps, visMode: "None" });
    const gCSM = buildGraph(
        device,
        scene,
        [
            ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 1024 }],
            ["PlaceableVolume", "V", { ...ownerProps, visMode: "ShadowMap" }],
        ],
        [
            ["G.diffuseOpacity", "V.color"],
            ["G.posW", "V.posW"],
            ["CSM.shadowMap", "V.shadowMap"],
            ["CSM.cascadeData", "V.cascadeData"],
        ],
        ["V.dst"],
        kSize,
        kSize,
    );
    gCSM.execute(device.renderContext);
    const ownerSM = await read(device, gCSM.getOutput("V.dst")!);
    let smDarker = 0, sumOwnerNone = 0, sumOwnerSM = 0;
    for (let i = 0; i < ownerNone.length; i += 4) {
        sumOwnerNone += ownerNone[i]!;
        sumOwnerSM += ownerSM[i]!;
        if (ownerSM[i]! < ownerNone[i]! - 1e-3) smDarker++;
    }
    log(`PlaceableVolume ShadowMap owner: mean None=${(sumOwnerNone / (kSize * kSize)).toFixed(4)} vs ShadowMap=${(sumOwnerSM / (kSize * kSize)).toFixed(4)}, darkerPx=${smDarker}`);
    expectEq(sumOwnerSM < sumOwnerNone && smDarker > 20, true, "ShadowMap shadows volume for CSM owner light");

    // Second light (different direction from CSM owner) must be rejected rather than mis-projecting Light 0's CSM.
    let threwSecondLight = false;
    try {
        const gSecond = buildGraph(
            device,
            scene,
            [
                ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 1024 }],
                ["PlaceableVolume", "V", { ...ownerProps, lightDirection: [-csmDir.x, csmDir.y, -csmDir.z], visMode: "ShadowMap" }],
            ],
            [
                ["G.diffuseOpacity", "V.color"],
                ["G.posW", "V.posW"],
                ["CSM.shadowMap", "V.shadowMap"],
                ["CSM.cascadeData", "V.cascadeData"],
            ],
            ["V.dst"],
            kSize,
            kSize,
        );
        gSecond.execute(device.renderContext);
    } catch { threwSecondLight = true; }
    expectEq(threwSecondLight, true, "visMode=ShadowMap rejects a second light direction that does not match CSM owner");

    // Partially wired graph (shadowMap connected WITHOUT cascadeData) must fail closed.
    let threwPartialCSM = false;
    try {
        const gPartial = buildGraph(
            device,
            scene,
            [
                ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 1024 }],
                ["PlaceableVolume", "V", { ...ownerProps, visMode: "ShadowMap" }],
            ],
            [
                ["G.diffuseOpacity", "V.color"],
                ["G.posW", "V.posW"],
                ["CSM.shadowMap", "V.shadowMap"],
            ],
            ["V.dst"],
            kSize,
            kSize,
        );
        gPartial.execute(device.renderContext);
    } catch { threwPartialCSM = true; }
    expectEq(threwPartialCSM, true, "visMode=ShadowMap without cascadeData fails closed");

    // Live mode switch to ShadowMap on an unwired graph must fail closed on execute.
    let threwLiveSwitch = false;
    try {
        const gLive = sceneGraph(device, scene, { ...ownerProps, visMode: "None" });
        gLive.execute(device.renderContext);
        (gLive.getPass("V") as PlaceableVolume).setProperties(new Properties({ visMode: "ShadowMap" }));
        gLive.execute(device.renderContext);
    } catch { threwLiveSwitch = true; }
    expectEq(threwLiveSwitch, true, "live switch to visMode=ShadowMap without CSM edges fails closed");

    // 6. Two directional lights where CSM is explicitly owned by lightIndex=1 (the second directional light):
    //    must accept Light 1, shadow the volume with Light 1's CSM, reject Light 0, and fail closed when CSM is inactive.
    {
        const makeTwoLightScene = (cast0: boolean, cast1: boolean) => {
            // Simple floor + tall blocker box in front of the volume along Light 1's direction.
            const quad = (x0: number, x1: number, y: number, z0: number, z1: number) => ({
                materialID: 0,
                vertices: [
                    new float3(x0, y, z0), new float3(x0, y, z1), new float3(x1, y, z1), new float3(x1, y, z0),
                ].map((position) => ({ position, normal: new float3(0, 1, 0), tangent: new float4(1, 0, 0, 1), texCrd: new float2(0, 0) })),
                indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
            });
            // Roof slab at y = 2 above the volume (center y = 0.5) casts shadow straight down from Light 1 (0, -1, 0).
            const twoLightScene = new Scene(
                device,
                [quad(-6, 6, 0, -6, 6), quad(-1.5, 1.5, 2.0, -1.5, 1.5)],
                [{ basic: { baseColor: new float4(0.6, 0.6, 0.6, 1) } }],
                [
                    { type: LightType.Directional, dirW: new float3(0.8, -0.6, 0), intensity: new float3(2, 2, 2), castShadow: cast0 },
                    { type: LightType.Directional, dirW: new float3(0, -1, 0), intensity: new float3(4, 4, 4), castShadow: cast1 },
                ],
            );
            twoLightScene.camera.setPosition(new float3(0, 0.8, 3.5));
            twoLightScene.camera.setTarget(new float3(0, 0.5, 0));
            twoLightScene.camera.setUpVector(new float3(0, 1, 0));
            twoLightScene.camera.setAspectRatio(1);
            return twoLightScene;
        };

        const sTwo = makeTwoLightScene(true, true);
        const volProps2 = {
            source: "Procedural", medium: "Smoke", center: [0, 0.5, 0], size: [2, 1, 2], resolution: 24,
            densityScale: 4, albedo: [0.9, 0.9, 0.9], ambient: [0, 0, 0], lightType: "Directional",
            lightDirection: [0, -1, 0], lightIntensity: [4, 4, 4], steps: 32, shadowSteps: 8,
        };
        const twoNone = await renderOnce(device, sTwo, { ...volProps2, visMode: "None" });
        const gOwner1 = buildGraph(
            device,
            sTwo,
            [
                ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 512, lightIndex: 1 }],
                ["PlaceableVolume", "V", { ...volProps2, visMode: "ShadowMap" }],
            ],
            [
                ["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"],
                ["CSM.shadowMap", "V.shadowMap"], ["CSM.cascadeData", "V.cascadeData"],
            ],
            ["V.dst"],
            kSize,
            kSize,
        );
        gOwner1.execute(device.renderContext);
        const twoSM = await read(device, gOwner1.getOutput("V.dst")!);
        let twoDarker = 0;
        for (let i = 0; i < twoNone.length; i += 4) if (twoSM[i]! < twoNone[i]! - 1e-3) twoDarker++;
        log(`PlaceableVolume ShadowMap explicit lightIndex=1 owner: darkerPx=${twoDarker}`);
        expectEq(twoDarker > 100, true, "CSM explicitly owned by second directional light (lightIndex=1) shadows the volume");

        // Light 0 direction must be rejected when CSM is owned by lightIndex=1.
        let threwLight0 = false;
        try {
            const gWrongOwner = buildGraph(
                device,
                sTwo,
                [
                    ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 512, lightIndex: 1 }],
                    ["PlaceableVolume", "V", { ...volProps2, lightDirection: [0.8, -0.6, 0], visMode: "ShadowMap" }],
                ],
                [
                    ["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"],
                    ["CSM.shadowMap", "V.shadowMap"], ["CSM.cascadeData", "V.cascadeData"],
                ],
                ["V.dst"],
                kSize,
                kSize,
            );
            gWrongOwner.execute(device.renderContext);
        } catch { threwLight0 = true; }
        expectEq(threwLight0, true, "Light 0 rejected when CSM is owned by lightIndex=1");

        // 7. Two CSM producers in the same graph (CSM0 for lightIndex=0, CSM1 for lightIndex=1 both executing):
        //    binding CSM1.{shadowMap,cascadeData} must remain isolated from CSM0 overwriting the legacy dictionary,
        //    and binding a mismatched pair (CSM0.shadowMap + CSM1.cascadeData) must fail closed.
        const gTwoCSM = buildGraph(
            device,
            sTwo,
            [
                ["CascadedShadowMap", "CSM1", { cascadeCount: 2, mapSize: 512, lightIndex: 1 }],
                ["CascadedShadowMap", "CSM0", { cascadeCount: 2, mapSize: 512, lightIndex: 0 }],
                ["PlaceableVolume", "V", { ...volProps2, visMode: "ShadowMap" }],
            ],
            [
                ["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"],
                ["CSM1.shadowMap", "V.shadowMap"], ["CSM1.cascadeData", "V.cascadeData"],
            ],
            ["V.dst", "CSM0.shadowMap"],
            kSize,
            kSize,
        );
        gTwoCSM.execute(device.renderContext);
        const twoCsmDst = await read(device, gTwoCSM.getOutput("V.dst")!);
        expectEq(bitwiseEqual(twoCsmDst, twoSM), true, "two-CSM graph isolates bound CSM1 pair from CSM0");

        let threwMismatchPair = false;
        try {
            const gMismatch = buildGraph(
                device,
                sTwo,
                [
                    ["CascadedShadowMap", "CSM1", { cascadeCount: 2, mapSize: 512, lightIndex: 1 }],
                    ["CascadedShadowMap", "CSM0", { cascadeCount: 2, mapSize: 512, lightIndex: 0 }],
                    ["PlaceableVolume", "V", { ...volProps2, visMode: "ShadowMap" }],
                ],
                [
                    ["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"],
                    ["CSM0.shadowMap", "V.shadowMap"], ["CSM1.cascadeData", "V.cascadeData"],
                ],
                ["V.dst"],
                kSize,
                kSize,
            );
            gMismatch.execute(device.renderContext);
        } catch { threwMismatchPair = true; }
        expectEq(threwMismatchPair, true, "mismatched CSM0.shadowMap + CSM1.cascadeData pair fails closed");

        sTwo.destroy();

        // Inactive CSM sentinel (no shadow-casting directional light): must fail closed.
        const sNoShadow = makeTwoLightScene(false, false);
        let threwInactive = false;
        try {
            const gInactive = buildGraph(
                device,
                sNoShadow,
                [
                    ["CascadedShadowMap", "CSM", { cascadeCount: 2, mapSize: 512 }],
                    ["PlaceableVolume", "V", { ...volProps2, visMode: "ShadowMap" }],
                ],
                [
                    ["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"],
                    ["CSM.shadowMap", "V.shadowMap"], ["CSM.cascadeData", "V.cascadeData"],
                ],
                ["V.dst"],
                kSize,
                kSize,
            );
            gInactive.execute(device.renderContext);
        } catch { threwInactive = true; }
        expectEq(threwInactive, true, "inactive CSM sentinel fails closed");
        sNoShadow.destroy();
    }

    let threwField2D = false;
    try {
        const gBadField = buildGraph(
            device,
            scene,
            [["PlaceableVolume", "V", { source: "Field" }]],
            [["G.diffuseOpacity", "V.color"], ["G.posW", "V.posW"], ["G.posW", "V.field"]],
            ["V.dst"],
            kSize,
            kSize,
        );
        gBadField.execute(device.renderContext);
    } catch { threwField2D = true; }
    expectEq(threwField2D, true, "non-Texture3D on field edge throws at compile()");

    camScene.destroy();
    scene.destroy();
});
