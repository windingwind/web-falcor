/**
 * DepthSensorMap against analytically ray-cast synthetic geometry: GBufferRaster -> DepthWrite (VBuffer) ->
 * DepthSensorMap. Fronto-parallel walls at known distances and the stylize test scene (floor and two boxes) are
 * intersected on the CPU along each pixel-centre ray (camera position, basis and field of view, float64), and both
 * modes must match the analytic view depth and ray distance. ViewDepth is DepthWrite's depthLinear bit for bit,
 * background and maxRange give +inf exactly, the visualisation follows its mapping without touching the data, fresh
 * graphs repeat bit for bit, cold and consecutive renders agree, and invalid properties are rejected atomically.
 */
import { LightType, Properties, RenderGraph, Scene, createPass, float2, float3, float4, type Device } from "@web-falcor/falcor";
import { DepthSensorMode, DepthSensorVisualization, kBackgroundSensorDepth, visualizationLevel } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, camInfo, kBoxA, kBoxB, kSize, log, makeScene, read, type V3 } from "./stylize-helpers.js";
import { buildGraph, coldVsConsecutive } from "./fx-helpers.js";

// Rebuilt V-buffer depth against the float64 ray cast, relative: the rasteriser's barycentrics at the pixel centre
// and the float32 rebuild of the hit point lose a few float32 steps of the triangle's extent (DepthWrite measured
// 2.7e-7 for its view depth; the ray factor adds a few ULP).
const kAnalyticTolerance = 2e-5;
// The rasteriser snaps vertex positions to a sub-pixel grid (8 bits in D3D / Vulkan, 1/256 px), which moves a tilted
// surface's depth at a pixel centre by a fraction of its per-pixel depth change (4.9e-5 relative on the grazing floor of
// the stylize scene, where the 2e-5 term alone fails). 1/32 of the per-pixel change is 8 snapping steps of headroom and
// still far below the step itself, so an off-by-one pixel or a wrong ray factor fails.
const kSubpixelSnapShare = 1 / 32;
// The visualisation is 8-bit: rounding gives half a step, the GPU's float32 log / division a little more.
const kVisualizationStepTolerance = 1;
// Walls of the known-distance scene (view depths along -z from a camera at the origin).
const kNearWallDistance = 2;
const kFarWallDistance = 6;
// Half-extent of the walls: far beyond the frustum edge at these distances.
const kWallHalfSize = 50;
// The camera of the background test looks at the horizon, so the upper part of the frame is sky.
const kHorizonCamera: { pos: V3; target: V3 } = { pos: [0, 0.8, 4.5], target: [0, 0.9, 0] };
// Half-size of the stylize scene's floor quad (stylize-helpers makeScene).
const kFloorHalfSize = 6;
const kModes: readonly DepthSensorMode[] = [DepthSensorMode.ViewDepth, DepthSensorMode.RayDistance];

/** The analytic hit of a pixel-centre ray: view depth, ray distance and the surface it hits (-1 for none). */
interface AnalyticHit {
    readonly viewDepth: number;
    readonly rayDistance: number;
    readonly surface: number;
}

const kMiss: AnalyticHit = { viewDepth: kBackgroundSensorDepth, rayDistance: kBackgroundSensorDepth, surface: -1 };

/** An axis-aligned surface: a box (5 faces, open at the bottom like the stylize boxes) or a rectangle. */
type Slab = [min: V3, max: V3];

/** World-space ray of a pixel centre: origin, direction with unit forward component, from position, basis and fovY. */
function pixelRay(scene: Scene, x: number, y: number): { origin: V3; direction: V3 } {
    const camera = camInfo(scene);
    const tanHalfFovY = Math.tan(camera.fovY / 2);
    const aspect = scene.camera.getAspectRatio();
    const ndcX = (2 * (x + 0.5)) / kSize - 1;
    const ndcY = 1 - (2 * (y + 0.5)) / kSize;
    const right = camera.viewRows[0]!;
    const up = camera.viewRows[1]!;
    const direction = [0, 1, 2].map(
        (axis) => right[axis]! * ndcX * tanHalfFovY * aspect + up[axis]! * ndcY * tanHalfFovY + camera.fwd[axis]!,
    ) as V3;
    return { origin: camera.pos, direction };
}

/** Entry distance of a ray into an axis-aligned slab (box or flat rectangle), or +inf. */
function slabEntry(origin: V3, direction: V3, [min, max]: Slab): number {
    let entry = 0;
    let exit = Number.POSITIVE_INFINITY;
    for (let axis = 0; axis < 3; axis++) {
        const lower = min[axis]!;
        const upper = max[axis]!;
        const start = origin[axis]!;
        const step = direction[axis]!;
        if (step === 0) {
            if (start < lower || start > upper) return Number.POSITIVE_INFINITY;
            continue;
        }
        const t0 = (lower - start) / step;
        const t1 = (upper - start) / step;
        entry = Math.max(entry, Math.min(t0, t1));
        exit = Math.min(exit, Math.max(t0, t1));
    }
    return entry <= exit ? entry : Number.POSITIVE_INFINITY;
}

/** Nearest analytic hit of every pixel-centre ray against `surfaces`; the ray's forward component is 1, so t = view depth. */
function castRays(scene: Scene, surfaces: readonly Slab[]): AnalyticHit[] {
    const hits: AnalyticHit[] = [];
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            const { origin, direction } = pixelRay(scene, x, y);
            let nearest = kMiss;
            surfaces.forEach((slab, surface) => {
                const t = slabEntry(origin, direction, slab);
                if (t < nearest.viewDepth) nearest = { viewDepth: t, rayDistance: t * Math.hypot(...direction), surface };
            });
            hits.push(nearest);
        }
    }
    return hits;
}

/** False for pixels next to a silhouette: the rasterised coverage of the pixel centre may differ there by a hair. */
function isInterior(hits: readonly AnalyticHit[], pixel: number): boolean {
    const x = pixel % kSize;
    const y = Math.floor(pixel / kSize);
    for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            const ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= kSize || ny >= kSize) continue;
            if (hits[ny * kSize + nx]!.surface !== hits[pixel]!.surface) return false;
        }
    }
    return true;
}

function quad(corners: V3[], normal: V3, materialID: number) {
    const uvs = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    const tangent = new float4(1, 0, 0, 1);
    return {
        vertices: corners.map((corner, index) => ({
            position: new float3(...corner),
            normal: new float3(...normal),
            tangent,
            texCrd: uvs[index]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

/** Two walls facing a camera at the origin that looks down -z: a near one on the left half, a far one behind. */
function makeWallScene(device: Device): { scene: Scene; surfaces: Slab[] } {
    const h = kWallHalfSize;
    const nearZ = -kNearWallDistance;
    const farZ = -kFarWallDistance;
    const meshes = [
        quad(
            [
                [-h, -h, nearZ],
                [0, -h, nearZ],
                [0, h, nearZ],
                [-h, h, nearZ],
            ],
            [0, 0, 1],
            0,
        ),
        quad(
            [
                [-h, -h, farZ],
                [h, -h, farZ],
                [h, h, farZ],
                [-h, h, farZ],
            ],
            [0, 0, 1],
            0,
        ),
    ];
    const materials = [{ basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.6, 0, 0) } }];
    const lights = [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) }];
    const scene = new Scene(device, meshes, materials, lights);
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    const surfaces: Slab[] = [
        [
            [-h, -h, nearZ],
            [0, h, nearZ],
        ],
        [
            [-h, -h, farZ],
            [h, h, farZ],
        ],
    ];
    return { scene, surfaces };
}

/** The stylize scene's floor and boxes as analytic slabs. */
function stylizeSurfaces(): Slab[] {
    return [
        [
            [-kFloorHalfSize, 0, -kFloorHalfSize],
            [kFloorHalfSize, 0, kFloorHalfSize],
        ],
        kBoxA,
        kBoxB,
    ];
}

/** GBufferRaster -> DepthWrite (VBuffer) -> DepthSensorMap; marks the sensor outputs, depthLinear and G.depth. */
function buildSensorGraph(device: Device, scene: Scene, properties: Record<string, unknown>, withVisualization = true): RenderGraph {
    const outputs = ["S.depth", "D.depthLinear", "G.depth"];
    if (withVisualization) outputs.push("S.visualization");
    return buildGraph(
        device,
        scene,
        [
            ["DepthWrite", "D", { source: "VBuffer" }],
            ["DepthSensorMap", "S", properties],
        ],
        [
            ["G.vbuffer", "D.vbuffer"],
            ["D.depthLinear", "S.viewDepth"],
        ],
        outputs,
        kSize,
        kSize,
    );
}

/** One executed sensor frame. */
interface SensorFrame {
    readonly depth: Float32Array;
    readonly depthLinear: Float32Array;
    readonly gbufferDepth: Float32Array;
    readonly visualization: Uint8Array | null;
    readonly graph: RenderGraph;
}

async function readSensorFrame(device: Device, graph: RenderGraph, withVisualization: boolean): Promise<SensorFrame> {
    const depth = await read(device, graph.getOutput("S.depth")!);
    const depthLinear = await read(device, graph.getOutput("D.depthLinear")!);
    const gbufferDepth = await read(device, graph.getOutput("G.depth")!);
    let visualization: Uint8Array | null = null;
    if (withVisualization) {
        const raw = await device.renderContext.readTextureSubresource(graph.getOutput("S.visualization")!);
        visualization = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength).slice();
    }
    return { depth, depthLinear, gbufferDepth, visualization, graph };
}

async function renderSensor(
    device: Device,
    scene: Scene,
    properties: Record<string, unknown>,
    withVisualization = true,
): Promise<SensorFrame> {
    const graph = buildSensorGraph(device, scene, properties, withVisualization);
    graph.execute(device.renderContext);
    return readSensorFrame(device, graph, withVisualization);
}

function modeName(mode: DepthSensorMode): string {
    return DepthSensorMode[mode]!;
}

/** The analytic value of `mode` at a hit. */
function analyticValue(hit: AnalyticHit, mode: DepthSensorMode): number {
    return mode === DepthSensorMode.RayDistance ? hit.rayDistance : hit.viewDepth;
}

/** Largest change of the analytic value from a pixel to one of its 4-neighbours on the same surface. */
function analyticStep(hits: readonly AnalyticHit[], pixel: number, mode: DepthSensorMode): number {
    const x = pixel % kSize;
    const y = Math.floor(pixel / kSize);
    const value = analyticValue(hits[pixel]!, mode);
    let step = 0;
    for (const [dx, dy] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
    ] as const) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= kSize || ny >= kSize) continue;
        step = Math.max(step, Math.abs(analyticValue(hits[ny * kSize + nx]!, mode) - value));
    }
    return step;
}

/** Interior pixels against the analytic expectation of `mode`: worst error as a share of its bound, coverage mismatches. */
function compareWithAnalytic(
    frame: SensorFrame,
    hits: readonly AnalyticHit[],
    mode: DepthSensorMode,
): { compared: number; worstRelative: number; worstShareOfBound: number; wrongCoverage: number } {
    let compared = 0;
    let worstRelative = 0;
    let worstShareOfBound = 0;
    let wrongCoverage = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isInterior(hits, pixel)) continue;
        const hit = hits[pixel]!;
        const actual = frame.depth[pixel]!;
        if (hit.surface < 0) {
            if (actual !== kBackgroundSensorDepth) wrongCoverage++;
            continue;
        }
        compared++;
        if (!Number.isFinite(actual)) {
            wrongCoverage++;
            continue;
        }
        const expected = analyticValue(hit, mode);
        const error = Math.abs(actual - expected);
        const bound = kAnalyticTolerance * expected + kSubpixelSnapShare * analyticStep(hits, pixel, mode);
        worstRelative = Math.max(worstRelative, error / expected);
        worstShareOfBound = Math.max(worstShareOfBound, error / bound);
    }
    return { compared, worstRelative, worstShareOfBound, wrongCoverage };
}

/** Compares both modes with the ray cast of `surfaces` and asserts coverage and the per-pixel bound. */
async function expectAnalyticDepth(
    device: Device,
    scene: Scene,
    surfaces: readonly Slab[],
    label: string,
    minCoverage: number,
): Promise<void> {
    const hits = castRays(scene, surfaces);
    for (const mode of kModes) {
        const frame = await renderSensor(device, scene, { mode: modeName(mode) });
        const { compared, worstRelative, worstShareOfBound, wrongCoverage } = compareWithAnalytic(frame, hits, mode);
        log(
            `${label} ${modeName(mode)}: ${compared} px against the ray cast, worst relative error ${worstRelative.toExponential(2)}, ` +
                `worst error ${worstShareOfBound.toFixed(3)} of its bound`,
        );
        expectEq(compared > minCoverage * kSize * kSize, true, `${label} ${modeName(mode)}: geometry covers the frame`);
        expectEq(wrongCoverage, 0, `${label} ${modeName(mode)}: coverage matches the ray cast`);
        expectEq(worstShareOfBound <= 1, true, `${label} ${modeName(mode)}: analytic depth within the per-pixel bound`);
    }
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("DepthSensorMap.wallsAtKnownDistances", async ({ device }) => {
    const { scene, surfaces } = makeWallScene(device);
    await expectAnalyticDepth(device, scene, surfaces, "walls", 0.95);
    // ViewDepth is the wall distance itself; ray distance grows off-axis (corner of the far wall).
    const view = await renderSensor(device, scene, { mode: "ViewDepth" });
    const ray = await renderSensor(device, scene, { mode: "RayDistance" });
    const leftCentre = (kSize / 2) * kSize + kSize / 4;
    const farCorner = kSize - 1;
    log(`walls: left view depth ${view.depth[leftCentre]}, far corner view depth ${view.depth[farCorner]}, ray ${ray.depth[farCorner]}`);
    expectEq(Math.abs(view.depth[leftCentre]! - kNearWallDistance) <= kAnalyticTolerance * kNearWallDistance, true, "near wall at 2 m");
    expectEq(Math.abs(view.depth[farCorner]! - kFarWallDistance) <= kAnalyticTolerance * kFarWallDistance, true, "far wall at 6 m");
    expectEq(ray.depth[farCorner]! > 1.1 * kFarWallDistance, true, "ray distance exceeds view depth in the corner");
});

gpuTest("DepthSensorMap.boxesAndFloorMatchRayCast", async ({ device }) => {
    await expectAnalyticDepth(device, makeScene(device), stylizeSurfaces(), "floor + boxes", 0.5);
});

gpuTest("DepthSensorMap.viewDepthIsDepthWriteBitwise", async ({ device }) => {
    // Identity: ViewDepth without a range limit is DepthWrite's depthLinear, background included.
    for (const camera of [undefined, kHorizonCamera]) {
        const scene = makeScene(device, null, camera);
        const frame = await renderSensor(device, scene, { mode: "ViewDepth" });
        expectEq(bitwiseEqual(frame.depth, frame.depthLinear), true, "depth = DepthWrite depthLinear bit for bit");
    }
});

gpuTest("DepthSensorMap.backgroundAndMaxRange", async ({ device }) => {
    const scene = makeScene(device, null, kHorizonCamera);
    for (const mode of kModes) {
        const unlimited = await renderSensor(device, scene, { mode: modeName(mode) });
        let background = 0;
        let backgroundMismatches = 0;
        const finite: number[] = [];
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            const isBackground = unlimited.gbufferDepth[pixel] === 1;
            if (isBackground) background++;
            const value = unlimited.depth[pixel]!;
            if (isBackground ? value !== kBackgroundSensorDepth : !Number.isFinite(value)) backgroundMismatches++;
            if (!isBackground) finite.push(value);
        }
        expectEq(background > 0.2 * kSize * kSize && background < 0.8 * kSize * kSize, true, "frame has sky and geometry");
        expectEq(backgroundMismatches, 0, `${modeName(mode)}: +inf exactly where G.depth is 1`);

        // A limit at the median return: farther returns become +inf, the others keep their bits.
        finite.sort((a, b) => a - b);
        const maxRange = finite[Math.floor(finite.length / 2)]!;
        const limited = await renderSensor(device, scene, { mode: modeName(mode), maxRange });
        let dropped = 0;
        let wrong = 0;
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            const value = unlimited.depth[pixel]!;
            const expected = value > Math.fround(maxRange) ? kBackgroundSensorDepth : value;
            if (expected === kBackgroundSensorDepth && Number.isFinite(value)) dropped++;
            if (!Object.is(limited.depth[pixel], expected)) wrong++;
        }
        log(`${modeName(mode)}: ${background} background px; maxRange ${maxRange.toFixed(4)} drops ${dropped} returns`);
        expectEq(dropped > 0.3 * finite.length, true, `${modeName(mode)}: maxRange drops the far half`);
        expectEq(wrong, 0, `${modeName(mode)}: beyond maxRange +inf, the rest bit for bit`);
    }

    // Without a scene there is no camera: every pixel is background, the visualisation transparent black.
    const graph = new RenderGraph(device, "DepthSensorMapWithoutScene");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "DepthSensorMap", { mode: "RayDistance" }), "S");
    graph.markOutput("S.depth");
    graph.markOutput("S.visualization");
    graph.execute(device.renderContext);
    const depth = await read(device, graph.getOutput("S.depth")!);
    const visualization = await device.renderContext.readTextureSubresource(graph.getOutput("S.visualization")!);
    expectEq(
        depth.every((value) => value === kBackgroundSensorDepth),
        true,
        "no scene: depth +inf",
    );
    expectEq(
        visualization.every((value) => value === 0),
        true,
        "no scene: visualisation transparent black",
    );
});

gpuTest("DepthSensorMap.visualizationFollowsMapping", async ({ device }) => {
    const scene = makeScene(device, null, kHorizonCamera);
    const withoutVisualization = await renderSensor(device, scene, { mode: "RayDistance" }, false);
    const visNear = 2;
    const visFar = 12;
    const mappings = [DepthSensorVisualization.Linear, DepthSensorVisualization.Log, DepthSensorVisualization.InverseDepth];
    for (const mapping of mappings) {
        const name = DepthSensorVisualization[mapping]!;
        const frame = await renderSensor(device, scene, { mode: "RayDistance", visualization: name, visNear, visFar });
        const visualization = frame.visualization!;
        let worstStep = 0;
        let wrongBackground = 0;
        const greyLevels = new Set<number>();
        for (let pixel = 0; pixel < kSize * kSize; pixel++) {
            const depth = frame.depth[pixel]!;
            const [r, g, b, a] = [0, 1, 2, 3].map((channel) => visualization[pixel * 4 + channel]!);
            if (!Number.isFinite(depth)) {
                if (r !== 0 || g !== 0 || b !== 0 || a !== 0) wrongBackground++;
                continue;
            }
            const expected = visualizationLevel(depth, mapping, visNear, visFar) * 255;
            worstStep = Math.max(worstStep, Math.abs(r! - expected));
            if (g !== r || b !== r || a !== 255) wrongBackground++;
            greyLevels.add(r!);
        }
        log(`${name}: worst ${worstStep.toFixed(3)} steps from the CPU level, ${greyLevels.size} grey levels`);
        expectEq(worstStep <= kVisualizationStepTolerance, true, `${name}: grey level within one 8-bit step`);
        expectEq(wrongBackground, 0, `${name}: opaque grey on returns, transparent black on background`);
        expectEq(greyLevels.size > 32, true, `${name}: the ramp spans the scene`);
        expectEq(
            bitwiseEqual(frame.depth, withoutVisualization.depth),
            true,
            `${name}: the data output does not depend on the visualisation`,
        );
    }
});

gpuTest("DepthSensorMap.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = makeScene(device);
    for (const mode of kModes) {
        const properties = { mode: modeName(mode), maxRange: 6, visualization: "Log" };
        const first = await renderSensor(device, scene, properties);
        const second = await renderSensor(device, scene, properties);
        first.graph.execute(device.renderContext);
        const repeated = await readSensorFrame(device, first.graph, true);
        expectEq(bitwiseEqual(first.depth, second.depth), true, `${modeName(mode)}: depth of two fresh graphs bit for bit`);
        expectEq(bitwiseEqual(first.depth, repeated.depth), true, `${modeName(mode)}: depth of a second execute bit for bit`);
        const sameVisualization =
            first.visualization!.every((value, index) => value === second.visualization![index]) &&
            first.visualization!.every((value, index) => value === repeated.visualization![index]);
        expectEq(sameVisualization, true, `${modeName(mode)}: visualisation repeats bit for bit`);
    }
});

gpuTest("DepthSensorMap.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device);
    const outputs = ["S.depth", "S.visualization"];
    const makeGraph = () => buildSensorGraph(device, scene, { mode: "RayDistance", maxRange: 7, visualization: "InverseDepth" });
    const results = await coldVsConsecutive(device, scene, makeGraph, outputs, ["none", "camera-reset"]);
    for (const result of results) {
        log(
            `cold vs consecutive (${result.method}): ${result.equalFrames}/${result.frames} frames bitwise equal, cold drift ${result.coldDrift}`,
        );
    }
    // The pass keeps no state, so even without a cut the consecutive frames equal the cold ones.
    expectEq(
        results.every((result) => result.equalFrames === result.frames),
        true,
        "cold = consecutive (stateless)",
    );
});

gpuTest("DepthSensorMap.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = makeScene(device);
    const before = await renderSensor(device, scene, { mode: "RayDistance", maxRange: 8 });
    const pass = before.graph.getPass("S")!;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { mode: "ZBuffer" },
        { mode: 0 },
        { maxRange: -0.5 },
        { maxRange: "far" },
        { visualization: "Jet" },
        { visNear: 0 },
        { visNear: 5, visFar: 4 },
        // A valid change in the same update must not be applied either.
        { mode: "ViewDepth", noise: 0.01 },
        { maxRange: 3, visFar: -1 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, `state unchanged after ${JSON.stringify(update)}`);
    }
    before.graph.execute(device.renderContext);
    const after = await readSensorFrame(device, before.graph, true);
    expectEq(bitwiseEqual(after.depth, before.depth), true, "output unchanged");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "properties round-trip");
});
