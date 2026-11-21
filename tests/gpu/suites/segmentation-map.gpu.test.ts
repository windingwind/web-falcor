/**
 * SegmentationMap on a synthetic multi-instance scene: five fronto-parallel cards (five geometry instances, four
 * materials, two cards sharing a material) in front of a camera at the origin, with background around them. The CPU
 * ray-casts every pixel centre against the cards and expects exact IDs (instance + 1, material + 1, class from the
 * table, 0 on background) at every pixel away from a card edge, before and after camera motion. The IDs agree with
 * StyleAovs' raw ids, the palette matches its CPU reference byte for byte, the data outputs do not depend on the
 * visualisation, fresh graphs repeat bit for bit, cold and consecutive renders agree, and invalid properties are
 * rejected atomically.
 */
import { LightType, Properties, RenderGraph, Scene, createPass, float2, float3, float4, type Device } from "@web-falcor/falcor";
import { SegmentationVisualize, classOfMaterial, encodeSceneIndex, kBackgroundId, paletteColour } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { kSize, log, makeScene, read, type V3 } from "./stylize-helpers.js";
import { buildGraph, coldVsConsecutive } from "./fx-helpers.js";

/** A card: an axis-aligned rectangle facing +z at depth `z`, with its material index. */
interface Card {
    readonly min: [number, number];
    readonly max: [number, number];
    readonly z: number;
    readonly material: number;
}

// Mesh order = geometry instance order of a scene built directly from a mesh list (Scene.ts).
const kCards: readonly Card[] = [
    // A back wall smaller than the frustum at its depth, so the frame border is background.
    { min: [-3, -3], max: [3, 3], z: -8, material: 0 },
    { min: [-2, -1], max: [-0.5, 1.5], z: -5, material: 1 },
    { min: [-1, -2], max: [1, -0.5], z: -4, material: 2 },
    // Same material as card 1: a different instance ID, the same material ID.
    { min: [0.5, 0], max: [2.5, 2], z: -6, material: 1 },
    // In front of card 3.
    { min: [0.8, 0.6], max: [1.4, 1.2], z: -3, material: 3 },
];
const kMaterialCount = 4;
// Classes for materials 0 and 1; materials 2 and 3 stay unlabelled.
const kMaterialClasses = [5, 9];
const kOutputs = ["S.instanceId", "S.materialId", "S.classId", "S.visualization"];
// A second camera pose: moved sideways and up, still looking down -z, so every card shifts on screen.
const kMovedPosition: V3 = [0.4, -0.3, 0.5];

/** Expected IDs of one pixel; `surface` is the card index (-1 for background). */
interface ExpectedIds {
    readonly surface: number;
    readonly instanceId: number;
    readonly materialId: number;
    readonly classId: number;
}

const kBackgroundIds: ExpectedIds = { surface: -1, instanceId: kBackgroundId, materialId: kBackgroundId, classId: kBackgroundId };

function quad(card: Card) {
    const [x0, y0] = card.min;
    const [x1, y1] = card.max;
    const corners: V3[] = [
        [x0, y0, card.z],
        [x1, y0, card.z],
        [x1, y1, card.z],
        [x0, y1, card.z],
    ];
    const uvs = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    const tangent = new float4(1, 0, 0, 1);
    return {
        vertices: corners.map((corner, index) => ({
            position: new float3(...corner),
            normal: new float3(0, 0, 1),
            tangent,
            texCrd: uvs[index]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID: card.material,
    };
}

function setCamera(scene: Scene, position: V3): void {
    scene.camera.setPosition(new float3(...position));
    scene.camera.setTarget(new float3(position[0], position[1], position[2] - 1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
}

function makeCardScene(device: Device): Scene {
    const materials = Array.from({ length: kMaterialCount }, (_, index) => ({
        basic: { baseColor: new float4(0.2 + 0.2 * index, 0.5, 0.5, 1), specular: new float4(0, 0.6, 0, 0) },
    }));
    const lights = [{ type: LightType.Directional, dirW: new float3(0, 0, -1), intensity: new float3(1, 1, 1) }];
    const scene = new Scene(device, kCards.map(quad), materials, lights);
    setCamera(scene, [0, 0, 0]);
    return scene;
}

/** CPU ray cast of every pixel centre against the cards (camera looking down -z, no rotation). */
function expectedIds(scene: Scene, materialClasses: readonly number[]): ExpectedIds[] {
    const position = scene.camera.getPosition();
    const tanHalfFovY = Math.tan(scene.camera.getFovY() / 2);
    const aspect = scene.camera.getAspectRatio();
    const pixels: ExpectedIds[] = [];
    for (let y = 0; y < kSize; y++) {
        for (let x = 0; x < kSize; x++) {
            // Direction with a unit -z component: t below is the distance along -z.
            const slopeX = ((2 * (x + 0.5)) / kSize - 1) * tanHalfFovY * aspect;
            const slopeY = (1 - (2 * (y + 0.5)) / kSize) * tanHalfFovY;
            let nearest = kBackgroundIds;
            let nearestDistance = Number.POSITIVE_INFINITY;
            kCards.forEach((card, index) => {
                const distance = position.z - card.z;
                if (!(distance > 0) || distance >= nearestDistance) return;
                const hitX = position.x + slopeX * distance;
                const hitY = position.y + slopeY * distance;
                if (hitX < card.min[0] || hitX > card.max[0] || hitY < card.min[1] || hitY > card.max[1]) return;
                nearestDistance = distance;
                nearest = {
                    surface: index,
                    instanceId: encodeSceneIndex(index),
                    materialId: encodeSceneIndex(card.material),
                    classId: classOfMaterial(card.material, materialClasses),
                };
            });
            pixels.push(nearest);
        }
    }
    return pixels;
}

/** False next to a card edge, where the rasterised coverage of the pixel centre may differ by a hair. */
function isInterior(expected: readonly ExpectedIds[], pixel: number): boolean {
    const x = pixel % kSize;
    const y = Math.floor(pixel / kSize);
    for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            const ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= kSize || ny >= kSize) continue;
            if (expected[ny * kSize + nx]!.surface !== expected[pixel]!.surface) return false;
        }
    }
    return true;
}

/** GBufferRaster -> SegmentationMap "S", with every output marked. */
function buildSegmentationGraph(device: Device, scene: Scene, properties: Record<string, unknown>, outputs = kOutputs): RenderGraph {
    return buildGraph(device, scene, [["SegmentationMap", "S", properties]], [["G.vbuffer", "S.vbuffer"]], outputs, kSize, kSize);
}

/** One executed frame of the ID outputs (and the visualisation bytes, when marked). */
interface SegmentationFrame {
    readonly instanceId: Uint32Array;
    readonly materialId: Uint32Array;
    readonly classId: Uint32Array | null;
    readonly visualization: Uint8Array | null;
}

async function readUint(device: Device, graph: RenderGraph, name: string): Promise<Uint32Array> {
    const values = await read(device, graph.getOutput(name)!);
    return new Uint32Array(values.buffer, values.byteOffset, values.length);
}

async function readFrame(device: Device, graph: RenderGraph, outputs = kOutputs): Promise<SegmentationFrame> {
    let visualization: Uint8Array | null = null;
    if (outputs.includes("S.visualization")) {
        const raw = await device.renderContext.readTextureSubresource(graph.getOutput("S.visualization")!);
        visualization = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength).slice();
    }
    return {
        instanceId: await readUint(device, graph, "S.instanceId"),
        materialId: await readUint(device, graph, "S.materialId"),
        classId: outputs.includes("S.classId") ? await readUint(device, graph, "S.classId") : null,
        visualization,
    };
}

async function renderFrame(device: Device, graph: RenderGraph, outputs = kOutputs): Promise<SegmentationFrame> {
    graph.execute(device.renderContext);
    return readFrame(device, graph, outputs);
}

function sameIds(a: SegmentationFrame, b: SegmentationFrame): boolean {
    const equal = (x: ArrayLike<number> | null, y: ArrayLike<number> | null): boolean =>
        x === null || y === null ? x === y : x.length === y.length && Array.from(x).every((value, index) => value === y[index]);
    return (
        equal(a.instanceId, b.instanceId) &&
        equal(a.materialId, b.materialId) &&
        equal(a.classId, b.classId) &&
        equal(a.visualization, b.visualization)
    );
}

/** Interior pixels whose IDs differ from the ray cast, and how many interior pixels show each card. */
function compareWithExpected(
    frame: SegmentationFrame,
    expected: readonly ExpectedIds[],
): { interior: number; wrong: number; perSurface: Map<number, number> } {
    let interior = 0;
    let wrong = 0;
    const perSurface = new Map<number, number>();
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isInterior(expected, pixel)) continue;
        interior++;
        const ids = expected[pixel]!;
        perSurface.set(ids.surface, (perSurface.get(ids.surface) ?? 0) + 1);
        const matches =
            frame.instanceId[pixel] === ids.instanceId &&
            frame.materialId[pixel] === ids.materialId &&
            (frame.classId === null || frame.classId[pixel] === ids.classId);
        if (!matches) wrong++;
    }
    return { interior, wrong, perSurface };
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

gpuTest("SegmentationMap.exactIdsAgainstRayCast", async ({ device }) => {
    const scene = makeCardScene(device);
    const graph = buildSegmentationGraph(device, scene, { materialClasses: kMaterialClasses });
    const frame = await renderFrame(device, graph);
    const expected = expectedIds(scene, kMaterialClasses);
    const { interior, wrong, perSurface } = compareWithExpected(frame, expected);
    log(`cards: ${interior} interior px, ${wrong} wrong; px per surface ${JSON.stringify([...perSurface].sort((a, b) => a[0] - b[0]))}`);
    expectEq(perSurface.size, kCards.length + 1, "every card and background visible");
    expectEq(
        [...perSurface.values()].every((count) => count > 30),
        true,
        "each surface covers interior pixels",
    );
    expectEq(wrong, 0, "instance, material and class IDs exact at every interior pixel");

    // Spelled out at the centres of a few cards: index + 1, shared material, class table and unlabelled.
    const pixelOf = (x: number, y: number): number => y * kSize + x;
    const centreOfCard = (card: Card): number => {
        const tanHalfFovY = Math.tan(scene.camera.getFovY() / 2);
        const toPixel = (coordinate: number, flip: boolean): number => {
            const ndc = coordinate / -card.z / tanHalfFovY;
            return Math.floor(((flip ? -ndc : ndc) + 1) * 0.5 * kSize);
        };
        return pixelOf(toPixel((card.min[0] + card.max[0]) / 2, false), toPixel((card.min[1] + card.max[1]) / 2, true));
    };
    const card1 = centreOfCard(kCards[1]!);
    const card4 = centreOfCard(kCards[4]!);
    expectEq(
        [frame.instanceId[card1], frame.materialId[card1], frame.classId![card1]].join(","),
        "2,2,9",
        "card 1: instance 2, material 2, class 9",
    );
    expectEq(
        [frame.instanceId[card4], frame.materialId[card4], frame.classId![card4]].join(","),
        `5,4,${0xffffffff}`,
        "card 4: instance 5, material 4, unlabelled",
    );
    expectEq([frame.instanceId[0], frame.materialId[0], frame.classId![0]].join(","), "0,0,0", "corner pixel is background");
});

gpuTest("SegmentationMap.matchesStyleAovsIds", async ({ device }) => {
    // Same decoding as StyleAovs `ids` (raw instance / material id as floats), shifted by one, with 0 kept for background.
    const scene = makeCardScene(device);
    const graph = buildGraph(
        device,
        scene,
        [
            ["SegmentationMap", "S", {}],
            ["StyleAovs", "A", {}],
        ],
        [
            ["G.vbuffer", "S.vbuffer"],
            ["G.vbuffer", "A.vbuffer"],
        ],
        ["S.instanceId", "S.materialId", "A.ids"],
        kSize,
        kSize,
    );
    graph.execute(device.renderContext);
    const instanceId = await readUint(device, graph, "S.instanceId");
    const materialId = await readUint(device, graph, "S.materialId");
    const aovIds = await read(device, graph.getOutput("A.ids")!);
    const posW = await read(device, graph.getOutput("G.posW")!);
    let covered = 0;
    let wrong = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const isCovered = posW[pixel * 4 + 3] !== 0;
        if (isCovered) covered++;
        const expectedInstance = isCovered ? aovIds[pixel * 4]! + 1 : kBackgroundId;
        const expectedMaterial = isCovered ? aovIds[pixel * 4 + 1]! + 1 : kBackgroundId;
        if (instanceId[pixel] !== expectedInstance || materialId[pixel] !== expectedMaterial) wrong++;
    }
    log(`StyleAovs cross-check: ${covered} covered px, ${wrong} differ`);
    expectEq(covered > 0.3 * kSize * kSize && covered < kSize * kSize, true, "frame has cards and background");
    expectEq(wrong, 0, "IDs = StyleAovs ids + 1 on geometry, 0 on background");
});

gpuTest("SegmentationMap.stableUnderCameraMotion", async ({ device }) => {
    const scene = makeCardScene(device);
    const graph = buildSegmentationGraph(device, scene, { materialClasses: kMaterialClasses, paletteSeed: 3 });
    const first = await renderFrame(device, graph);
    setCamera(scene, kMovedPosition);
    const moved = await renderFrame(device, graph);
    const movedCheck = compareWithExpected(moved, expectedIds(scene, kMaterialClasses));
    setCamera(scene, [0, 0, 0]);
    const back = await renderFrame(device, graph);
    let changed = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) if (first.instanceId[pixel] !== moved.instanceId[pixel]) changed++;
    const idsOf = (frame: SegmentationFrame): string => [...new Set(frame.instanceId)].sort((a, b) => a - b).join(",");
    log(
        `camera motion: ${changed} px changed instance; moved pose ${movedCheck.wrong} wrong of ${movedCheck.interior}; IDs ${idsOf(first)} / ${idsOf(moved)}`,
    );
    expectEq(changed > 500, true, "the cards move on screen");
    expectEq(movedCheck.wrong, 0, "moved pose: IDs exact against the ray cast");
    expectEq(idsOf(first), idsOf(moved), "the same IDs label the same cards after motion");
    expectEq(sameIds(first, back), true, "back at the first pose: every output bit for bit");
});

gpuTest("SegmentationMap.paletteVisualization", async ({ device }) => {
    const scene = makeCardScene(device);
    const dataOnly = ["S.instanceId", "S.materialId"];
    const reference = await renderFrame(device, buildSegmentationGraph(device, scene, {}, dataOnly), dataOnly);
    const modes = [SegmentationVisualize.Instance, SegmentationVisualize.Material, SegmentationVisualize.Class];
    for (const mode of modes) {
        const name = SegmentationVisualize[mode]!;
        for (const paletteSeed of [0, 12345]) {
            const frame = await renderFrame(
                device,
                buildSegmentationGraph(device, scene, { materialClasses: kMaterialClasses, visualize: name, paletteSeed }),
            );
            const visualization = frame.visualization!;
            let wrong = 0;
            for (let pixel = 0; pixel < kSize * kSize; pixel++) {
                const ids = [frame.instanceId[pixel]!, frame.materialId[pixel]!, frame.classId![pixel]!];
                const expected = paletteColour(ids[mode]!, paletteSeed);
                for (let channel = 0; channel < 4; channel++) if (visualization[pixel * 4 + channel] !== expected[channel]) wrong++;
            }
            expectEq(wrong, 0, `${name}, seed ${paletteSeed}: palette = paletteColour() byte for byte`);
            const dataUnchanged = sameIds(
                { ...reference, classId: null, visualization: null },
                { ...frame, classId: null, visualization: null },
            );
            expectEq(dataUnchanged, true, `${name}, seed ${paletteSeed}: ID outputs do not depend on the visualisation`);
        }
    }
    log(`palette: ${modes.length} modes x 2 seeds byte-exact`);
});

gpuTest("SegmentationMap.backgroundIsZero", async ({ device }) => {
    const scene = makeCardScene(device);
    const frame = await renderFrame(device, buildSegmentationGraph(device, scene, { materialClasses: kMaterialClasses }));
    const expected = expectedIds(scene, kMaterialClasses);
    let background = 0;
    let wrong = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (expected[pixel]!.surface >= 0 || !isInterior(expected, pixel)) continue;
        background++;
        const zero = frame.instanceId[pixel] === 0 && frame.materialId[pixel] === 0 && frame.classId![pixel] === 0;
        const transparent = [0, 1, 2, 3].every((channel) => frame.visualization![pixel * 4 + channel] === 0);
        if (!zero || !transparent) wrong++;
    }
    log(`background: ${background} interior px`);
    expectEq(background > 1000, true, "frame border is background");
    expectEq(wrong, 0, "background: 0 in every ID output, transparent black in the visualisation");

    // Without a scene there is no geometry: every output is background.
    const graph = new RenderGraph(device, "SegmentationMapWithoutScene");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "SegmentationMap", {}), "S");
    for (const output of kOutputs) graph.markOutput(output);
    const empty = await renderFrame(device, graph);
    const allZero = (values: ArrayLike<number> | null): boolean => values !== null && Array.from(values).every((value) => value === 0);
    expectEq(
        allZero(empty.instanceId) && allZero(empty.materialId) && allZero(empty.classId) && allZero(empty.visualization),
        true,
        "no scene: every output 0",
    );
});

gpuTest("SegmentationMap.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = makeCardScene(device);
    const properties = { materialClasses: kMaterialClasses, visualize: "Class", paletteSeed: 99 };
    const firstGraph = buildSegmentationGraph(device, scene, properties);
    const first = await renderFrame(device, firstGraph);
    const second = await renderFrame(device, buildSegmentationGraph(device, scene, properties));
    const repeated = await renderFrame(device, firstGraph);
    expectEq(sameIds(first, second), true, "two fresh graphs bit for bit");
    expectEq(sameIds(first, repeated), true, "a second execute bit for bit");
});

gpuTest("SegmentationMap.coldVsConsecutive", async ({ device }) => {
    // The stylize scene and poses of the shared protocol: floor and two boxes of five face meshes each.
    const scene = makeScene(device);
    const makeGraph = () => buildSegmentationGraph(device, scene, { materialClasses: [1, 2, 3], visualize: "Instance", paletteSeed: 7 });
    const results = await coldVsConsecutive(device, scene, makeGraph, kOutputs, ["none", "camera-reset"]);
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

gpuTest("SegmentationMap.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = makeCardScene(device);
    const graph = buildSegmentationGraph(device, scene, { materialClasses: kMaterialClasses, visualize: "Material" });
    const before = await renderFrame(device, graph);
    const pass = graph.getPass("S")!;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { materialClasses: [0, 1] },
        { materialClasses: [2.5] },
        { materialClasses: { 0: 1 } },
        { visualize: "Depth" },
        { visualize: 1 },
        { paletteSeed: -3 },
        { paletteSeed: 2 ** 32 },
        // A valid change in the same update must not be applied either.
        { visualize: "Instance", idSource: "mesh" },
        { paletteSeed: 4, materialClasses: [1, 0xffffffff] },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, `state unchanged after ${JSON.stringify(update)}`);
    }
    const after = await renderFrame(device, graph);
    expectEq(sameIds(before, after), true, "outputs unchanged");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "properties round-trip");
});
