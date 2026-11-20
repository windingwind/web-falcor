/**
 * GridVolume placement on a scene node (SceneBuilder.addGridVolume(volume, nodeID), as native): a procedural fog box
 * attached to a translated, rotated and scaled node is seen by the shaders at the node and nowhere else.
 *  - placedTransmittance: GridVolumeSampler (unmodified upstream) transmittance along rays through the placed box
 *    equals the transmittance of the same box at the origin along the matching local rays (squared where the node
 *    doubles the length), and a ray through the origin no longer meets the volume.
 *  - debuggerShowsPlacedVolume: SceneDebugger, the renderer that draws grid volumes, darkens only pixels inside the
 *    projected placed box.
 *  - defaultUnchanged: volumes added without a node upload the same GridVolumeData, bit for bit, as before
 *    placement existed; the reference hash was recorded on the pre-placement engine (see kUnplacedVolumeDataHash).
 *  - animatedNodeRejected: placement is static; a volume on an animated node fails the build with a clear error.
 *
 * Note: Falcor's PathTracer does not sample grid volumes (TracePass maps HitType::Volume to a miss and PathTracer.slang
 * only knows homogeneous material volumes), so these tests use the volume consumers that exist.
 */

import {
    Buffer,
    ComputePass,
    DefineList,
    DistanceSampler,
    GridVolumeSampler,
    MemoryType,
    RenderGraph,
    ResourceBindFlags,
    TransmittanceEstimator,
    createPass,
    float3,
    initScripting,
    runSceneScript,
    type Device,
    type Scene,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { read } from "./stylize-helpers.js";

/** The node: translate (2, 1, -3), turn 90 deg about +y, stretch local x by 2. */
const kNodeTranslation = [2, 1, -3] as const;
// A 1 x 0.5 x 0.25 m fog box with 5 cm voxels; its density is symmetric about the box centre, so the sign convention
// of the 90 deg turn cannot change any expectation below.
const kVolumeScript = (placed: boolean, densityScale: number): string => `
v = GridVolume('box')
v.densityGrid = Grid.createBox(1.0, 0.5, 0.25, 0.05)
v.densityScale = ${densityScale}
t = Transform()
t.translation = float3(${kNodeTranslation.join(", ")})
t.rotationEulerDeg = float3(0, 90, 0)
t.scaling = float3(2, 1, 1)
node = sceneBuilder.addNode('volumeNode', t)
${placed ? "sceneBuilder.addGridVolume(v, node)" : "sceneBuilder.addGridVolume(v)"}
`;
// Moderate optical depths: the doubled 1 m axis keeps a transmittance near 0.3.
const kDensityScale = 0.8;
// Ratio-tracking estimates over kSamples samples; the existing sampler suite uses the same tolerance.
const kSamples = 8192;
const kTransmittanceTolerance = 0.02;
const kImageSize = 128;

type Ray = { origin: [number, number, number]; dir: [number, number, number] };

/** Mean transmittance per ray (GridVolumeSamplerTest.cs.slang, ratio tracking on the NanoVDB grid). */
async function transmittance(device: Device, scene: Scene, rays: Ray[]): Promise<number[]> {
    const data = new Float32Array(rays.length * 8);
    rays.forEach((ray, i) => data.set([...ray.origin, 0, ...ray.dir, 0], i * 8));
    const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
    const rayBuffer = new Buffer(device, { size: data.byteLength, structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal });
    rayBuffer.setBlob(data);
    const results = new Buffer(device, { size: rays.length * 8, structSize: 8, bindFlags: storage, memoryType: MemoryType.DeviceLocal });
    const sampler = new GridVolumeSampler(scene, {
        useBrickedGrid: false,
        transmittanceEstimator: TransmittanceEstimator.RatioTracking,
        distanceSampler: DistanceSampler.DeltaTracking,
    });
    const defines = new DefineList().addAll(scene.getSceneDefines()).addAll(sampler.getDefines());
    const pass = ComputePass.create(device, { path: "WebFalcor/GridVolumeSamplerTest.cs.slang", defines });
    const root = pass.getRootVar();
    scene.bindShaderData(root);
    root["CB"]["gRayCount"] = rays.length;
    root["CB"]["gSamples"] = kSamples;
    root["gRays"] = rayBuffer;
    root["gResults"] = results;
    pass.execute(device.renderContext, rays.length, 1);
    const values = new Float32Array((await device.renderContext.readBuffer(results)).buffer);
    rayBuffer.destroy();
    results.destroy();
    return rays.map((_ray, i) => values[i * 2]!);
}

gpuTest("GridVolumeTransform.placedTransmittance", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const placed = await runSceneScript(device, kVolumeScript(true, kDensityScale), "");
    const reference = await runSceneScript(device, kVolumeScript(false, kDensityScale), "");
    // Off-centre by about a quarter voxel so no ray runs along a voxel boundary.
    const d = 0.013;
    const [nx, ny, nz] = kNodeTranslation;
    // World rays through the placed box; each crosses one local axis (x doubled in length, z, y).
    const placedRays: Ray[] = [
        { origin: [nx + d, ny + d, nz - 3], dir: [0, 0, 1] },
        { origin: [nx - 3, ny + d, nz + d], dir: [1, 0, 0] },
        { origin: [nx + d, ny - 3, nz + d], dir: [0, 1, 0] },
        { origin: [d, d, -3], dir: [0, 0, 1] },
    ];
    // The matching rays through the box at the origin, along its local x, z and y axes.
    const referenceRays: Ray[] = [
        { origin: [-3, d, d], dir: [1, 0, 0] },
        { origin: [d, d, -3], dir: [0, 0, 1] },
        { origin: [d, -3, d], dir: [0, 1, 0] },
        { origin: [d, d, -3], dir: [0, 0, 1] },
    ];
    const [alongX, alongZ, alongY, throughOrigin] = await transmittance(device, placed, placedRays);
    const [referenceX, referenceZ, referenceY, referenceOrigin] = await transmittance(device, reference, referenceRays);
    console.error(
        `# placed T: x2 ${alongX!.toFixed(4)} (ref^2 ${(referenceX! ** 2).toFixed(4)}), z ${alongZ!.toFixed(4)} (ref ${referenceZ!.toFixed(4)}), ` +
            `y ${alongY!.toFixed(4)} (ref ${referenceY!.toFixed(4)}), origin ${throughOrigin} (unplaced ${referenceOrigin!.toFixed(4)})`,
    );
    expectEq(referenceX! < 0.8 && referenceY! < 0.95 && referenceOrigin! < 0.95, true, "the reference rays cross the box");
    expectEq(Math.abs(alongX! - referenceX! ** 2) < kTransmittanceTolerance, true, "the node's x2 scale doubles the optical depth");
    expectEq(Math.abs(alongZ! - referenceZ!) < kTransmittanceTolerance, true, "the turned box's local z lies along world x");
    expectEq(Math.abs(alongY! - referenceY!) < kTransmittanceTolerance, true, "local y stays world y");
    expectEq(throughOrigin, 1, "nothing is left at the origin");
    placed.destroy();
    reference.destroy();
});

/** SceneDebugger's output for a scene (volumes on, default face-normal mode, nothing to hit but the volume). */
async function debuggerImage(device: Device, scene: Scene): Promise<Float32Array> {
    scene.camera.setPosition(new float3(4.5, 3, 4));
    scene.camera.setTarget(new float3(1, 0.5, -1.5));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    const graph = new RenderGraph(device, "GridVolumeTransformDebugger");
    graph.onResize(kImageSize, kImageSize);
    graph.addPass(createPass(device, "SceneDebugger", { showVolumes: true }), "D");
    graph.markOutput("D.output");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("D.output")!);
}

/** Pixel (column, row from the top) of a world point under the scene camera. */
function project(scene: Scene, point: readonly number[]): [number, number] {
    const m = scene.camera.getViewProjMatrix();
    const clip = [0, 1, 3].map((row) => m.get(row, 0) * point[0]! + m.get(row, 1) * point[1]! + m.get(row, 2) * point[2]! + m.get(row, 3));
    const ndc = [clip[0]! / clip[2]!, clip[1]! / clip[2]!];
    return [(ndc[0]! * 0.5 + 0.5) * kImageSize, (0.5 - ndc[1]! * 0.5) * kImageSize];
}

gpuTest("GridVolumeTransform.debuggerShowsPlacedVolume", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    // Same script with zero density: identical rays, no attenuation.
    const empty = await runSceneScript(device, kVolumeScript(true, 0), "");
    const placed = await runSceneScript(device, kVolumeScript(true, 16), "");
    const without = await debuggerImage(device, empty);
    const withVolume = await debuggerImage(device, placed);

    // Projected rectangle of the box where the node puts it, from the grid's own bounds (not the engine's placed
    // bounds): the grid is centred, so local z spans world x around 2, y stays, local x doubled spans z around -3.
    const local = placed.gridVolumes[0]!.densityGrid!.worldBounds;
    const halfX = Math.max(-local.min[0], local.max[0]);
    const halfZ = Math.max(-local.min[2], local.max[2]);
    const [nx, ny, nz] = kNodeTranslation;
    const box = {
        min: [nx - halfZ, ny + local.min[1], nz - 2 * halfX] as const,
        max: [nx + halfZ, ny + local.max[1], nz + 2 * halfX] as const,
    };
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) =>
        project(placed, [c & 1 ? box.max[0] : box.min[0], c & 2 ? box.max[1] : box.min[1], c & 4 ? box.max[2] : box.min[2]]),
    );
    const margin = 1;
    const rect = {
        x0: Math.min(...corners.map((p) => p[0])) - margin,
        x1: Math.max(...corners.map((p) => p[0])) + margin,
        y0: Math.min(...corners.map((p) => p[1])) - margin,
        y1: Math.max(...corners.map((p) => p[1])) + margin,
    };
    const origin = project(placed, [0, 0, 0]);
    const nodeCentre = project(placed, kNodeTranslation);
    let changed = 0;
    let outside = 0;
    for (let y = 0; y < kImageSize; y++) {
        for (let x = 0; x < kImageSize; x++) {
            const i = (y * kImageSize + x) * 4;
            if (without[i] === withVolume[i] && without[i + 1] === withVolume[i + 1] && without[i + 2] === withVolume[i + 2]) continue;
            changed++;
            const [cx, cy] = [x + 0.5, y + 0.5];
            if (cx < rect.x0 || cx > rect.x1 || cy < rect.y0 || cy > rect.y1) outside++;
        }
    }
    const centreIndex = (Math.floor(nodeCentre[1]) * kImageSize + Math.floor(nodeCentre[0])) * 4;
    console.error(
        `# debugger: ${changed} px changed, ${outside} outside the projected box ${JSON.stringify(rect)}; node at ${nodeCentre}, origin at ${origin}; ` +
            `centre ${without[centreIndex]} -> ${withVolume[centreIndex]}`,
    );
    expectEq(
        origin[0] < rect.x0 || origin[0] > rect.x1 || origin[1] < rect.y0 || origin[1] > rect.y1,
        true,
        "the origin projects outside the box (setup)",
    );
    expectEq(changed > 50, true, "the placed volume shows");
    expectEq(outside, 0, "only pixels inside the placed box change");
    expectEq(withVolume[centreIndex]! < without[centreIndex]!, true, "the node centre is attenuated");
    empty.destroy();
    placed.destroy();
});

/** FNV-1a over the bit patterns of a float array. */
function fnv1a(values: Float32Array): string {
    const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
    let hash = 0x811c9dc5;
    for (const word of words) {
        for (let shift = 0; shift < 32; shift += 8) {
            hash ^= (word >>> shift) & 0xff;
            hash = Math.imul(hash, 0x01000193) >>> 0;
        }
    }
    return hash.toString(16).padStart(8, "0");
}

/** Two unplaced volumes with every GridVolumeData field set: a box, and a sphere with an emission grid. */
const kUnplacedScript = `
a = GridVolume('box')
a.densityGrid = Grid.createBox(1.0, 0.5, 0.25, 0.05)
a.densityScale = 0.8
a.albedo = float3(0.5, 0.6, 0.7)
a.anisotropy = 0.3
sceneBuilder.addGridVolume(a)
b = GridVolume('sphere')
b.densityGrid = Grid.createSphere(0.5, 0.02)
b.emissionGrid = Grid.createSphere(0.3, 0.02)
b.emissionScale = 2.0
b.emissionTemperature = 1500.0
sceneBuilder.addGridVolume(b)
`;
// FNV-1a of both volumes' GridVolumeData as GridVolumeDataProbe reads it, recorded on the engine before volume placement
// existed (commit ca21494b with this scene, run vol-iter2). Unplaced volumes must upload exactly these bytes.
const kUnplacedVolumeDataHash = "ed05fc27";
const kVolumeDataFloats = 48;

gpuTest("GridVolumeTransform.defaultUnchanged", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const scene = await runSceneScript(device, kUnplacedScript, "");
    expectEq(scene.gridVolumes.length, 2, "both volumes load");
    const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
    const pass = ComputePass.create(device, { path: "WebFalcor/GridVolumeDataProbe.cs.slang", defines: scene.getSceneDefines() });
    const data = new Float32Array(2 * kVolumeDataFloats);
    for (let volume = 0; volume < 2; volume++) {
        const output = new Buffer(device, {
            size: kVolumeDataFloats * 4,
            structSize: 4,
            bindFlags: storage,
            memoryType: MemoryType.DeviceLocal,
        });
        const root = pass.getRootVar();
        scene.bindShaderData(root);
        root["CB"]["gVolumeIndex"] = volume;
        root["gOut"] = output;
        pass.execute(device.renderContext, 1, 1);
        data.set(new Float32Array((await device.renderContext.readBuffer(output)).buffer), volume * kVolumeDataFloats);
        output.destroy();
    }
    const hash = fnv1a(data);
    console.error(`# unplaced GridVolumeData hash ${hash}: ${Array.from(data).join(",")}`);
    expectEq(data[kVolumeDataFloats + 32 + 3], 1, "the probe reads the second volume (densityScale 1)");
    expectEq(hash, kUnplacedVolumeDataHash, "unplaced volumes upload the same bytes as before placement");
    scene.destroy();
});

gpuTest("GridVolumeTransform.animatedNodeRejected", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const script = `${kVolumeScript(true, 1)}
a = Animation('spin', node, 2.0)
a.addKeyframe(0.0, Transform())
sceneBuilder.addAnimation(a)
`;
    let message = "";
    try {
        (await runSceneScript(device, script, "")).destroy();
    } catch (error) {
        message = String(error);
    }
    console.error(`# animated node: ${message}`);
    expectEq(message.includes("static nodes only"), true, "a volume on an animated node is rejected");
});
