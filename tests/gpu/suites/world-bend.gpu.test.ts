/**
 * WorldBend GPU tests: the city fold preset on the synthetic city of deformation-helpers.ts (street along -z, fold from
 * z = -4 over 6 units). Expectations come from BendDeformation evaluated on the CPU, and from the same city with the fold
 * baked into static meshes.
 *  1. The vertex buffer holds the CPU formula of the preset's parameters (degrees, band region) bit for bit.
 *  2. Motion vectors of a fold animated by an angle curve equal the projected difference of the deformed positions at
 *     the explicit previous and current times.
 *  3. Angle 0 (constant, or a curve at its zero key) renders bit for bit like the scene without the preset.
 *  4. Shadows follow the fold: shadow map and lit image equal the baked city, and buildings shadow the folded wall.
 *  5. Cold vs consecutive with explicit time.
 *  6. Invalid property updates are rejected atomically: the preset renders as before.
 */

import {
    BendDeformation,
    BendRegion,
    CurveInterpolation,
    Properties,
    ScalarCurve,
    deformVertex,
    float3,
    packStaticVertices,
    type Device,
    type RenderGraph,
    type Scene,
} from "@web-falcor/falcor";
import { WorldBend } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, kSize, log, read, type PassDecl } from "./stylize-helpers.js";
import { buildGraph } from "./fx-helpers.js";
import {
    bakedCityMeshes,
    cityMeshes,
    deformedTriangles,
    makeCityScene,
    meshMoves,
    referenceMotionVectors,
    saveColor,
    sceneBufferBytes,
    worldVertices,
} from "./deformation-helpers.js";

/** The fixture street: folds up beyond z = -4 over 6 units. */
const kStreet = { pivot: [0, 0, -4], direction: [0, 0, -1], up: [0, 1, 0], bendLength: 6 };
const kFrameTime = 1 / 24;
const kGBufferOutputs = ["G.posW", "G.normW", "G.faceNormalW", "G.mvec"];
const kShadowOutputs = ["CSM.shadowMap", "L.color", "L.visibility"];
const kAllOutputs = [...kGBufferOutputs, ...kShadowOutputs];

type Outputs = Record<string, Float32Array>;

/** A fold that opens from flat to 120 degrees over 4 seconds (radius 2.9 at the end, above the 2-unit buildings). */
function openingFold(): WorldBend {
    const preset = new WorldBend(new Properties(kStreet));
    preset.setAngleCurve(
        new ScalarCurve(
            [
                { time: 0, value: 0 },
                { time: 4, value: 120 },
            ],
            CurveInterpolation.Linear,
        ),
    );
    return preset;
}

/** G-buffer + cascaded shadow map + DeferredLighting with shadow-map visibility; G-buffer channels marked too. */
function cityGraph(device: Device, scene: Scene): RenderGraph {
    const passes: PassDecl[] = [
        ["CascadedShadowMap", "CSM", { mapSize: 1024 }],
        ["DeferredLighting", "L", { brdf: "LambertGGX", skyLighting: "Off", shadowMode: "ShadowMap" }],
    ];
    const edges: [string, string][] = [
        ["G.vbuffer", "L.vbuffer"],
        ["G.viewW", "L.viewW"],
        ["CSM.shadowMap", "L.shadowMap"],
        ["CSM.cascadeData", "L.cascadeData"],
    ];
    return buildGraph(device, scene, passes, edges, kAllOutputs, kSize, kSize);
}

/** Optionally installs the preset at `time` / `previousTime`, animates, renders once on a new graph and reads the outputs. */
async function render(device: Device, scene: Scene, preset?: WorldBend, time = 0, previousTime = time): Promise<Outputs> {
    if (preset) preset.applyTo(scene, time, previousTime);
    scene.animate(time);
    const g = cityGraph(device, scene);
    g.execute(device.renderContext);
    const out: Outputs = {};
    for (const name of kAllOutputs) out[name] = await read(device, g.getOutput(name)!);
    return out;
}

/** Outputs of `actual` that match neither of two reference renders taken before and after it (driver re-optimisation, see fx-helpers). */
async function equalsReference(reference: () => Promise<Outputs>, actual: () => Promise<Outputs>): Promise<string[]> {
    const before = await reference();
    const result = await actual();
    const after = await reference();
    return Object.keys(result).filter((name) => !bitwiseEqual(result[name]!, before[name]!) && !bitwiseEqual(result[name]!, after[name]!));
}

gpuTest("WorldBend.deformedVerticesMatchFormula", async ({ device }) => {
    const preset = new WorldBend(new Properties({ ...kStreet, angleDeg: 75, region: "Band", bandHalfWidth: 2.5, bandFalloff: 2 }));
    // The expectation is built from the documented parameters, not from the preset: degrees to radians, band region.
    const expected = BendDeformation.create({
        pivot: new float3(0, 0, -4),
        direction: new float3(0, 0, -1),
        up: new float3(0, 1, 0),
        angle: (75 * Math.PI) / 180,
        bendLength: 6,
        region: BendRegion.Band,
        bandHalfWidth: 2.5,
        bandFalloff: 2,
    });
    const scene = makeCityScene(device);
    preset.applyTo(scene, 0);
    scene.animate(0);
    const vertices = await sceneBufferBytes(scene, "vertices");
    let offset = 0;
    const report: string[] = [];
    let ok = true;
    for (const [meshID, mesh] of cityMeshes().entries()) {
        const moved = meshMoves(mesh, expected);
        const expectedVertices = moved ? worldVertices(mesh).map((v) => deformVertex(expected, v)) : mesh.vertices;
        const expectedBytes = new Uint8Array(packStaticVertices(expectedVertices));
        const actual = vertices.subarray(offset * 48, (offset + mesh.vertices.length) * 48);
        const match = expectedBytes.every((b, i) => b === actual[i]);
        report.push(`mesh ${meshID} moved=${moved} ${match}`);
        ok &&= match;
        offset += mesh.vertices.length;
    }
    const out = await render(device, scene);
    await saveColor("world-bend-band-75deg", out["L.color"]!, kSize);
    log(`WorldBend vertex buffer vs CPU formula (75 deg, band 2.5 + 2): ${report.join("; ")}`);
    expectEq(ok, true, "deformed vertices equal the CPU formula bit for bit");
});

gpuTest("WorldBend.motionVectorsFollowAngleCurve", async ({ device }) => {
    const preset = openingFold();
    const time = 2.5;
    const scene = makeCityScene(device);
    const out = await render(device, scene, preset, time, time - kFrameTime);
    const triangles = deformedTriangles(preset.deformationAt(time), preset.deformationAt(time - kFrameTime));
    const reference = referenceMotionVectors(scene, out["G.posW"]!, kSize, triangles);
    const mvec = out["G.mvec"]!;
    const stride = mvec.length / (kSize * kSize);
    let compared = 0;
    let bad = 0;
    let maxError = 0;
    let maxMotion = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (Number.isNaN(reference[i * 2]!)) continue;
        compared++;
        const error = Math.max(Math.abs(mvec[i * stride]! - reference[i * 2]!), Math.abs(mvec[i * stride + 1]! - reference[i * 2 + 1]!));
        maxError = Math.max(maxError, error);
        maxMotion = Math.max(maxMotion, Math.hypot(reference[i * 2]!, reference[i * 2 + 1]!));
        // 1e-4 UV = 0.013 px at 128 px: float32 interpolation of prevPosH and posW.
        if (error > 1e-4) bad++;
    }
    await saveColor("world-bend-opening-t2.5", out["L.color"]!, kSize);
    log(
        `WorldBend mvec at t = ${time} (angle ${preset.angleAt(time)} deg, previous ${preset.angleAt(time - kFrameTime).toFixed(3)} deg): ${compared} px, ${bad} above 1e-4 UV, max error ${maxError.toExponential(2)}, max motion ${maxMotion.toFixed(4)} UV`,
    );
    expectEq(compared > 0.4 * kSize * kSize, true, `enough pixels compared (${compared})`);
    expectEq(maxMotion > 2e-3, true, `the fold moves between the frames (${maxMotion})`);
    expectEq(bad <= 0.002 * compared, true, `motion vectors match the deformation at both times (${bad} bad)`);
});

gpuTest("WorldBend.angleZeroIsIdentity", async ({ device }) => {
    const plain = makeCityScene(device);
    const constant = makeCityScene(device);
    const curve = makeCityScene(device);
    const flat = new WorldBend(new Properties({ ...kStreet, angleDeg: 0 }));
    const constantDiff = await equalsReference(
        () => render(device, plain),
        () => render(device, constant, flat, 1),
    );
    // The opening fold's curve is 0 at time 0: the same as no fold, also with the previous time at 0.
    const curveDiff = await equalsReference(
        () => render(device, plain),
        () => render(device, curve, openingFold(), 0),
    );
    log(`WorldBend angle 0: constant differing [${constantDiff.join(", ")}], curve at t = 0 differing [${curveDiff.join(", ")}]`);
    expectEq(constantDiff.length, 0, "angle 0 renders like the scene without the preset, bit for bit");
    expectEq(curveDiff.length, 0, "a curve at its zero key renders like the scene without the preset, bit for bit");
});

gpuTest("WorldBend.shadowsFollowFold", async ({ device }) => {
    const preset = new WorldBend(new Properties({ ...kStreet, angleDeg: 90 }));
    const baked = makeCityScene(device, bakedCityMeshes(preset.deformationAt(0)));
    const folded = makeCityScene(device);
    const diff = await equalsReference(
        () => render(device, baked),
        () => render(device, folded, preset, 0),
    );
    // Shadowed pixels on the folded wall: surfaces facing the camera side (+z) beyond the fold's start.
    const wallShadow = (out: Outputs): { wall: number; shadowed: number } => {
        const pos = out["G.posW"]!;
        const normal = out["G.normW"]!;
        const visibility = out["L.visibility"]!;
        const vStride = visibility.length / (kSize * kSize);
        let wall = 0;
        let shadowed = 0;
        for (let i = 0; i < kSize * kSize; i++) {
            if (pos[i * 4 + 3] === 0 || pos[i * 4 + 2]! > -6 || normal[i * 4 + 2]! < 0.7) continue;
            wall++;
            if (visibility[i * vStride]! < 0.5) shadowed++;
        }
        return { wall, shadowed };
    };
    const foldedOut = await render(device, folded);
    const flatOut = await render(device, makeCityScene(device));
    const foldedWall = wallShadow(foldedOut);
    const flatMapEqual = bitwiseEqual(foldedOut["CSM.shadowMap"]!, flatOut["CSM.shadowMap"]!);
    await saveColor("world-bend-shadows-90deg", foldedOut["L.color"]!, kSize);
    log(
        `WorldBend shadows: vs baked differing [${diff.join(", ")}]; folded wall ${foldedWall.wall} px, ${foldedWall.shadowed} shadowed; shadow map equal to flat city ${flatMapEqual}`,
    );
    expectEq(foldedWall.wall > 0.05 * kSize * kSize, true, `the folded wall is visible (${foldedWall.wall} px)`);
    expectEq(foldedWall.shadowed > 0, true, "buildings cast shadows onto the folded wall");
    expectEq(flatMapEqual, false, "the shadow map changes with the fold");
    expectEq(diff.length, 0, "shadow map, visibility and lighting equal the baked fold bit for bit");
});

gpuTest("WorldBend.coldVsConsecutive", async ({ device }) => {
    const preset = openingFold();
    const target = 3;
    const cold = () => render(device, makeCityScene(device), preset, target, target - kFrameTime);
    const consecutive = async () => {
        const scene = makeCityScene(device);
        const g = cityGraph(device, scene);
        for (const time of [0, 0.75, 1.5, 2.25, target]) {
            preset.applyTo(scene, time, time - kFrameTime);
            scene.animate(time);
            g.execute(device.renderContext);
        }
        const out: Outputs = {};
        for (const name of kAllOutputs) out[name] = await read(device, g.getOutput(name)!);
        return out;
    };
    const diff = await equalsReference(cold, consecutive);
    const other = await render(device, makeCityScene(device), preset, 2.25, 2.25 - kFrameTime);
    const coldTarget = await cold();
    const control = Object.keys(coldTarget).filter((name) => !bitwiseEqual(coldTarget[name]!, other[name]!));
    log(`WorldBend cold vs consecutive: differing [${diff.join(", ")}]; control (t = 2.25 vs 3) differing [${control.join(", ")}]`);
    expectEq(control.includes("G.posW") && control.includes("G.mvec"), true, "control: another time renders differently");
    expectEq(diff.length, 0, "consecutive frames end bit for bit at the cold render");
});

gpuTest("WorldBend.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const preset = new WorldBend(new Properties({ ...kStreet, angleDeg: 60 }));
    const scene = makeCityScene(device);
    await render(device, scene, preset, 0);
    const properties = preset.getProperties().toJSON();
    const rejected: string[] = [];
    const attempts: Record<string, unknown>[] = [
        { angleDeg: 90, bendLength: -2 },
        { angleDeg: 90, up: [0, 0, 1] },
        { angleDeg: 90, side: "Sideways" },
        { angleDeg: 90, pivot: [0, 0, Number.NaN] },
        { angleDeg: 90, angle: 1 },
    ];
    for (const update of attempts) {
        try {
            preset.setProperties(new Properties(update as never));
        } catch (error) {
            rejected.push((error as Error).message);
        }
    }
    const unchanged = JSON.stringify(preset.getProperties().toJSON()) === JSON.stringify(properties);
    const diff = await equalsReference(
        () => render(device, makeCityScene(device), new WorldBend(new Properties({ ...kStreet, angleDeg: 60 })), 0),
        () => render(device, scene, preset, 0),
    );
    log(
        `WorldBend rejected ${rejected.length}/${attempts.length} updates (${rejected.map((m) => m.split(":")[1]?.trim().slice(0, 40)).join(" | ")}); properties unchanged ${unchanged}; render differing [${diff.join(", ")}]`,
    );
    expectEq(rejected.length, attempts.length, "every invalid update throws");
    expectEq(unchanged, true, "rejected updates leave the properties unchanged");
    expectEq(diff.length, 0, "the preset renders as before the rejected updates");
});
