/**
 * glTF skinning on the GPU against three.js reference poses (tests/gpu/assets/skinning-reference.json, written by
 * scripts/gen-skinning-reference.mjs). Each case renders G.posW from the front through the SceneBuilder import path
 * that pyscenes use and compares the visible world-space x/y extents with the reference model's bounds:
 * RobotExpressive (two skins over the same 43 joints, unnormalized hand weights) at several Walking times, a pyscene's
 * {"animationClip": None} as a static bind pose, the same skins with no clip or morph target animating the scene, and
 * the single-skin synthetic rig.
 */

import { GltfImporter, Scene, SceneBuilderBridge, TextureManager, float3, fovYToFocalLength, initScripting, runSceneScript, type Device, type RenderGraph } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { read } from "./stylize-helpers.js";

const kAssetBase = "/tests/gpu/assets";
const kResolution = 256;
// A distant, narrow camera keeps the view close to orthographic, so the extreme visible pixels lie on the model's
// silhouette extremes. Their world x/y then differ from the bounds by at most ~0.05 (parallax across RobotExpressive's
// 1.7 units of depth seen from 120 units, plus one pixel), while the unnormalized hands moved them by 0.36 to 0.83.
const kCameraDistance = 120;
const kExtentTolerance = 0.1;
// The view spans the model's larger x/y size plus this margin on each side.
const kViewMargin = 0.15;

interface ReferencePose {
    clip: string | null;
    time: number;
    primitives: { min: number[]; max: number[] }[];
}

interface SkinningReference {
    assets: { file: string; poses: ReferencePose[] }[];
}

/** World-space x/y extents. */
interface Extents {
    min: [number, number];
    max: [number, number];
}

/** The three.js reference poses recorded for one asset. */
async function loadReferencePoses(file: string): Promise<ReferencePose[]> {
    const reference = (await (await fetch(`${kAssetBase}/skinning-reference.json`)).json()) as SkinningReference;
    const asset = reference.assets.find((candidate) => candidate.file === file);
    if (!asset) throw new Error(`skinning-reference.json has no poses for ${file}`);
    return asset.poses;
}

/** The reference model's x/y bounds at one pose (the union of its primitives). */
function referenceExtents(pose: ReferencePose): Extents {
    const extents: Extents = { min: [Infinity, Infinity], max: [-Infinity, -Infinity] };
    for (const { min, max } of pose.primitives) {
        for (const axis of [0, 1]) {
            extents.min[axis] = Math.min(extents.min[axis]!, min[axis]!);
            extents.max[axis] = Math.max(extents.max[axis]!, max[axis]!);
        }
    }
    return extents;
}

/** Looks at the union of `poses` from +Z with a view that just contains it. */
function frameFront(scene: Scene, poses: ReferencePose[]): void {
    const all = poses.map(referenceExtents);
    const min = [0, 1].map((axis) => Math.min(...all.map((e) => e.min[axis]!)));
    const max = [0, 1].map((axis) => Math.max(...all.map((e) => e.max[axis]!)));
    const center = new float3((min[0]! + max[0]!) / 2, (min[1]! + max[1]!) / 2, 0);
    const viewHeight = Math.max(max[0]! - min[0]!, max[1]! - min[1]!) + 2 * kViewMargin;
    scene.camera.setPosition(new float3(center.x, center.y, kCameraDistance));
    scene.camera.setTarget(center);
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    scene.camera.setFocalLength(fovYToFocalLength(2 * Math.atan(viewHeight / 2 / kCameraDistance), scene.camera.frameHeight));
}

/** A G-buffer graph that renders the scene's world positions. */
function positionGraph(device: Device, scene: Scene): RenderGraph {
    return buildGraph(device, scene, [], [], ["G.posW"], kResolution, kResolution);
}

/** Poses the scene at `time`, renders G.posW and returns the x/y extents of the covered pixels. */
async function renderedExtents(device: Device, scene: Scene, graph: RenderGraph, time: number): Promise<Extents> {
    scene.animate(time);
    graph.execute(device.renderContext);
    const position = await read(device, graph.getOutput("G.posW")!);
    const extents: Extents = { min: [Infinity, Infinity], max: [-Infinity, -Infinity] };
    let covered = 0;
    for (let pixel = 0; pixel < position.length / 4; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        covered++;
        for (const axis of [0, 1]) {
            extents.min[axis] = Math.min(extents.min[axis]!, position[pixel * 4 + axis]!);
            extents.max[axis] = Math.max(extents.max[axis]!, position[pixel * 4 + axis]!);
        }
    }
    expectEq(covered > 100, true, `the model is rendered at ${time} s`);
    return extents;
}

/** Each rendered extent lies within kExtentTolerance of the reference one. */
function expectExtents(actual: Extents, expected: Extents, what: string): void {
    const axes = ["x", "y"];
    for (const axis of [0, 1]) {
        for (const [bound, a, e] of [["min", actual.min[axis]!, expected.min[axis]!], ["max", actual.max[axis]!, expected.max[axis]!]] as const) {
            expectEq(Math.abs(a - e) < kExtentTolerance, true, `${what}: ${bound} ${axes[axis]} ${a.toFixed(3)} vs three.js ${e.toFixed(3)}`);
        }
    }
}

gpuTest("GltfSkinning.robotExpressiveWalkingMatchesReference", async ({ device }) => {
    const poses = (await loadReferencePoses("RobotExpressive.glb")).filter((pose) => pose.clip === "Walking");
    const builder = new SceneBuilderBridge();
    builder.importScene(`${kAssetBase}/RobotExpressive.glb`, { animationClip: "Walking" });
    const scene = await builder.resolve(device, "");
    frameFront(scene, poses);
    const graph = positionGraph(device, scene);
    for (const pose of poses) expectExtents(await renderedExtents(device, scene, graph, pose.time), referenceExtents(pose), `Walking at ${pose.time} s`);
});

gpuTest("GltfSkinning.pythonNoneImportsBindPose", async ({ device }) => {
    const bindPose = (await loadReferencePoses("RobotExpressive.glb")).find((pose) => pose.clip === null)!;
    await initScripting("/node_modules/pyodide");
    const scene = await runSceneScript(device, 'sceneBuilder.importScene("RobotExpressive.glb", {"animationClip": None})', kAssetBase);
    frameFront(scene, [bindPose]);
    const graph = positionGraph(device, scene);
    // Every clip used to play here; the bind pose must hold at any time.
    for (const time of [0, 0.5]) expectExtents(await renderedExtents(device, scene, graph, time), referenceExtents(bindPose), `None at ${time} s`);
});

gpuTest("GltfSkinning.unanimatedSkinRendersBindPose", async ({ device }) => {
    // Without its head's morph targets nothing animates RobotExpressive, yet its skins must still take the bind pose:
    // the hands' unskinned vertices under their node transform lie 2.5 units away from it.
    const bindPose = (await loadReferencePoses("RobotExpressive.glb")).find((pose) => pose.clip === null)!;
    const bytes = new Uint8Array(await (await fetch(`${kAssetBase}/RobotExpressive.glb`)).arrayBuffer());
    const textureManager = new TextureManager();
    const parsed = await GltfImporter.parseToDescs(bytes, "", textureManager, { animationClip: null });
    for (const mesh of parsed.meshes) mesh.morph = undefined;
    const scene = new Scene(device, parsed.meshes, parsed.materials, parsed.lights, textureManager, [], parsed.nodes, parsed.animations, parsed.cameraNodeID, parsed.weightTracks);
    frameFront(scene, [bindPose]);
    expectExtents(await renderedExtents(device, scene, positionGraph(device, scene), 0), referenceExtents(bindPose), "unanimated skins");
});

gpuTest("GltfSkinning.singleSkinMatchesReference", async ({ device }) => {
    const poses = await loadReferencePoses("batch1-synthetic-rig.gltf");
    const walk = poses.find((pose) => pose.clip === "Walk")!;
    const builder = new SceneBuilderBridge();
    builder.importScene(`${kAssetBase}/batch1-synthetic-rig.gltf`, { animationClip: "Walk" });
    const scene = await builder.resolve(device, "");
    frameFront(scene, poses);
    const graph = positionGraph(device, scene);
    expectExtents(await renderedExtents(device, scene, graph, walk.time), referenceExtents(walk), `Walk at ${walk.time} s`);
});
