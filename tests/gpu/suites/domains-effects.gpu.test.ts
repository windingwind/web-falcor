/** Acceptance controls for the new domain-build effects, independent of item data. */
import { type RenderGraph } from "@web-falcor/falcor";
import { lightningFlash, type LightningLayer } from "@web-falcor/render-passes";
import { gpuTest } from "../harness/registry.js";
import { buildGraph, kPoseA, renderShot, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, kSize, makeScene, type PassDecl } from "./stylize-helpers.js";

const kLighting: PassDecl = ["DeferredLighting", "L", { brdf: "LambertGGX", shadowMode: "RayTraced" }];
const kLightingEdges: [string, string][] = [["G.vbuffer", "L.vbuffer"], ["G.viewW", "L.viewW"]];

function changedPixels(first: Float32Array, second: Float32Array): number {
    let changed = 0;
    for (let index = 0; index < first.length; index += 4) {
        if (Math.max(...[0, 1, 2].map((channel) => Math.abs(first[index + channel]! - second[index + channel]!))) > 1e-5) changed++;
    }
    return changed;
}

gpuTest("Domains2.lightningIlluminationAndTiming", async ({ device }) => {
    const scene = makeScene(device, [0.08, 0.1, 0.14]);
    await warmUp(device, scene);
    const outputs = ["L.color", "B.color", "B.flash", "F.dst", "F.illumination"];
    const graph = buildGraph(device, scene, [
        kLighting,
        ["LightningLayer", "B", { start: [0, 3, 0], end: [0.2, 0.1, 0], width: 0.05, time: 0 }],
        ["LightningLight", "F", { position: [0, 3, 0], intensity: 20, radius: 4 }],
    ], [...kLightingEdges, ["G.posW", "B.posW"], ["L.color", "F.color"], ["G.posW", "F.posW"],
        ["G.normW", "F.normW"], ["G.diffuseOpacity", "F.albedo"], ["B.flash", "F.flash"]], outputs, kSize, kSize);
    const [lit] = await renderShot(device, scene, graph, kPoseA, 1, outputs);
    if (!lit || changedPixels(lit[0]!, lit[3]!) < 100) throw new Error("Lightning did not illuminate scene geometry.");
    if (!lit[1]!.some((value, index) => index % 4 < 3 && value > 0.01)) throw new Error("Lightning bolt is invisible.");
    (graph.getPass("B") as LightningLayer).setTime(0.3);
    const [dark] = await renderShot(device, scene, graph, kPoseA, 1, outputs);
    if (!dark || !bitwiseEqual(dark[0]!, dark[3]!)) throw new Error("An inactive flash changed the lighting.");
    if (lightningFlash(0.3, 0.5, 0.09, 0) !== 0 || lightningFlash(0, 0.5, 0.09, 0) !== 1) {
        throw new Error("Lightning event envelope is wrong.");
    }
});

async function imageControl(graph: RenderGraph, device: Parameters<typeof renderShot>[0], scene: Parameters<typeof renderShot>[1]): Promise<void> {
    const [result] = await renderShot(device, scene, graph, kPoseA, 1, ["L.color", "P.dst"]);
    if (!result || !bitwiseEqual(result[0]!, result[1]!)) throw new Error("Zero-intensity effect was not an identity.");
}

gpuTest("Domains2.paperIdentity", async ({ device }) => {
    const scene = makeScene(device, [0.15, 0.2, 0.25]);
    await warmUp(device, scene);
    const graph = buildGraph(device, scene, [kLighting, ["PaperOverlay", "P", { strength: 0 }]],
        [...kLightingEdges, ["L.color", "P.src"]], ["L.color", "P.dst"], kSize, kSize);
    await imageControl(graph, device, scene);
});

gpuTest("Domains2.sensorNoiseIdentityAndResidual", async ({ device }) => {
    const scene = makeScene(device, [0.15, 0.2, 0.25]);
    await warmUp(device, scene);
    for (const amount of [0, 0.04]) {
        const graph = buildGraph(device, scene, [kLighting, ["SensorNoise", "P", { readNoise: amount, shotNoise: 0 }]],
            [...kLightingEdges, ["L.color", "P.src"]], ["L.color", "P.dst", "P.residual"], kSize, kSize);
        const [result] = await renderShot(device, scene, graph, kPoseA, 1, ["L.color", "P.dst", "P.residual"]);
        if (!result) throw new Error("Noise control did not render.");
        if (amount === 0 && !bitwiseEqual(result[0]!, result[1]!)) throw new Error("Zero sensor noise changed the image.");
        if (amount > 0 && changedPixels(result[0]!, result[1]!) < 100) throw new Error("Sensor noise was invisible.");
        if (!result[2]!.every(Number.isFinite)) throw new Error("Noise residual was non-finite.");
    }
});
