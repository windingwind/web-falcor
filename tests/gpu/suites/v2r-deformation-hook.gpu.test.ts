/**
 * The stack/4 deformation hook of the V2R item driver (v2r/deformation-hook.ts) on the synthetic city of
 * deformation-helpers.ts (street along -z, fold from z = -4 over 6 units):
 *  1. A hooked sample renders bit for bit like WorldBend.applyTo with the same properties, curve and times.
 *  2. The stage is a pure function of the request: a frame rendered cold equals the same frame at the end of a clip,
 *     and a frame rendered after an unrelated fold equals its cold render (previous time comes from the request).
 *  3. Clearing restores the undeformed scene bit for bit; an angle-0 request renders like no stage; the hook removes only
 *     stages it installed.
 *  4. Invalid requests are rejected with the reason and install nothing.
 */
import { CurveInterpolation, Properties, ScalarCurve, type Device, type RenderGraph, type Scene } from "@web-falcor/falcor";
import { WorldBend } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, kSize, log, read, type PassDecl } from "./stylize-helpers.js";
import { buildGraph } from "./fx-helpers.js";
import { makeCityScene } from "./deformation-helpers.js";
import { clearItemDeformation, installItemDeformation, parseItemDeformation, type ItemDeformation } from "../../../v2r/deformation-hook.js";

/** The fixture street of the WorldBend tests. */
const kStreet = { pivot: [0, 0, -4], direction: [0, 0, -1], up: [0, 1, 0], bendLength: 6 };
const kFrameTime = 1 / 24;
const kOutputs = ["G.posW", "G.mvec", "CSM.shadowMap", "L.color"];

type Outputs = Record<string, Float32Array>;

/** A fold opening from flat to 120 degrees over 4 seconds, as an item request at `time` after `previousTime`. */
function openingRequest(time: number, previousTime: number): ItemDeformation {
    return {
        bend: { ...kStreet },
        angleCurve: {
            keys: [
                { time: 0, value: 0 },
                { time: 4, value: 120 },
            ],
            interpolation: "Linear",
        },
        time,
        previousTime,
    };
}

/** G-buffer + cascaded shadow map + shadow-mapped DeferredLighting, as in the WorldBend tests. */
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
    return buildGraph(device, scene, passes, edges, kOutputs, kSize, kSize);
}

/** Animates the scene at `time`, renders once on a new graph and reads the outputs. */
async function renderAt(device: Device, scene: Scene, time: number): Promise<Outputs> {
    scene.animate(time);
    const graph = cityGraph(device, scene);
    graph.execute(device.renderContext);
    const out: Outputs = {};
    for (const name of kOutputs) out[name] = await read(device, graph.getOutput(name)!);
    return out;
}

/** A hooked sample on `scene`: install the request at its time, then render. */
async function hooked(device: Device, scene: Scene, request: ItemDeformation): Promise<Outputs> {
    installItemDeformation(scene, request, Number.NaN);
    return renderAt(device, scene, request.time!);
}

/** Output names that differ bitwise. */
function differing(first: Outputs, second: Outputs): string[] {
    return Object.keys(first).filter((name) => !bitwiseEqual(first[name]!, second[name]!));
}

/** Outputs of `actual` that match neither of two reference renders taken before and after it (driver re-optimisation, see fx-helpers). */
async function equalsReference(reference: () => Promise<Outputs>, actual: () => Promise<Outputs>): Promise<string[]> {
    const before = await reference();
    const result = await actual();
    const after = await reference();
    return Object.keys(result).filter((name) => !bitwiseEqual(result[name]!, before[name]!) && !bitwiseEqual(result[name]!, after[name]!));
}

gpuTest("V2RDeformationHook.matchesWorldBendPreset", async ({ device }) => {
    const time = 2.5;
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
    const direct = async () => {
        const scene = makeCityScene(device);
        preset.applyTo(scene, time, time - kFrameTime);
        return renderAt(device, scene, time);
    };
    const viaHook = () => hooked(device, makeCityScene(device), openingRequest(time, time - kFrameTime));
    const diff = await equalsReference(direct, viaHook);
    const flat = await renderAt(device, makeCityScene(device), time);
    const folded = await viaHook();
    log(
        `V2RDeformationHook vs WorldBend.applyTo: differing [${diff.join(", ")}]; vs flat city differing [${differing(folded, flat).join(", ")}]`,
    );
    expectEq(differing(folded, flat).includes("G.posW"), true, "control: the hooked fold changes the geometry");
    expectEq(diff.length, 0, "the hook renders bit for bit like the preset");
});

gpuTest("V2RDeformationHook.coldVsConsecutive", async ({ device }) => {
    const target = 3;
    const cold = () => hooked(device, makeCityScene(device), openingRequest(target, target - kFrameTime));
    const consecutive = async () => {
        const scene = makeCityScene(device);
        const graph = cityGraph(device, scene);
        let previous = 0;
        for (const time of [0, 0.75, 1.5, 2.25, target - kFrameTime, target]) {
            installItemDeformation(scene, openingRequest(time, previous), Number.NaN);
            scene.animate(time);
            graph.execute(device.renderContext);
            previous = time;
        }
        const out: Outputs = {};
        for (const name of kOutputs) out[name] = await read(device, graph.getOutput(name)!);
        return out;
    };
    // An unrelated fold rendered first: the previous time of the target comes from its request, not render order.
    const afterOther = async () => {
        const scene = makeCityScene(device);
        await hooked(device, scene, { bend: { ...kStreet, angleDeg: 45 }, time: 1, previousTime: 0.5 });
        return hooked(device, scene, openingRequest(target, target - kFrameTime));
    };
    const consecutiveDiff = await equalsReference(cold, consecutive);
    const orderDiff = await equalsReference(cold, afterOther);
    const control = differing(await cold(), await hooked(device, makeCityScene(device), openingRequest(target, target - 0.5)));
    log(
        `V2RDeformationHook cold vs consecutive [${consecutiveDiff.join(", ")}], after another fold [${orderDiff.join(", ")}]; control (previous time 0.5 s back) [${control.join(", ")}]`,
    );
    expectEq(control.includes("G.mvec"), true, "control: another previous time changes the motion vectors");
    expectEq(consecutiveDiff.length, 0, "a clip ends bit for bit at the cold render");
    expectEq(orderDiff.length, 0, "a frame after an unrelated fold equals its cold render");
});

gpuTest("V2RDeformationHook.clearAndIdentityRenderLikeNoStage", async ({ device }) => {
    const time = 2;
    const plain = () => renderAt(device, makeCityScene(device), time);
    const cleared = async () => {
        const scene = makeCityScene(device);
        await hooked(device, scene, openingRequest(time, time - kFrameTime));
        expectEq(clearItemDeformation(scene), true, "the hook removes the stage it installed");
        expectEq(scene.getDeformationStage(), null, "no stage after clearing");
        return renderAt(device, scene, time);
    };
    const identity = () =>
        hooked(device, makeCityScene(device), { bend: { ...kStreet, angleDeg: 0 }, time, previousTime: time - kFrameTime });
    const clearedDiff = await equalsReference(plain, cleared);
    const identityDiff = await equalsReference(plain, identity);
    // A stage installed by other code is not the hook's to remove.
    const scene = makeCityScene(device);
    new WorldBend(new Properties({ ...kStreet, angleDeg: 30 })).applyTo(scene, time);
    const foreignKept = !clearItemDeformation(scene) && scene.getDeformationStage() !== null;
    log(
        `V2RDeformationHook cleared vs plain [${clearedDiff.join(", ")}], angle 0 vs plain [${identityDiff.join(", ")}], foreign stage kept ${foreignKept}`,
    );
    expectEq(clearedDiff.length, 0, "a cleared scene renders like a scene that never had a stage");
    expectEq(identityDiff.length, 0, "an angle-0 request renders like no stage");
    expectEq(foreignKept, true, "a stage the hook did not install stays");
});

gpuTest("V2RDeformationHook.invalidRequestsRejected", ({ device }) => {
    const attempts: [string, unknown][] = [
        ["no bend", { time: 0 }],
        ["unknown property", { bend: { ...kStreet, angle: 1 } }],
        ["zero length", { bend: { ...kStreet, bendLength: 0 } }],
        ["up parallel to direction", { bend: { ...kStreet, up: [0, 0, 1] } }],
        ["empty curve", { bend: kStreet, angleCurve: { keys: [] } }],
        ["unknown interpolation", { bend: kStreet, angleCurve: { keys: [{ time: 0, value: 10 }], interpolation: "Smooth" } }],
        ["non-finite time", { bend: kStreet, time: Number.NaN }],
    ];
    const accepted: string[] = [];
    const scene = makeCityScene(device);
    for (const [name, request] of attempts) {
        try {
            installItemDeformation(scene, request as ItemDeformation, 0);
            accepted.push(name);
        } catch {
            // rejected, as required
        }
    }
    const valid = parseItemDeformation(openingRequest(1, 0)).angleAt(2);
    log(`V2RDeformationHook invalid requests accepted: [${accepted.join(", ")}]; valid curve angle at 2 s = ${valid}`);
    expectEq(accepted.length, 0, "every invalid request is rejected");
    expectEq(scene.getDeformationStage(), null, "a rejected request installs nothing");
    expectEq(valid, 60, "the curve request evaluates its keys");
});
