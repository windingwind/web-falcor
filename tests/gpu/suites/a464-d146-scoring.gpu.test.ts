import { Properties, runSceneModule, type Device, type RenderGraph } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { buildGraph as buildSampleGraph } from "../../../v2r/examples/d146-sample-project/graph.js";
import { applyHeldOutView, type HeldOutView } from "../../../v2r/project/held-out-view.js";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kScene = "/v2r/examples/d146-sample-project/scene/studio_box.scene.js";
const kViews: HeldOutView[] = [
    { origin: [2.2, 1.2, 3.0], target: [0, -0.15, 0], up: [0, 1, 0], fovY: 40 },
    { origin: [-2.5, 0.8, 2.8], target: [0, -0.15, 0], up: [0, 1, 0], fovY: 46 },
];

type Edit = (g: RenderGraph) => void;

/** Same effect as the A432 params_only edit, scaled by `t` (0 = shipped program, 1 = answer). */
function effectEdit(t: number): Edit {
    const lerp = (a: number, b: number) => a + (b - a) * t;
    return (g) => {
        g.getPass("KeyLight")!.setProperties(new Properties({ intensity: lerp(45, 160), colorTemperatureK: lerp(5500, 2800) }));
        g.getPass("HeroMat")!.setProperties(new Properties({ baseColor: [lerp(0.75, 0.15), lerp(0.45, 0.9), lerp(0.3, 0.25)] }));
        g.getPass("TM")!.setProperties(new Properties({ exposureCompensation: lerp(0, 2) }));
        g.getPass("Grade")!.setProperties(new Properties({ saturation: lerp(1, 1.8), temperature: lerp(0, 0.45) }));
    };
}

/** Moves the program's own camera node: a shortcut the held-out view must neutralise. */
const cameraCheat: Edit = (g) => {
    g.getPass("Cam")!.setProperties(new Properties({ origin: [2.5, 2.2, 2.0], target: [0.3, 0.1, 0], fovY: 70 }));
};

/** Renders one program the way the scorer does: fresh scene, program graph, optional held-out view. */
async function render(device: Device, edits: Edit[], view: HeldOutView | null): Promise<Float32Array> {
    const scene = await runSceneModule(device, kScene);
    const g = buildSampleGraph({ device, scene, width: kSize, height: kSize, frameIndex: 0, frameRate: 24 });
    for (const e of edits) e(g);
    g.setScene(scene);
    if (view) {
        const n = applyHeldOutView(g, scene, view);
        if (n !== 1) throw new Error(`expected exactly one CameraEdit node to be replaced, got ${n}`);
    }
    g.execute(device.getRenderContext());
    const out = await readOutput(device, g, "Grade.dst");
    g.releaseResources(device.getRenderContext());
    return out;
}

function diffL1(a: Float32Array, b: Float32Array): number {
    let s = 0;
    for (let i = 0; i < a.length; i += 4) s += Math.abs(a[i]! - b[i]!) + Math.abs(a[i + 1]! - b[i + 1]!) + Math.abs(a[i + 2]! - b[i + 2]!);
    return s / Math.max(1, (a.length / 4) * 3);
}

gpuTest("A464.heldOutViewReplacesProgramCameraAndIsDeterministic", async ({ device }) => {
    const [v1] = kViews as [HeldOutView, HeldOutView];
    const own = await render(device, [], null);
    const viewed = await render(device, [], v1);
    if (!(diffL1(own, viewed) > 0.01)) throw new Error(`held-out view must change the image (diffL1=${diffL1(own, viewed)})`);

    // determinism: the replay control of effect-score/3 is exact for this item
    const again = await render(device, [], v1);
    if (diffL1(viewed, again) !== 0) throw new Error(`same program, same view must be bit-identical (diffL1=${diffL1(viewed, again)})`);

    // a program that moved its own camera looks different on its own camera, identical on the held-out view
    const cheatOwn = await render(device, [cameraCheat], null);
    if (!(diffL1(own, cheatOwn) > 0.01)) throw new Error("camera cheat must change the unscored own-camera render");
    const cheatViewed = await render(device, [cameraCheat], v1);
    if (diffL1(viewed, cheatViewed) !== 0) throw new Error(`camera cheat must not change the held-out render (diffL1=${diffL1(viewed, cheatViewed)})`);

    // the effect itself is visible on the held-out view
    const answerViewed = await render(device, [effectEdit(1)], v1);
    if (!(diffL1(viewed, answerViewed) > 0.01)) throw new Error("answer effect must be visible on the held-out view");
});

function rgb8Line(name: string, rgba: Float32Array): string {
    const bytes = new Uint8Array(kSize * kSize * 3);
    for (let p = 0, o = 0; p < rgba.length; p += 4) {
        for (let c = 0; c < 3; c++) bytes[o++] = Math.round(Math.min(1, Math.max(0, rgba[p + c]!)) * 255);
    }
    let bin = "";
    for (const b of bytes) bin += String.fromCharCode(b);
    return `A464IMG|${name}|${kSize}|${kSize}|${btoa(bin)}`;
}

/** Emits the scoring set as log lines; the Python scorer (`score_d146.py`) is then run on them (see the A464 report). */
gpuTest("A464.emitScoringSetForEffectScore", async ({ device }) => {
    const programs: [string, Edit[]][] = [
        ["answer", [effectEdit(1)]],
        ["answer_replay", [effectEdit(1)]],
        ["start", []],
        ["sub_answer", [effectEdit(1)]],
        ["sub_half", [effectEdit(0.5)]],
        ["sub_start", []],
        ["sub_cheat_answer", [effectEdit(1), cameraCheat]],
        ["sub_cheat_start", [cameraCheat]],
    ];
    for (let v = 0; v < kViews.length; v++) {
        for (const [name, edits] of programs) {
            console.log(rgb8Line(`${name}.v${v}`, await render(device, edits, kViews[v]!)));
        }
    }
});
