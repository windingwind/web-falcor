/**
 * CharacterStyleMask: the per-pixel character style record follows the material of the visible surface.
 *  - parts, outline widths and colours, hair strand data and head indices match the bindings on every pixel whose
 *    object is known from posW (floor, box A, box B of the stylize test scene), and background stays 0;
 *  - name-fragment and exact-name selectors resolve against the scene's material names;
 *  - live binding changes take effect on the next frame and fresh graphs repeat bit for bit;
 *  - an invalid binding update throws and keeps the previous bindings.
 */

import { Properties, type Device, type Scene } from "@web-falcor/falcor";
import { CharacterPart, HairStrandAxis, type CharacterStyleMask } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, kSize, log, makeScene, objectClass, px, readAll, runGraph } from "./stylize-helpers.js";

// Material names as a character export would carry them; indices follow makeScene (floor, box A, box B).
const kMaterialNames = ["Stage_Floor", "N00_000_Hair_00_HAIR", "N00_000_00_Face_00_SKIN"];

const kBindings = {
    materials: [
        {
            material: "hair",
            match: "NameContains",
            part: "Hair",
            hairStrandAxis: "Bitangent",
            hairShift: 0.25,
            outlineWidth: 2,
            outlineColor: [0.3, 0.1, 0],
        },
        { material: "N00_000_00_Face_00_SKIN", part: "Face", outlineWidth: 0.5, outlineColor: [0.4, 0.2, 0.2], head: 0 },
    ],
    heads: [{ node: 0, origin: [0, 0, 0], forward: [0, 0, 1], up: [0, 1, 0] }],
};

/** Expected style, hair and outline-colour texels of each object class (floor, box A, box B). */
const kExpected: Record<number, { style: number[]; hair: number[]; outlineColor: number[] }> = {
    0: { style: [CharacterPart.None, 1, 0, 1], hair: [0, 0, 0, 0], outlineColor: [0, 0, 0, 1] },
    1: { style: [CharacterPart.Hair, 2, 0, 1], hair: [HairStrandAxis.Bitangent, 0.25, 0, 1], outlineColor: [0.3, 0.1, 0, 1] },
    2: { style: [CharacterPart.Face, 0.5, 1, 1], hair: [0, 0, 0, 0], outlineColor: [0.4, 0.2, 0.2, 1] },
};

const kEdges: [string, string][] = [["G.vbuffer", "M.vbuffer"]];
const kOutputs = ["M.style", "M.hair", "M.outlineColor", "G.posW"];

function namedScene(device: Device): Scene {
    const scene = makeScene(device);
    scene.materials.forEach((material, index) => (material.name = kMaterialNames[index]));
    return scene;
}

/** Pixels whose texels differ from the expectation of their object class (float32-rounded), and the pixels checked. */
function countMismatches(style: Float32Array, hair: Float32Array, outlineColor: Float32Array, posW: Float32Array, expected = kExpected) {
    const f32 = (value: number) => Math.fround(value);
    let mismatches = 0;
    let checked = 0;
    let background = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        const [x, y, z, w] = px(posW, i);
        if (w === 0) {
            const zero = [style, hair, outlineColor].every((buffer) => px(buffer, i).every((value) => value === 0));
            if (!zero) mismatches++;
            background++;
            continue;
        }
        const objectId = objectClass(x, y, z);
        const want = expected[objectId];
        if (!want) continue;
        checked++;
        const same = (buffer: Float32Array, values: number[]) => px(buffer, i).every((value, channel) => value === f32(values[channel]!));
        if (!same(style, want.style) || !same(hair, want.hair) || !same(outlineColor, want.outlineColor)) mismatches++;
    }
    return { mismatches, checked, background };
}

gpuTest("CharacterStyleMask.partsFollowMaterials", async ({ device }) => {
    const scene = namedScene(device);
    const graph = await runGraph(device, scene, [["CharacterStyleMask", "M", { bindings: kBindings }]], kEdges, kOutputs);
    const [style, hair, outlineColor, posW] = await readAll(device, graph, kOutputs);
    const result = countMismatches(style!, hair!, outlineColor!, posW!);
    log(`checked ${result.checked} object pixels, ${result.background} background pixels, ${result.mismatches} mismatches`);
    expectEq(result.checked > kSize * kSize * 0.3, true, "most pixels belong to a known object");
    expectEq(result.mismatches, 0, "every pixel carries its material's record");
});

gpuTest("CharacterStyleMask.liveUpdateAndRepeat", async ({ device }) => {
    const scene = namedScene(device);
    const first = await runGraph(device, scene, [["CharacterStyleMask", "M", { bindings: kBindings }]], kEdges, kOutputs);
    const [styleA] = await readAll(device, first, ["M.style"]);
    const second = await runGraph(device, scene, [["CharacterStyleMask", "M", { bindings: kBindings }]], kEdges, kOutputs);
    const [styleB] = await readAll(device, second, ["M.style"]);
    expectEq(bitwiseEqual(styleA!, styleB!), true, "fresh graphs repeat bit for bit");

    // Swap roles: box A becomes the face, box B loses its binding.
    const pass = second.getPass("M") as CharacterStyleMask;
    pass.setProperties(new Properties({ bindings: { materials: [{ material: 1, part: "Face", outlineWidth: 0 }] } }));
    second.execute(device.renderContext);
    const [style, hair, outlineColor, posW] = await readAll(device, second, kOutputs);
    const swapped = {
        0: kExpected[0]!,
        1: { style: [CharacterPart.Face, 0, 0, 1], hair: [0, 0, 0, 0], outlineColor: [0, 0, 0, 1] },
        2: kExpected[0]!,
    };
    const result = countMismatches(style!, hair!, outlineColor!, posW!, swapped);
    expectEq(result.mismatches, 0, "a live binding change applies on the next frame");
});

gpuTest("CharacterStyleMask.invalidUpdateKeepsBindings", async ({ device }) => {
    const scene = namedScene(device);
    const graph = await runGraph(device, scene, [["CharacterStyleMask", "M", { bindings: kBindings }]], kEdges, kOutputs);
    const pass = graph.getPass("M") as CharacterStyleMask;
    const before = JSON.stringify(pass.getProperties().toJSON());
    let message = "";
    try {
        pass.setProperties(new Properties({ bindings: { materials: [{ material: 1, part: "Face", outlineWidth: 9 }] } }));
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(/property 'bindings' is invalid/.test(message), true, `invalid update throws (${message})`);
    expectEq(JSON.stringify(pass.getProperties().toJSON()), before, "previous bindings kept");
    graph.execute(device.renderContext);
    const [style, hair, outlineColor, posW] = await readAll(device, graph, kOutputs);
    expectEq(countMismatches(style!, hair!, outlineColor!, posW!).mismatches, 0, "output still follows the previous bindings");

    // A selector that matches no scene material fails at execution with a clear message, before anything is written.
    pass.setProperties(new Properties({ bindings: { materials: [{ material: "Cape", part: "Body" }] } }));
    let resolveMessage = "";
    try {
        graph.execute(device.renderContext);
    } catch (error) {
        resolveMessage = (error as Error).message;
    }
    expectEq(/Name selector "Cape" matches no material/.test(resolveMessage), true, `unmatched selector reported (${resolveMessage})`);
});
