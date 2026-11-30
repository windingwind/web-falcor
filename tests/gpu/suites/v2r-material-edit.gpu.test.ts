/**
 * The V2R name-based material edit (v2r/material-controls.ts setMaterial, v2r/material-objects.ts) on the GPU.
 * A glTF with two named side-by-side quads ("Left", "Right"), a two-material object ("Twin", out of view) and a lit
 * floor-less view from above. An edit addressed by object name changes only that object's pixels; reset restores the
 * load-time render bit for bit; the closed rejection codes come back for bad targets and factors.
 */
import { GltfImporter, RenderGraph, createPass, float3, type Device, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";
import { gltfObjectMaterials } from "../../../v2r/material-objects.js";
import {
    MaterialInputError, MaterialProgramError, applyMaterialPlan, listMaterialProgram, resolveMaterialProgram, listObjectMaterials, materialNames, rememberObjectMaterials, resetMaterials, setMaterial,
} from "../../../v2r/material-controls.js";

const kSize = 64;
const kDown = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // -90 degrees about X: a directional light's -Z aims down (-Y)

function quad(x0: number, x1: number, z0: number, z1: number): { pos: number[]; idx: number[] } {
    return { pos: [x0, 0, z0, x1, 0, z0, x1, 0, z1, x0, 0, z1], idx: [0, 2, 1, 0, 3, 2] };
}

/** Encodes the fixture as .gltf JSON with one base64 buffer. */
function buildFixture(): Uint8Array {
    const parts: Uint8Array[] = [];
    const views: Record<string, number>[] = [];
    const accessors: Record<string, unknown>[] = [];
    let length = 0;
    const add = (data: Float32Array | Uint32Array, type: string, extra: Record<string, unknown> = {}) => {
        const bytes = new Uint8Array(data.buffer.slice(0));
        views.push({ buffer: 0, byteOffset: length, byteLength: bytes.byteLength });
        parts.push(bytes);
        length += bytes.byteLength;
        accessors.push({ bufferView: views.length - 1, componentType: data instanceof Float32Array ? 5126 : 5125,
            count: data.length / (type === "VEC3" ? 3 : 1), type, ...extra });
        return accessors.length - 1;
    };
    const prim = (q: { pos: number[]; idx: number[] }, material: number) => {
        const pos = Float32Array.from(q.pos);
        const min = [0, 1, 2].map((c) => Math.min(pos[c]!, pos[c + 3]!, pos[c + 6]!, pos[c + 9]!));
        const max = [0, 1, 2].map((c) => Math.max(pos[c]!, pos[c + 3]!, pos[c + 6]!, pos[c + 9]!));
        return {
            attributes: { POSITION: add(pos, "VEC3", { min, max }), NORMAL: add(Float32Array.from([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), "VEC3") },
            indices: add(Uint32Array.from(q.idx), "SCALAR"), material,
        };
    };
    const meshes = [
        { primitives: [prim(quad(-2, -0.2, -1, 1), 0)] },
        { primitives: [prim(quad(0.2, 2, -1, 1), 1)] },
        { primitives: [prim(quad(-1, 0, 20, 21), 2), prim(quad(0, 1, 20, 21), 3)] },
    ];
    const buffer = new Uint8Array(length);
    let offset = 0;
    for (const part of parts) { buffer.set(part, offset); offset += part.byteLength; }
    let binary = "";
    for (const byte of buffer) binary += String.fromCharCode(byte);
    const pbr = (name: string, rgb: number[]) => ({ name, pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0, roughnessFactor: 0.8 } });
    const doc = {
        asset: { version: "2.0" },
        extensionsUsed: ["KHR_lights_punctual"],
        extensions: { KHR_lights_punctual: { lights: [{ type: "directional", color: [1, 1, 1], intensity: 3 }] } },
        scene: 0,
        scenes: [{ nodes: [0, 1, 2, 3] }],
        nodes: [
            { name: "Left", mesh: 0 }, { name: "Right", mesh: 1 }, { name: "Twin", mesh: 2 },
            { rotation: kDown, extensions: { KHR_lights_punctual: { light: 0 } } },
        ],
        meshes,
        materials: [pbr("MatL", [0.8, 0.8, 0.8]), pbr("MatR", [0.8, 0.8, 0.8]), pbr("TwinA", [0.5, 0.5, 0.5]), pbr("TwinB", [0.5, 0.5, 0.5])],
        accessors,
        bufferViews: views,
        buffers: [{ byteLength: length, uri: `data:application/octet-stream;base64,${btoa(binary)}` }],
    };
    return new TextEncoder().encode(JSON.stringify(doc));
}

async function loadScene(device: Device): Promise<Scene> {
    const bytes = buildFixture();
    const scene = await GltfImporter.importFromBytes(device, bytes);
    rememberObjectMaterials(scene, gltfObjectMaterials(bytes));
    scene.camera.setPosition(new float3(0, 5, 0.001));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    return scene;
}

async function render(device: Device, scene: Scene): Promise<Float32Array> {
    const graph = new RenderGraph(device, "V2RMaterialEdit");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: false, envBackground: false }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.viewW", "L.viewW");
    graph.markOutput("L.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("L.color")!);
}

/** Changed pixels in the left and right image halves (x < kSize/2, x >= kSize/2). */
function changedHalves(a: Float32Array, b: Float32Array): [number, number] {
    const out: [number, number] = [0, 0];
    for (let y = 0; y < kSize; y++) for (let x = 0; x < kSize; x++) {
        const i = (y * kSize + x) * 4;
        if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) out[x < kSize / 2 ? 0 : 1]++;
    }
    return out;
}

function near(a: readonly number[], b: readonly number[]): boolean {
    return a.length === b.length && a.every((v, i) => Math.abs(v - b[i]!) < 1e-6);
}

function code(fn: () => unknown): string {
    try { fn(); } catch (error) { if (error instanceof MaterialInputError) return error.code; throw error; }
    return "ok";
}

gpuTest("V2RMaterialEdit.objectMapFromGltf", async ({ device }) => {
    const scene = await loadScene(device);
    expectEq(JSON.stringify(materialNames(scene)), JSON.stringify(["MatL", "MatR", "TwinA", "TwinB"]), "material names in glTF order");
    const list = listObjectMaterials(scene);
    expectEq(JSON.stringify(list.map((o) => [o.object, o.materials.map((m) => m.name)])),
        JSON.stringify([["Left", ["MatL"]], ["Right", ["MatR"]], ["Twin", ["TwinA", "TwinB"]]]), "named objects and their materials");
    expectEq(list.every((o) => o.materials.every((m) => m.editable && !m.shared)), true, "all metal-rough, none shared");
});

gpuTest("V2RMaterialEdit.editChangesOnlyTheNamedObject", async ({ device }) => {
    const scene = await loadScene(device);
    const start = await render(device, scene);
    const result = setMaterial(scene, { object: "Left" }, { baseColor: [0.9, 0.2, 0.1] });
    expectEq(result.name, "MatL", "resolved material");
    expectEq(near(result.before.baseColor, [0.8, 0.8, 0.8]), true, "before factors");
    expectEq(near(result.after.baseColor, [0.9, 0.2, 0.1]), true, "after factors");
    const colour = await render(device, scene);
    const [left, right] = changedHalves(start, colour);
    expectEq(left > 0, true, "the Left quad changes");
    expectEq(right, 0, "the Right quad is untouched");
    // Roughness on top keeps the colour edit (merged, not replaced).
    const merged = setMaterial(scene, { object: "Left", material: "MatL" }, { roughness: 0.15 });
    expectEq(near(merged.after.baseColor, [0.9, 0.2, 0.1]), true, "the colour edit is kept");
    expectEq(near([merged.after.roughness], [0.15]), true, "roughness applied");
    resetMaterials(scene);
    expectEq(bitwiseEqual(start, await render(device, scene)), true, "reset restores the load-time render bit for bit");
});

gpuTest("V2RMaterialEdit.closedRejectionCodes", async ({ device }) => {
    const scene = await loadScene(device);
    expectEq(code(() => setMaterial(scene, { object: "Nope" }, { roughness: 0.5 })), "unknown_object", "unknown object");
    expectEq(code(() => setMaterial(scene, { object: "Left", material: "MatR" }, { roughness: 0.5 })), "unknown_material", "material not on the object");
    expectEq(code(() => setMaterial(scene, { object: "Twin" }, { roughness: 0.5 })), "ambiguous_material", "two materials, none named");
    try { setMaterial(scene, { object: "Twin" }, { roughness: 0.5 }); } catch (error) {
        expectEq(JSON.stringify((error as MaterialInputError).materials), JSON.stringify(["TwinA", "TwinB"]), "ambiguous lists the object's materials");
    }
    expectEq(code(() => setMaterial(scene, { object: "Left" }, { roughness: 1.5 })), "param_out_of_range", "roughness > 1");
    expectEq(code(() => setMaterial(scene, { object: "Left" }, { baseColor: [0.1, 0.2] as never })), "param_out_of_range", "rgb needs 3");
    expectEq(code(() => setMaterial(scene, { object: "Left" }, { emissive: 1 } as never)), "unsupported_param", "unknown factor");
    expectEq(code(() => setMaterial(scene, { object: "Left" }, {})), "unsupported_param", "no factor");
    expectEq(code(() => setMaterial(scene, { object: "Twin", material: "TwinB" }, { metallic: 1 })), "ok", "explicit material resolves");
    // A rejected call leaves the scene as it was.
    resetMaterials(scene);
    const start = await render(device, scene);
    code(() => setMaterial(scene, { object: "Left" }, { roughness: 0.2, metallic: 7 }));
    expectEq(bitwiseEqual(start, await render(device, scene)), true, "a rejected edit writes nothing");
});

gpuTest("V2RMaterialEdit.programOverlay", async ({ device }) => {
    const scene = await loadScene(device);
    const start = await render(device, scene);
    const program = [
        { op: "set_material", material_id: "material:1", patch: { baseColor: [0.1, 0.3, 0.9] } },
        { op: "set_material", material_id: "material:1", patch: { roughness: 0.15 } },
    ];
    // The read-only query resolves the program in order and writes nothing.
    const listed = listMaterialProgram(scene, program);
    expectEq(listed.length, 4, "one entry per scene material");
    expectEq(JSON.stringify(listed.map((m) => [m.id, m.name, m.objects])),
        JSON.stringify([["material:0", "MatL", ["Left"]], ["material:1", "MatR", ["Right"]], ["material:2", "TwinA", ["Twin"]], ["material:3", "TwinB", ["Twin"]]]), "ids, names, owners");
    expectEq(near(listed[1]!.baseColor, [0.1, 0.3, 0.9]) && near([listed[1]!.roughness], [0.15]), true, "both ops resolved in order");
    expectEq(bitwiseEqual(start, await render(device, scene)), true, "listing writes nothing");
    // A render with the program: only the Right quad changes.
    applyMaterialPlan(scene, resolveMaterialProgram(scene, program));
    const edited = await render(device, scene);
    const [left, right] = changedHalves(start, edited);
    expectEq(left, 0, "Left untouched");
    expectEq(right > 0, true, "Right changes");
    // The next render without a program is the load-time render again.
    applyMaterialPlan(scene, resolveMaterialProgram(scene, undefined));
    expectEq(bitwiseEqual(start, await render(device, scene)), true, "no program restores the imported factors");
    const rejected = (ops: unknown) => { try { resolveMaterialProgram(scene, ops); return false; } catch (e) { return e instanceof MaterialProgramError; } };
    expectEq(rejected([{ op: "set_material", material_id: "material:9", patch: { roughness: 0.5 } }]), true, "unknown id");
    expectEq(rejected([{ op: "set_material", material_id: "material:0", patch: { roughness: 2 } }]), true, "out of range");
    expectEq(rejected([{ op: "set_material", material_id: "material:0", patch: {} }]), true, "empty patch");
    expectEq(rejected([{ op: "set_light", material_id: "material:0", patch: { roughness: 0.5 } }]), true, "unknown op");
    expectEq(rejected({}), true, "not an array");
});
