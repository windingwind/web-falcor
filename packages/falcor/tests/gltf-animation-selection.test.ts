/** Selection is deterministic, rejects ambiguous names and filters real channels. */
import { describe, expect, it } from "vitest";
import { selectGltfAnimationIndices } from "../src/Scene/Importer/GltfAnimationSelection.js";
import { GltfImporter } from "../src/Scene/Importer/GltfImporter.js";

describe("glTF animation selection", () => {
    it("selects an index or unique name, with explicit legacy and static modes", () => {
        const clips = [{ name: "Idle" }, { name: "Run" }];
        expect(selectGltfAnimationIndices(clips, undefined)).toEqual([0, 1]);
        expect(selectGltfAnimationIndices(clips, null)).toEqual([]);
        expect(selectGltfAnimationIndices(clips, 1)).toEqual([1]);
        expect(selectGltfAnimationIndices(clips, "Run")).toEqual([1]);
    });
    it("rejects invalid indices and duplicate names", () => {
        expect(() => selectGltfAnimationIndices([], 0)).toThrow("outside");
        expect(() => selectGltfAnimationIndices([{}], -1)).toThrow("outside");
        expect(() => selectGltfAnimationIndices([{ name: "Run" }, { name: "Run" }], "Run")).toThrow("exactly one");
    });
    it("parses only the selected animation's sampler data", async () => {
        const times = [0, 1];
        const values = [0, 0, 0, 2, 0, 0];
        const floats = new Float32Array([...times, ...values]);
        const encoded = btoa(String.fromCharCode(...new Uint8Array(floats.buffer)));
        const animation = {
            name: "Run",
            samplers: [{ input: 0, output: 1 }],
            channels: [{ sampler: 0, target: { node: 0, path: "translation" } }],
        };
        const document = {
            asset: { version: "2.0" },
            nodes: [{}],
            scenes: [{ nodes: [0] }],
            buffers: [{ uri: `data:application/octet-stream;base64,${encoded}`, byteLength: floats.byteLength }],
            bufferViews: [
                { buffer: 0, byteOffset: 0, byteLength: 8 },
                { buffer: 0, byteOffset: 8, byteLength: 24 },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 2, type: "SCALAR" },
                { bufferView: 1, componentType: 5126, count: 2, type: "VEC3" },
            ],
            animations: [{ ...animation, name: "BrokenUnselected", samplers: [{ input: 99, output: 99 }] }, animation],
        };
        const bytes = new TextEncoder().encode(JSON.stringify(document));
        const parsed = await GltfImporter.parseToDescs(bytes, "", undefined, { animationClip: "Run" });
        expect(parsed.animations).toHaveLength(1);
        expect(Array.from(parsed.animations[0]!.values)).toEqual(values);
        expect((await GltfImporter.parseToDescs(bytes, "", undefined, { animationClip: null })).animations).toEqual([]);
    });
});
