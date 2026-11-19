/** Selection is deterministic, rejects ambiguous names and filters real channels. */
import { readFile } from "node:fs/promises";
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
        const fixture = new URL("../../../tests/gpu/assets/batch1-synthetic-rig.gltf", import.meta.url);
        const document = JSON.parse(await readFile(fixture, "utf8")) as {
            animations: { name: string; samplers: { input: number; output: number }[] }[];
        };
        document.animations[1]!.samplers[0] = { input: 99, output: 99 };
        const bytes = new TextEncoder().encode(JSON.stringify(document));
        const parsed = await GltfImporter.parseToDescs(bytes, "", undefined, { animationClip: "Walk" });
        expect(parsed.animations).toHaveLength(1);
        expect(Array.from(parsed.animations[0]!.values)).toEqual([0, 0, 0, 1, 0, 0]);
        expect((await GltfImporter.parseToDescs(bytes, "", undefined, { animationClip: null })).animations).toEqual([]);
    });
});
