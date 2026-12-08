/** Selection is deterministic, rejects ambiguous names, filters real channels, and matches Blender default clip selection (A439). */
import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";
import { selectGltfAnimationIndices } from "../src/Scene/Importer/GltfAnimationSelection.js";
import { GltfImporter } from "../src/Scene/Importer/GltfImporter.js";

describe("glTF animation selection", () => {
    it("selects first non-conflicting clip by default (Blender parity) and supports explicit index/name/null", () => {
        const clips = [{ name: "Idle" }, { name: "Run" }];
        expect(selectGltfAnimationIndices([], undefined)).toEqual([]);
        expect(selectGltfAnimationIndices(clips, undefined)).toEqual([0]);
        expect(selectGltfAnimationIndices(clips, null)).toEqual([]);
        expect(selectGltfAnimationIndices(clips, 1)).toEqual([1]);
        expect(selectGltfAnimationIndices(clips, "Run")).toEqual([1]);
    });

    it("skips overlapping clips while keeping disjoint per-object clips when animationClip is omitted (A439)", () => {
        const overlapping = [
            { name: "Fly", channels: [{ target: { node: 10, path: "rotation" } }] },
            { name: "Walk", channels: [{ target: { node: 10, path: "rotation" } }] },
            { name: "Idle Sit", channels: [{ target: { node: 10, path: "rotation" } }, { target: { node: 11, path: "translation" } }] },
        ];
        expect(selectGltfAnimationIndices(overlapping, undefined)).toEqual([0]);

        const disjoint = [
            { name: "FanSpin", channels: [{ target: { node: 1, path: "rotation" } }] },
            { name: "DoorSlide", channels: [{ target: { node: 2, path: "translation" } }] },
            { name: "FanSpinAlt", channels: [{ target: { node: 1, path: "rotation" } }] },
        ];
        expect(selectGltfAnimationIndices(disjoint, undefined)).toEqual([0, 1]);
    });

    it("rejects invalid indices and duplicate names", () => {
        expect(() => selectGltfAnimationIndices([], 0)).toThrow("outside");
        expect(() => selectGltfAnimationIndices([{}], -1)).toThrow("outside");
        expect(() => selectGltfAnimationIndices([{ name: "Run" }, { name: "Run" }], "Run")).toThrow("exactly one");
    });

    it("parses only the selected animation's sampler data and defaults overlapping rigs to clip 0", async () => {
        const fixture = new URL("../../../tests/gpu/assets/batch1-synthetic-rig.gltf", import.meta.url);
        const rawBytes = new Uint8Array(await readFile(fixture));
        // Default (animationClip omitted) must pick clip 0 ('Walk') and NOT merge conflicting clip 1 ('Jump').
        const defaultParsed = await GltfImporter.parseToDescs(rawBytes, "", undefined);
        expect(defaultParsed.animations).toHaveLength(1);
        expect(Array.from(defaultParsed.animations[0]!.values)).toEqual([0, 0, 0, 1, 0, 0]);

        const document = JSON.parse(new TextDecoder().decode(rawBytes)) as {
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
