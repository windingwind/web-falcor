/** CharacterStyleBindings: per-material character style records, selected by index, name or name fragment. */
import { describe, expect, it } from "vitest";
import { Properties } from "@web-falcor/falcor";
import {
    CharacterPart,
    CharacterStyleBindings,
    HairStrandAxis,
    MaterialMatch,
    kCharacterStyleRecordBytes,
    kDefaultMaterialStyle,
} from "../src/Stylize/CharacterStyleBindings.js";
import { PropertyReader } from "../src/Utils/PropertyReader.js";

// Material names as a VRoid export names them, plus scenery.
const kMaterialNames = ["Floor", "N00_000_00_Body_00_SKIN", "N00_000_00_Face_00_SKIN", "N00_000_Hair_00_HAIR", "N00_000_00_EyeIris_00_EYE"];

const kExample = {
    materials: [
        { material: "skin", match: "NameContains", part: "Body", outlineWidth: 1.5 },
        { material: "N00_000_00_Face_00_SKIN", part: "Face", outlineWidth: 0.5, head: 0 },
        {
            material: "hair",
            match: "NameContains",
            part: "Hair",
            hairStrandAxis: "Bitangent",
            hairShift: -0.2,
            outlineColor: [0.2, 0.1, 0.05],
        },
        { material: 4, part: "Eye", outlineWidth: 0 },
    ],
    heads: [{ node: 41, origin: [0, 0.08, 0.02], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "face_shadow.png" }],
};

describe("CharacterStyleBindings", () => {
    it("resolves one style per material; later bindings refine earlier ones and unselected materials keep the defaults", () => {
        const resolved = CharacterStyleBindings.fromValue(kExample).resolveNames(kMaterialNames);
        expect(resolved.materialCount).toBe(5);
        expect(resolved.styles[0]).toEqual(kDefaultMaterialStyle);
        expect(resolved.styles[1]).toMatchObject({ part: CharacterPart.Body, outlineWidth: 1.5, head: -1 });
        // "skin" also selected the face; the exact face binding comes later and wins.
        expect(resolved.styles[2]).toMatchObject({ part: CharacterPart.Face, outlineWidth: 0.5, head: 0 });
        expect(resolved.styles[3]).toMatchObject({ part: CharacterPart.Hair, hairStrandAxis: HairStrandAxis.Bitangent, hairShift: -0.2 });
        expect(resolved.styles[4]).toMatchObject({ part: CharacterPart.Eye, outlineWidth: 0 });
        expect(resolved.bound).toEqual([false, true, true, true, true]);
    });

    it("packs the records in the CharacterStyle.slang layout", () => {
        const { records } = CharacterStyleBindings.fromValue(kExample).resolveNames(kMaterialNames);
        const words = kCharacterStyleRecordBytes / 4;
        const floats = new Float32Array(records.buffer);
        expect(records.length).toBe(kMaterialNames.length * words);
        const hair = 3 * words;
        expect(records[hair + 0]).toBe(CharacterPart.Hair);
        expect(floats[hair + 1]).toBe(1);
        expect(records[hair + 2]).toBe(HairStrandAxis.Bitangent);
        expect(floats[hair + 3]).toBeCloseTo(-0.2, 7);
        expect([floats[hair + 4], floats[hair + 5], floats[hair + 6]].map((value) => Number(value!.toFixed(6)))).toEqual([0.2, 0.1, 0.05]);
        // No head is stored as 0xffffffff; the face points at head 0.
        expect(records[hair + 7]).toBe(0xffffffff);
        expect(records[2 * words + 7]).toBe(0);
    });

    it("round-trips through the property form", () => {
        const bindings = CharacterStyleBindings.fromValue(kExample);
        const again = CharacterStyleBindings.fromValue(bindings.toValue());
        expect(again.toValue()).toEqual(bindings.toValue());
        expect(again.headBindings[0]).toEqual({
            node: 41,
            origin: [0, 0.08, 0.02],
            forward: [0, 0, 1],
            up: [0, 1, 0],
            faceShadowMap: "face_shadow.png",
        });
        expect(again.materialBindings[3]!.match).toBe(MaterialMatch.Index);
    });

    it("rejects a selector that matches no material, so a misspelt name is not ignored", () => {
        const bindings = CharacterStyleBindings.fromValue({ materials: [{ material: "Hiar", match: "NameContains", part: "Hair" }] });
        expect(() => bindings.resolveNames(kMaterialNames)).toThrow(
            'CharacterStyleBindings: NameContains selector "Hiar" matches no material',
        );
    });

    it("rejects out-of-range styles and malformed heads with the entry that is wrong", () => {
        expect(() => CharacterStyleBindings.fromValue({ materials: [{ material: 0, outlineWidth: 12 }] })).toThrow(
            /material binding 0 outlineWidth must be .* \[0, 8\]/,
        );
        expect(() => CharacterStyleBindings.fromValue({ materials: [{ material: 0, part: "Tail" }] })).toThrow(
            /materials\[0\]\.part must be one of None, Body, Face, Hair, Eye/,
        );
        expect(() => CharacterStyleBindings.fromValue({ materials: [{ material: 0, head: 0 }] })).toThrow(
            /head must be -1 or a head binding index below 0/,
        );
        expect(() => CharacterStyleBindings.fromValue({ materials: [{ material: "a", colour: [1, 0, 0] }] })).toThrow(
            /unknown key 'colour'/,
        );
        expect(() => CharacterStyleBindings.fromValue({ heads: [{ node: 3, forward: [0, 0, 1], up: [0, 0.5, 0.5] }] })).toThrow(
            /unit vectors/,
        );
        expect(() => CharacterStyleBindings.fromValue({ heads: [{ node: 3, forward: [0, 0, 1], up: [0, 0, 1] }] })).toThrow(/orthogonal/);
        expect(() => CharacterStyleBindings.fromValue({ heads: [{ origin: [0, 0, 0] }] })).toThrow(/heads\[0\]\.node is required/);
    });

    it("is read atomically through PropertyReader.structured by the passes that use it", () => {
        const reader = new PropertyReader(
            "CharacterStyleMask",
            new Properties({ bindings: { materials: [{ material: 0, outlineWidth: -1 }] } }),
        );
        expect(() =>
            reader.structured("bindings", CharacterStyleBindings.kEmpty, (value) => CharacterStyleBindings.fromValue(value)),
        ).toThrow(/CharacterStyleMask: property 'bindings' is invalid: CharacterStyleBindings: material binding 0 outlineWidth/);
        expect(CharacterStyleBindings.kEmpty.isEmpty).toBe(true);
        expect(CharacterStyleBindings.kEmpty.resolveNames(["only"]).styles).toEqual([kDefaultMaterialStyle]);
    });
});
