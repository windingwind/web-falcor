/**
 * Scene.getObjectMaterials() / deriveObjectMaterials (A98):
 * Object-to-material mapping is derived directly from Scene's node graph and mesh descriptors
 * rather than re-parsing glTF bytes out of band.
 */

import { describe, expect, it } from "vitest";
import { deriveObjectMaterials } from "../src/Scene/Scene.js";

describe("deriveObjectMaterials", () => {
    it("maps named nodes to sorted unique material IDs and counts all mesh-node users", () => {
        const nodes = [
            { name: "Left" },
            { name: "Right" },
            { name: "Twin" },
            {}, // unnamed mesh node sharing material 1
            { name: "EmptyNode" }, // named node with no meshes
        ];
        const meshes = [
            { nodeID: 0, materialID: 0 },
            { nodeID: 1, materialID: 1 },
            { nodeID: 2, materialID: 3 },
            { nodeID: 2, materialID: 2 },
            { nodeID: 2, materialID: 3 }, // duplicate primitive material on same node counts once
            { nodeID: 3, materialID: 1 },
        ];

        const result = deriveObjectMaterials(nodes, meshes);
        expect([...result.objects.entries()]).toEqual([
            ["Left", [0]],
            ["Right", [1]],
            ["Twin", [2, 3]],
        ]);
        expect(result.users.get(0)).toBe(1);
        expect(result.users.get(1)).toBe(2); // Right + unnamed node 3 -> shared
        expect(result.users.get(2)).toBe(1);
        expect(result.users.get(3)).toBe(1);
    });

    it("merges duplicate node names and counts nodeless meshes as material users", () => {
        const nodes = [{ name: "Pillar" }, { name: "Pillar" }];
        const meshes = [
            { nodeID: 0, materialID: 2 },
            { nodeID: 1, materialID: 0 },
            { materialID: 2 }, // nodeless mesh (e.g. non-glTF / synthetic)
        ];

        const result = deriveObjectMaterials(nodes, meshes);
        expect([...result.objects.entries()]).toEqual([["Pillar", [0, 2]]]);
        expect(result.users.get(0)).toBe(1);
        expect(result.users.get(2)).toBe(2);
    });
});
