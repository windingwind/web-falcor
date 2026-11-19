/** Placement is an animation parent, not a one-time edit lost at the next pose. */
import { describe, expect, it } from "vitest";
import { applyImportPlacement, validateImportPlacement, type ImportPlacementTargets } from "../src/Scene/Importer/SceneImportPlacement.js";
import { evaluateGlobals } from "../src/Scene/Animation/SceneAnimation.js";
import { float3 } from "../src/Utils/Math/Vector.js";
import { float4x4, matrixFromTranslation } from "../src/Utils/Math/Matrix.js";
import { quatf } from "../src/Utils/Math/Quaternion.js";
import { LightType } from "../src/Scene/SceneData.js";

describe("import placement", () => {
    it("keeps previous imports and composes later animation under the new root", () => {
        const node = { parent: -1, t: new float3(1, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1) };
        const targets: ImportPlacementTargets = { nodes: [node, { ...node }], meshes: [], lights: [], cameras: [] };
        const placement = matrixFromTranslation(new float3(5, 0, 0));
        applyImportPlacement(targets, { nodeStart: 1, meshStart: 0, lightStart: 0, cameraStart: 0 }, placement);
        placement.set(0, 3, 99);
        const globals = evaluateGlobals(
            {
                nodes: targets.nodes,
                channels: [
                    {
                        nodeID: 1,
                        path: "translation",
                        interp: "LINEAR",
                        times: new Float32Array([0, 1]),
                        values: new Float32Array([1, 0, 0, 3, 0, 0]),
                    },
                ],
                start: 0,
                duration: 1,
            },
            0.5,
        );
        expect(globals[0]!.get(0, 3)).toBe(1);
        expect(globals[1]!.get(0, 3)).toBe(7);
        expect(targets.nodes[0]!.parent).toBe(-1);
        expect(targets.nodes[1]!.parent).toBe(2);
    });
    it("transforms bind-pose meshes, cameras and analytic lights together", () => {
        const targets: ImportPlacementTargets = {
            nodes: [],
            meshes: [{ materialID: 0, vertices: [], indices: new Uint32Array() }],
            lights: [{ type: LightType.Point, posW: new float3(0, 0, 0), intensity: new float3(1, 1, 1) }],
            cameras: [
                {
                    name: "Camera",
                    pose: { position: new float3(0, 0, 5), target: new float3(0, 0, 0), up: new float3(0, 1, 0), focalLength: 35 },
                },
            ],
        };
        applyImportPlacement(
            targets,
            { nodeStart: 0, meshStart: 0, lightStart: 0, cameraStart: 0 },
            matrixFromTranslation(new float3(2, 3, 4)),
        );
        expect(targets.meshes[0]!.transform!.get(0, 3)).toBe(2);
        expect(targets.lights[0]!.posW).toEqual(new float3(2, 3, 4));
        expect(targets.cameras[0]!.pose.position).toEqual(new float3(2, 3, 9));
        expect(targets.cameras[0]!.pose.focalLength).toBe(35);
    });
    it("rejects singular and perspective transforms", () => {
        expect(() => validateImportPlacement(float4x4.zeros())).toThrow("affine");
        const perspective = float4x4.identity();
        perspective.set(3, 2, 1);
        expect(() => validateImportPlacement(perspective)).toThrow("affine");
    });
});
