/**
 * Places one imported triangle scene under an exact affine parent. The parent
 * remains in the animation graph, so later animation/skinning retains placement.
 */
import { float3, normalize3 } from "../../Utils/Math/Vector.js";
import { determinant, float4x4, mulMat, transformPoint, transformVector } from "../../Utils/Math/Matrix.js";
import { quatf } from "../../Utils/Math/Quaternion.js";
import type { SceneMeshDesc } from "../Scene.js";
import type { AnalyticLight } from "../SceneData.js";
import type { SceneNode } from "../Animation/SceneAnimation.js";
import type { ImportedCamera } from "./FbxImporter.js";

/** Append-only descriptor collections used by SceneBuilder during resolve(). */
export interface ImportPlacementTargets {
    readonly nodes: SceneNode[];
    readonly meshes: SceneMeshDesc[];
    readonly lights: AnalyticLight[];
    readonly cameras: ImportedCamera[];
}

/** Collection lengths immediately before this import was parsed. */
export interface ImportPlacementRange {
    readonly nodeStart: number;
    readonly meshStart: number;
    readonly lightStart: number;
    readonly cameraStart: number;
}

/** Reject singular/perspective matrices before recording or mutating an import. */
export function validateImportPlacement(matrix: float4x4): void {
    const matrixDeterminant = determinant(matrix);
    if (
        !Array.from(matrix.data).every(Number.isFinite) ||
        matrix.get(3, 0) !== 0 ||
        matrix.get(3, 1) !== 0 ||
        matrix.get(3, 2) !== 0 ||
        matrix.get(3, 3) !== 1 ||
        !Number.isFinite(matrixDeterminant) ||
        matrixDeterminant === 0
    ) {
        throw new Error("SceneBuilder.importScene transform must be a finite invertible affine matrix");
    }
}

/**
 * Preserve source node indices and bone bindings by appending the new parent.
 * Previously imported assets are untouched. Bind-pose mesh/camera/light data and
 * animated node globals receive the same transform, with no vertex rebaking.
 */
export function applyImportPlacement(targets: ImportPlacementTargets, range: ImportPlacementRange, matrix: float4x4): void {
    validateImportPlacement(matrix);
    const rootID = targets.nodes.length;
    for (let index = range.nodeStart; index < rootID; index++) {
        const node = targets.nodes[index]!;
        if (node.parent < 0) targets.nodes[index] = { ...node, parent: rootID };
    }
    targets.nodes.push({ parent: -1, t: new float3(0, 0, 0), r: new quatf(0, 0, 0, 1), s: new float3(1, 1, 1), matrix: matrix.clone() });
    for (let index = range.meshStart; index < targets.meshes.length; index++) {
        const mesh = targets.meshes[index]!;
        targets.meshes[index] = { ...mesh, transform: mulMat(matrix, mesh.transform ?? float4x4.identity()) };
    }
    for (let index = range.lightStart; index < targets.lights.length; index++) {
        const light = targets.lights[index]!;
        targets.lights[index] = {
            ...light,
            posW: light.posW ? transformPoint(matrix, light.posW) : undefined,
            dirW: light.dirW ? normalize3(transformVector(matrix, light.dirW)) : undefined,
            transMat: light.transMat ? mulMat(matrix, light.transMat) : undefined,
        };
    }
    for (let index = range.cameraStart; index < targets.cameras.length; index++) {
        const camera = targets.cameras[index]!;
        const pose = camera.pose;
        const position = transformPoint(matrix, pose.position);
        const target = transformPoint(matrix, pose.target);
        const oldDistance = Math.hypot(pose.target.x - pose.position.x, pose.target.y - pose.position.y, pose.target.z - pose.position.z);
        const scale = Math.hypot(target.x - position.x, target.y - position.y, target.z - position.z) / oldDistance;
        targets.cameras[index] = {
            ...camera,
            pose: {
                ...pose,
                position,
                target,
                up: normalize3(transformVector(matrix, pose.up)),
                depthRange: pose.depthRange ? [pose.depthRange[0] * scale, pose.depthRange[1] * scale] : undefined,
                focalDistance: pose.focalDistance !== undefined ? pose.focalDistance * scale : undefined,
                apertureRadius: pose.apertureRadius !== undefined ? pose.apertureRadius * scale : undefined,
            },
        };
    }
}
