/**
 * ParticleView: the camera data that the emitter-driven particle passes project with (ParticleView.slang is the GPU
 * mirror), and the CPU projection their tests use. Conventions follow ParticleLayer and DepthComposite: view depth is
 * the distance along the camera's forward axis (posW convention), pixel coordinates have y down and pixel (x, y) has
 * its centre at (x + 0.5, y + 0.5).
 */

import { type Scene, type ShaderVar } from "@web-falcor/falcor";
import { type Vector3 } from "../Utils/PropertyReader.js";

/** Camera data of one frame. */
export interface ParticleView {
    readonly cameraPosition: Vector3;
    /** Unit view direction; view depth = dot(x - cameraPosition, cameraForward). */
    readonly cameraForward: Vector3;
    /** Rows of the world-to-clip matrix (no jitter). */
    readonly viewProjectionRows: readonly (readonly number[])[];
    readonly width: number;
    readonly height: number;
    /** Focal length in pixels: 0.5 * height / tan(0.5 * fovY). */
    readonly focalPixels: number;
}

/** The view of the scene's active camera for a width x height frame (all zero without a scene; nothing is drawn then). */
export function particleView(scene: Scene | null, width: number, height: number): ParticleView {
    const camera = scene?.camera;
    if (!camera) {
        return {
            cameraPosition: [0, 0, 0],
            cameraForward: [0, 0, -1],
            viewProjectionRows: [0, 1, 2, 3].map(() => [0, 0, 0, 0]),
            width,
            height,
            focalPixels: 0,
        };
    }
    const viewProjection = camera.getData().viewProjMatNoJitter;
    const position = camera.getPosition();
    const target = camera.getTarget();
    const forward: Vector3 = [target.x - position.x, target.y - position.y, target.z - position.z];
    const forwardLength = Math.hypot(...forward);
    return {
        cameraPosition: [position.x, position.y, position.z],
        cameraForward: [forward[0] / forwardLength, forward[1] / forwardLength, forward[2] / forwardLength],
        viewProjectionRows: [0, 1, 2, 3].map((row) => [0, 1, 2, 3].map((column) => viewProjection.get(row, column))),
        width,
        height,
        focalPixels: (0.5 * height) / Math.tan(0.5 * camera.getFovY()),
    };
}

/** Fills a ParticleViewParams shader struct. */
export function bindParticleView(variable: ShaderVar, view: ParticleView, hasPosW: boolean): void {
    variable["frameDim"] = [view.width, view.height];
    variable["focalPixels"] = view.focalPixels;
    variable["hasPosW"] = hasPosW ? 1 : 0;
    variable["cameraPosition"] = [...view.cameraPosition];
    variable["cameraForward"] = [...view.cameraForward];
    variable["viewProjection0"] = [...view.viewProjectionRows[0]!];
    variable["viewProjection1"] = [...view.viewProjectionRows[1]!];
    variable["viewProjection2"] = [...view.viewProjectionRows[2]!];
    variable["viewProjection3"] = [...view.viewProjectionRows[3]!];
}

/** View depth of a world position. */
export function particleViewDepth(view: ParticleView, position: Vector3): number {
    return (
        (position[0] - view.cameraPosition[0]) * view.cameraForward[0] +
        (position[1] - view.cameraPosition[1]) * view.cameraForward[1] +
        (position[2] - view.cameraPosition[2]) * view.cameraForward[2]
    );
}

/** Pixel coordinates of a world position in front of the camera (y down). */
export function particleToPixel(view: ParticleView, position: Vector3): [number, number] {
    const clip = view.viewProjectionRows.map((row) => row[0]! * position[0] + row[1]! * position[1] + row[2]! * position[2] + row[3]!);
    return [((clip[0]! / clip[3]!) * 0.5 + 0.5) * view.width, (-(clip[1]! / clip[3]!) * 0.5 + 0.5) * view.height];
}
