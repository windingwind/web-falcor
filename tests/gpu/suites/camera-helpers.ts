/**
 * Synthetic layered frames for the camera pass tests (aperture-bokeh, spatial-focus-field): a pinhole camera at the
 * origin looking down -z and, per pixel, a colour and a view depth, uploaded as the passes' color and posW inputs
 * (posW = depth * (tangent x, tangent y, -1), so the passes measure exactly the painted depth).
 */
import { float3, type Device, type Scene } from "@web-falcor/falcor";
import { saveArtifact } from "../harness/registry.js";
import { makeScene, srgbEnc, type V3 } from "./stylize-helpers.js";

/** Focal distance of every test lens. */
export const kFocalDistance = 4;

/** One pixel of a synthetic frame. */
export interface Sample {
    readonly color: V3;
    readonly depth: number;
    readonly alpha?: number;
}

export type Painter = (x: number, y: number) => Sample;

/** Colour and position inputs of a frame (RGBA32Float data). */
export interface Frame {
    readonly width: number;
    readonly height: number;
    readonly color: Float32Array;
    readonly position: Float32Array;
}

export function pixelIndex(x: number, y: number, width: number): number {
    return y * width + x;
}

/** View depth whose thin-lens CoC is `coc` pixels (negative: in front of the focal plane) for a lens of `cocScale`. */
export function depthForCoc(coc: number, cocScale: number, focalDistance = kFocalDistance): number {
    return 1 / (1 / focalDistance - coc / cocScale);
}

/** A scene used only for its camera, posed at the origin looking down -z. */
export function cameraScene(device: Device, width: number, height: number): Scene {
    const scene = makeScene(device);
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -1));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(width / height);
    return scene;
}

/** Paints a frame through the camera of `scene`; `painter` is called once per pixel. */
export function paintFrame(scene: Scene, painter: Painter, width: number, height: number): Frame {
    const tanHalfY = Math.tan(0.5 * scene.camera.getFovY());
    const tanHalfX = tanHalfY * (width / height);
    const color = new Float32Array(width * height * 4);
    const position = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const sample = painter(x, y);
            const tangentX = ((2 * (x + 0.5)) / width - 1) * tanHalfX;
            const tangentY = (1 - (2 * (y + 0.5)) / height) * tanHalfY;
            const index = pixelIndex(x, y, width) * 4;
            color.set([...sample.color, sample.alpha ?? 1], index);
            position.set([sample.depth * tangentX, sample.depth * tangentY, -sample.depth, 1], index);
        }
    }
    return { width, height, color, position };
}

/**
 * Thin-lens properties (shared by ApertureBokeh and SpatialFocusField) with focal distance kFocalDistance and a CoC
 * scale of `cocScale` pixels per dioptre with the scene camera's field of view: coc(z) = cocScale * (1 / kFocalDistance - 1 / z).
 */
export function lensProperties(scene: Scene, cocScale: number, height: number): Record<string, number | boolean> {
    const apertureRadius = (cocScale * 2 * Math.tan(0.5 * scene.camera.getFovY())) / height;
    return { useCamera: false, apertureRadius, focalDistance: kFocalDistance };
}

/** Number of pixels whose rgb is not bitwise equal in the two buffers. */
export function changedPixels(actual: Float32Array, expected: Float32Array): number {
    let count = 0;
    for (let pixel = 0; pixel < actual.length / 4; pixel++) {
        for (let channel = 0; channel < 3; channel++) {
            if (actual[pixel * 4 + channel] !== expected[pixel * 4 + channel]) {
                count++;
                break;
            }
        }
    }
    return count;
}

/** Saves an HDR buffer as a PNG, tone mapped with x / (1 + x) and sRGB encoded. */
export async function saveToneMapped(name: string, buffer: Float32Array, width: number, height: number): Promise<void> {
    const bytes = new Uint8Array(width * height * 4);
    for (let index = 0; index < bytes.length; index++) {
        const value = buffer[index]!;
        bytes[index] = index % 4 === 3 ? 255 : Math.round(255 * srgbEnc(value / (1 + value)));
    }
    await saveArtifact(name, bytes, width, height, false);
}

export function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}
