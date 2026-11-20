/**
 * Synthetic frames for the world-anchored distortion tests (world-heat-haze, world-shockwave): a scene used only for
 * its camera, the pixel-centre rays of that camera (the same U/V/W formula as WorldDistortion.slang), and per pixel a
 * colour and a visible distance along the ray, uploaded as the passes' color and posW inputs. A one-pass graph runs a
 * distortion pass on such a frame and reads back dst, offset and deflection.
 */
import {
    Properties,
    RenderGraph,
    type RenderPass,
    ResourceBindFlags,
    ResourceFormat,
    float3,
    type Device,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import type { WorldVector3 } from "@web-falcor/render-passes";
import { saveArtifact } from "../harness/registry.js";
import { makeScene, read, srgbEnc } from "./stylize-helpers.js";

/** Odd frame sizes give an exact centre pixel whose ray is the camera's forward axis. */
export const kFrameWidth = 129;
export const kFrameHeight = 97;

/** A camera pose (the up vector is +y). */
export interface CameraPose {
    readonly position: WorldVector3;
    readonly target: WorldVector3;
}

/** One pixel-centre camera ray. */
export interface CameraRay {
    readonly origin: WorldVector3;
    readonly direction: WorldVector3;
}

/** One pixel of a synthetic frame: its colour and the distance to the visible surface (null = sky). */
export interface Sample {
    readonly color: WorldVector3;
    readonly distance: number | null;
    readonly alpha?: number;
}

/** Colour and position inputs of a frame (RGBA32Float data). */
export interface Frame {
    readonly width: number;
    readonly height: number;
    readonly color: Float32Array;
    readonly position: Float32Array;
    /** Visible distance per pixel as painted (Infinity for sky), in double precision. */
    readonly distance: Float64Array;
}

/** Readbacks of one distortion render. */
export interface DistortionOutputs {
    /** RGBA per pixel. */
    readonly destination: Float32Array;
    /** Two floats (x, y) per pixel: the output is RG32Float. */
    readonly offset: Float32Array;
    /** RGBA per pixel. */
    readonly deflection: Float32Array;
}

export function pixelIndex(x: number, y: number, width = kFrameWidth): number {
    return y * width + x;
}

/** A scene used only for its camera, posed at `pose`. */
export function poseScene(device: Device, pose: CameraPose, width = kFrameWidth, height = kFrameHeight): Scene {
    const scene = makeScene(device);
    setCameraPose(scene, pose, width, height);
    return scene;
}

export function setCameraPose(scene: Scene, pose: CameraPose, width = kFrameWidth, height = kFrameHeight): void {
    scene.camera.setPosition(new float3(...pose.position));
    scene.camera.setTarget(new float3(...pose.target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(width / height);
}

/** The pixel-centre ray of pixel (x, y), as pixelRayDirection in WorldDistortion.slang computes it. */
export function cameraRay(scene: Scene, x: number, y: number, width = kFrameWidth, height = kFrameHeight): CameraRay {
    const data = scene.camera.getData();
    const ndcX = (2 * (x + 0.5)) / width - 1;
    const ndcY = 1 - (2 * (y + 0.5)) / height;
    const direction: WorldVector3 = [
        ndcX * data.cameraU.x + ndcY * data.cameraV.x + data.cameraW.x,
        ndcX * data.cameraU.y + ndcY * data.cameraV.y + data.cameraW.y,
        ndcX * data.cameraU.z + ndcY * data.cameraV.z + data.cameraW.z,
    ];
    const length = Math.hypot(...direction);
    return {
        origin: [data.posW.x, data.posW.y, data.posW.z],
        direction: [direction[0] / length, direction[1] / length, direction[2] / length],
    };
}

/** Pixels per radian at the frame centre, as bindDistortionView computes it. */
export function focalPixels(scene: Scene, height = kFrameHeight): number {
    const data = scene.camera.getData();
    const w = Math.hypot(data.cameraW.x, data.cameraW.y, data.cameraW.z);
    const v = Math.hypot(data.cameraV.x, data.cameraV.y, data.cameraV.z);
    return (0.5 * height * w) / v;
}

/** Paints a frame through the camera of `scene`; `painter` is called once per pixel with its ray. */
export function paintFrame(
    scene: Scene,
    painter: (ray: CameraRay, x: number, y: number) => Sample,
    width = kFrameWidth,
    height = kFrameHeight,
): Frame {
    const color = new Float32Array(width * height * 4);
    const position = new Float32Array(width * height * 4);
    const distance = new Float64Array(width * height);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const ray = cameraRay(scene, x, y, width, height);
            const sample = painter(ray, x, y);
            const index = pixelIndex(x, y, width);
            color.set([...sample.color, sample.alpha ?? 1], index * 4);
            if (sample.distance === null) {
                distance[index] = Infinity;
                continue;
            }
            distance[index] = sample.distance;
            const point = ray.direction.map((component, axis) => ray.origin[axis]! + sample.distance! * component);
            position.set([...point, 1], index * 4);
        }
    }
    return { width, height, color, position, distance };
}

/** Distance along a ray to the plane {p : p[axis] = level}, or null when the plane is behind or parallel. */
export function planeDistance(ray: CameraRay, axis: number, level: number): number | null {
    const direction = ray.direction[axis]!;
    if (direction === 0) return null;
    const distance = (level - ray.origin[axis]!) / direction;
    return distance > 0 ? distance : null;
}

/** A colour that is linear in the pixel position, so a bilinear lookup at any position is exactly this formula. */
export function linearColor(x: number, y: number): WorldVector3 {
    return [0.1 + 0.005 * x, 0.2 + 0.006 * y, 0.6 - 0.002 * x];
}

/** A distortion pass under test in a one-pass graph whose inputs are uploaded per frame. */
export class DistortionFixture {
    readonly graph: RenderGraph;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        readonly pass: RenderPass,
        scene: Scene,
        width = kFrameWidth,
        height = kFrameHeight,
    ) {
        this.graph = new RenderGraph(mDevice, "WorldDistortionTest");
        this.graph.onResize(width, height);
        this.graph.addPass(pass, "D");
        for (const output of ["D.dst", "D.offset", "D.deflection"]) this.graph.markOutput(output);
        this.graph.setScene(scene);
    }

    setProperties(update: Record<string, unknown>): void {
        this.pass.setProperties(new Properties(update as never));
    }

    async render(frame: Frame): Promise<DistortionOutputs> {
        this.releaseInputs();
        this.mInputs = [frame.color, frame.position].map((data) => this.upload(frame, data));
        this.graph.setInput("D.color", this.mInputs[0]!);
        this.graph.setInput("D.posW", this.mInputs[1]!);
        this.graph.execute(this.mDevice.renderContext);
        return {
            destination: await read(this.mDevice, this.graph.getOutput("D.dst")!),
            offset: await read(this.mDevice, this.graph.getOutput("D.offset")!),
            deflection: await read(this.mDevice, this.graph.getOutput("D.deflection")!),
        };
    }

    dispose(): void {
        this.releaseInputs();
    }

    private upload(frame: Frame, data: Float32Array): Texture {
        return this.mDevice.createTexture2D(
            frame.width,
            frame.height,
            ResourceFormat.RGBA32Float,
            1,
            1,
            data,
            ResourceBindFlags.ShaderResource,
        );
    }

    private releaseInputs(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** True when pixel `index` has the same rgba bits in both buffers. */
export function samePixel(actual: Float32Array, expected: Float32Array, index: number): boolean {
    for (let channel = 0; channel < 4; channel++) {
        if (!Object.is(actual[index * 4 + channel], expected[index * 4 + channel])) return false;
    }
    return true;
}

/** Saves an HDR buffer as a PNG, tone mapped with x / (1 + x) and sRGB encoded. */
export async function saveToneMapped(name: string, buffer: Float32Array, width = kFrameWidth, height = kFrameHeight): Promise<void> {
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
