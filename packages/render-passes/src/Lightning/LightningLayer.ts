/**
 * Seeded world-space lightning bolts, a flash signal and a depth layer.
 * LightningLight consumes the same flash signal to illuminate scene surfaces.
 * This pass has no simulation history; time and seed completely specify a frame.
 */
import {
    Buffer, ComputePass, MemoryType, Properties, RenderData, RenderPass,
    RenderPassReflection, ResourceBindFlags, registerRenderPass,
    type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import { addColorOutput, addTexInput, cameraData } from "../Stylize/StyleCommon.js";
import { lightningFlash } from "./FlashEnvelope.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
export { lightningFlash } from "./FlashEnvelope.js";

const kShaderFile = "RenderPasses/Lightning/LightningLayer.cs.slang";
// A short polyline resolves a visible bolt at 512 pixels without dense geometry.
const kTrunkSegments = 24;
const kBranchSegments = 10;
const kBranchCount = 3;
const kSegmentStride = 8;

/** Parameters defining one family of repeatable lightning events. */
export interface LightningParameters {
    start: number[];
    end: number[];
    colour: number[];
    seed: number;
    time: number;
    period: number;
    duration: number;
    offset: number;
    width: number;
    intensity: number;
    jaggedness: number;
}

const kDefaults: LightningParameters = {
    start: [0, 24, -18], end: [0, 0, -18], colour: [0.65, 0.78, 1],
    seed: 17, time: 0, period: 0.5, duration: 0.09, offset: 0,
    width: 0.04, intensity: 12, jaggedness: 0.07,
};

const kPassName = "LightningLayer";
/** Generous finite bound for positions, scales, times and offsets. */
const kLimit = 1e9;
/** lightningFlash() and lightningSegments() clamp the period and duration to these minima; lower values are rejected instead. */
const kMinPeriod = 0.1, kMinDuration = 0.01;

/** Deterministic integer hash used only to generate event geometry on the CPU. */
function hashUnit(value: number): number {
    let state = Math.imul(value >>> 0, 747796405) + 2891336453;
    state = Math.imul((state >>> ((state >>> 28) + 4)) ^ state, 277803737);
    return (((state >>> 22) ^ state) >>> 0) / 4294967296;
}

/** Build a trunk with short side branches; each segment has two float4 endpoints. */
export function lightningSegments(parameters: LightningParameters): Float32Array {
    const event = Math.floor((parameters.time - parameters.offset) / Math.max(parameters.period, 0.1));
    const seed = (parameters.seed + event * 1013) >>> 0;
    const length = Math.hypot(...parameters.start.map((value, axis) => value - parameters.end[axis]!));
    const amplitude = length * parameters.jaggedness;
    const point = (fraction: number, key: number): number[] => parameters.start.map((value, axis) =>
        value + (parameters.end[axis]! - value) * fraction
        + (axis === 1 ? 0 : (hashUnit(seed + key * 37 + axis) - 0.5) * amplitude * Math.sin(Math.PI * fraction)));
    const segments: number[] = [];
    const trunk: number[][] = [];
    for (let index = 0; index <= kTrunkSegments; index++) trunk.push(point(index / kTrunkSegments, index));
    for (let index = 0; index < kTrunkSegments; index++) segments.push(...trunk[index]!, 1, ...trunk[index + 1]!, 1);
    for (let branch = 0; branch < kBranchCount; branch++) {
        const origin = trunk[5 + branch * 5]!;
        const side = branch % 2 ? -1 : 1;
        let previous = origin;
        for (let index = 1; index <= kBranchSegments; index++) {
            const fraction = index / kBranchSegments;
            const next = [
                origin[0]! + side * length * 0.19 * fraction + (hashUnit(seed + branch * 71 + index) - 0.5) * amplitude * 0.45,
                origin[1]! - length * 0.22 * fraction,
                origin[2]! + length * 0.08 * fraction * (branch - 1),
            ];
            segments.push(...previous, 0.65, ...next, 0.65);
            previous = next;
        }
    }
    return new Float32Array(segments);
}

/** Render a world-space bolt into an additive colour/depth layer. */
export class LightningLayer extends RenderPass {
    private mParameters: LightningParameters;
    private mPass: ComputePass | null = null;
    private mSegments: Buffer | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mParameters = { ...kDefaults, start: [...kDefaults.start], end: [...kDefaults.end], colour: [...kDefaults.colour] };
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParameters;
        const next: LightningParameters = {
            start: reader.vector3("start", cur.start as Vector3, -kLimit, kLimit),
            end: reader.vector3("end", cur.end as Vector3, -kLimit, kLimit),
            colour: reader.vector3("colour", cur.colour as Vector3, 0, kLimit),
            seed: reader.number("seed", cur.seed, -4294967295, 4294967295),
            time: reader.number("time", cur.time, -kLimit, kLimit),
            period: reader.number("period", cur.period, kMinPeriod, kLimit),
            duration: reader.number("duration", cur.duration, kMinDuration, kLimit),
            offset: reader.number("offset", cur.offset, -kLimit, kLimit),
            width: reader.number("width", cur.width, 0, kLimit),
            intensity: reader.number("intensity", cur.intensity, 0, kLimit),
            jaggedness: reader.number("jaggedness", cur.jaggedness, 0, kLimit),
        };
        reader.rejectUnknown();
        this.mParameters = next;
    }

    override getProperties(): Properties {
        const p = this.mParameters;
        return new Properties({ ...p, start: [...p.start], end: [...p.end], colour: [...p.colour] });
    }

    /** Change sampling time without introducing cross-frame state. */
    setTime(time: number): void { this.mParameters.time = time; }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "posW", "Scene position for bolt occlusion");
        addColorOutput(reflection, "color", "Premultiplied HDR bolt emission", width, height);
        addColorOutput(reflection, "depth", "Bolt view depth", width, height);
        addColorOutput(reflection, "flash", "Shared scalar flash envelope", width, height);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error("LightningLayer requires a scene camera.");
        const colour = data.getTexture("color"), depth = data.getTexture("depth"), flash = data.getTexture("flash");
        const positions = data.getTexture("posW");
        if (!colour || !depth || !flash || !positions) return;
        const parameters = this.mParameters;
        const segments = lightningSegments(parameters);
        this.mSegments ??= new Buffer(this.device, {
            size: segments.byteLength, structSize: 16, memoryType: MemoryType.DeviceLocal,
            bindFlags: ResourceBindFlags.ShaderResource, name: "LightningLayer::segments",
        });
        this.mSegments.setBlob(segments);
        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        const camera = cameraData(this.scene);
        const constants: Record<string, unknown> = {
            gFrameDim: [colour.width, colour.height], gSegmentCount: segments.length / kSegmentStride,
            gFlash: lightningFlash(parameters.time, parameters.period, parameters.duration, parameters.offset),
            gWidth: parameters.width, gIntensity: parameters.intensity, gColour: parameters.colour,
            gCameraPosition: camera.pos, gCameraForward: camera.fwd,
            gProjection0: camera.viewProjRows[0], gProjection1: camera.viewProjRows[1],
            gProjection2: camera.viewProjRows[2], gProjection3: camera.viewProjRows[3],
            gPixelsAtUnitDepth: 0.5 * colour.height / Math.tan(camera.fovY / 2),
        };
        for (const [name, value] of Object.entries(constants)) root["CB"]![name] = value as never;
        root["gSegments"] = this.mSegments;
        root["gPosW"] = positions;
        root["gColor"] = colour;
        root["gDepth"] = depth;
        root["gFlashSignal"] = flash;
        this.mPass.execute(context, colour.width, colour.height);
    }
}

registerRenderPass("LightningLayer", (device, properties) => new LightningLayer(device, properties), {
    desc: "Seeded world-space branched lightning bolt, depth and shared flash envelope",
});
