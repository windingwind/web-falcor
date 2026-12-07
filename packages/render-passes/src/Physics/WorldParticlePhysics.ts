/** Fixed-step GPU particles with a movable world-space box. Rendering consumes the shared particle-record output. */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";
import { kParticleRecordBytes } from "../Particles/ParticleEmitter.js";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import {
    FixedStepTimeline,
    physicsStepAtTime,
    validatePhysicsStep,
    type PhysicsStepPass,
} from "./FixedStepTimeline.js";
import { addPhysicsClockInput, resolvePhysicsStep } from "./PhysicsActions.js";

const kPassName = "WorldParticlePhysics";
const kShaderFile = "RenderPasses/Physics/WorldParticlePhysics.cs.slang";
const kDefaultStepSeconds = 1 / 60;
// This first solver replays from state zero. Bound a single clip's dispatch count until checkpoints are available.
const kMaximumClipStep = 3600;
const kMaximumParticleCount = 16384;
const kWorldBound = 10000;

interface Settings {
    readonly count: number;
    readonly seed: number;
    readonly stepSeconds: number;
    readonly origin: Vector3;
    readonly originJitter: Vector3;
    readonly velocity: Vector3;
    readonly velocityJitter: Vector3;
    readonly gravity: Vector3;
    readonly baffleCenter: Vector3;
    readonly baffleHalfExtent: Vector3;
    readonly radius: number;
    readonly restitution: number;
    readonly xpbdContact: boolean;
    readonly friction: number;
}

function readSettings(properties: Properties): Settings {
    const reader = new PropertyReader(kPassName, properties);
    const settings: Settings = {
        count: reader.integer("count", 4096, 1, kMaximumParticleCount),
        seed: reader.integer("seed", 0, 0, 0xffffffff),
        stepSeconds: reader.number("stepSeconds", kDefaultStepSeconds, 1 / 1000, 0.1),
        origin: reader.vector3("origin", [-2, 0.25, 0], -kWorldBound, kWorldBound),
        originJitter: reader.vector3("originJitter", [0.12, 0.35, 0.28], 0, kWorldBound),
        velocity: reader.vector3("velocity", [6, 1, 0], -1000, 1000),
        velocityJitter: reader.vector3("velocityJitter", [0.65, 0.35, 0.38], 0, 1000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -1000, 1000),
        baffleCenter: reader.vector3("baffleCenter", [0, 0.2, 0], -kWorldBound, kWorldBound),
        baffleHalfExtent: reader.vector3("baffleHalfExtent", [0.09, 0.85, 0.75], 0.001, kWorldBound),
        radius: reader.number("radius", 0.012, 0, 10),
        restitution: reader.number("restitution", 0.7, 0, 1),
        xpbdContact: reader.boolean("xpbdContact", false),
        friction: reader.number("friction", 0, 0, 1),
    };
    reader.rejectUnknown();
    if (settings.friction !== 0 && !settings.xpbdContact)
        throw new Error("WorldParticlePhysics: friction requires XPBD contact.");
    return settings;
}

function clipStep(step: number): number {
    validatePhysicsStep(step);
    if (step > kMaximumClipStep) throw new Error(`${kPassName}: step must be at most ${kMaximumClipStep}.`);
    return step;
}

/** ParticleRecord writer. The box is moved before the scheduled step; camera state is never read. */
export class WorldParticlePhysics extends RenderPass implements PhysicsStepPass {
    private mSettings: Settings;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mBaffleMoves = new Map<number, Vector3>();
    private mActiveCenter: Vector3;
    private mRequestedStep = 0;
    private mRecords: Buffer | null = null;
    private mInit: ComputePass | null = null;
    private mIntegrate: ComputePass | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSettings = readSettings(properties);
        this.mActiveCenter = this.mSettings.baffleCenter;
    }

    override getProperties(): Properties {
        const { xpbdContact, friction, ...legacy } = this.mSettings;
        return new Properties(structuredClone(xpbdContact ? { ...legacy, xpbdContact, friction } : legacy));
    }

    override setProperties(properties: Properties): void {
        const next = readSettings(new Properties({ ...this.getProperties().toJSON(), ...properties.toJSON() }));
        this.mSettings = next;
        this.mActiveCenter = next.baffleCenter;
        this.mRecords = null;
        this.mInit = null;
        this.mIntegrate = null;
        this.mTimeline.invalidate();
        this.requestRecompile();
    }

    /** Sample the last completed simulation step at the supplied scene time. */
    setTime(seconds: number): void {
        this.setPhysicsStep(physicsStepAtTime(seconds, this.mSettings.stepSeconds));
    }

    /** Choose the absolute simulation step to publish on the next graph execution. */
    get physicsStepSeconds(): number {
        return this.mSettings.stepSeconds;
    }

    setPhysicsStep(step: number): void {
        this.mRequestedStep = clipStep(step);
    }

    /** Schedule or replace an instantaneous box move; changing a past move makes the next sample replay from zero. */
    scheduleBaffleMove(step: number, center: unknown): void {
        clipStep(step);
        if (!Array.isArray(center)) throw new Error(`${kPassName}: baffle center must be a three-component array.`);
        const reader = new PropertyReader(kPassName, new Properties({ center }));
        const next = reader.vector3("center", this.mSettings.baffleCenter, -kWorldBound, kWorldBound);
        const previous = this.mBaffleMoves.get(step);
        if (previous?.every((value, index) => value === next[index])) return;
        this.mBaffleMoves.set(step, next);
        const completed = this.mTimeline.completedStep;
        if (completed !== null && step <= completed) this.mTimeline.invalidate();
    }

    /** Last published step and position of the collider, for the sequence driver. */
    temporalState(): { step: number | null; baffleCenter: number[] } {
        return { step: this.mTimeline.completedStep, baffleCenter: [...this.mActiveCenter] };
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addPhysicsClockInput(reflection);
        reflection
            .addOutput("records", "World-space ParticleRecord buffer")
            .rawBuffer(this.mSettings.count * kParticleRecordBytes)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const records = renderData.getBuffer("records");
        if (!records) return;
        if (records !== this.mRecords) {
            this.mRecords = records;
            this.mTimeline.invalidate();
        }
        const targetStep = resolvePhysicsStep(renderData, kPassName, this.mRequestedStep, this.mSettings.stepSeconds);
        this.mTimeline.advanceTo(
            targetStep,
            () => this.initialize(context, records),
            (step) => this.integrate(context, records, step),
        );
    }

    private initialize(context: RenderContext, records: Buffer): void {
        this.mActiveCenter = this.mBaffleMoves.get(0) ?? this.mSettings.baffleCenter;
        const pass = (this.mInit ??= ComputePass.create(this.device, { path: kShaderFile, csEntry: "initialize" }));
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        const settings = this.mSettings;
        constants["gCount"] = settings.count;
        constants["gSeed"] = settings.seed;
        constants["gOrigin"] = settings.origin;
        constants["gOriginJitter"] = settings.originJitter;
        constants["gVelocity"] = settings.velocity;
        constants["gVelocityJitter"] = settings.velocityJitter;
        root["gRecords"] = records;
        pass.execute(context, settings.count);
    }

    private integrate(context: RenderContext, records: Buffer, step: number): void {
        this.mActiveCenter = this.mBaffleMoves.get(step) ?? this.mActiveCenter;
        const settings = this.mSettings;
        const pass = (this.mIntegrate ??= ComputePass.create(this.device, {
            path: kShaderFile,
            csEntry: "integrate",
            ...(settings.xpbdContact && { defines: { XPBD_PARTICLE_CONTACT: 1 } }),
        }));
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        constants["gCount"] = settings.count;
        constants["gStepSeconds"] = settings.stepSeconds;
        constants["gGravity"] = settings.gravity;
        constants["gBaffleCenter"] = this.mActiveCenter;
        constants["gBaffleHalfExtent"] = settings.baffleHalfExtent;
        constants["gRadius"] = settings.radius;
        constants["gRestitution"] = settings.restitution;
        if (settings.xpbdContact) constants["gFriction"] = settings.friction;
        root["gRecords"] = records;
        pass.execute(context, settings.count);
    }
}

registerRenderPass(kPassName, (device, properties) => new WorldParticlePhysics(device, properties), {
    desc: "Fixed-step world-space particles with a movable collision box; outputs ParticleRecord data",
});
