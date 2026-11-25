import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    registerRenderPass,
    type Buffer,
    type Device,
    type PropertyValue,
    type RenderContext,
    type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { FixedStepTimeline, physicsStepAtTime, type PhysicsStepPass } from "./FixedStepTimeline.js";
import { boundedPhysicsStep, PhysicsActions, readAction } from "./PhysicsActions.js";

const kName = "RigidBodies";
const kMaxBodies = 32;
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
const kDefaultBody = { shape: "sphere", extent: [0.25, 0.25, 0.25], center: [0, 1, 0], velocity: [0, 0, 0], mass: 1 };

function readBody(value: unknown) {
    const { shape, ...fields } = readAction(value);
    if (shape !== "sphere" && shape !== "box") throw new Error("Each body needs a sphere or box shape.");
    const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
    const extent = reader.vector3("extent", [0.25, 0.25, 0.25], 0.005, 10);
    const center = reader.vector3("center", [0, 1, 0], -1000, 1000);
    const velocity = reader.vector3("velocity", [0, 0, 0], -100, 100);
    const mass = reader.number("mass", 1, 0, 1000);
    reader.rejectUnknown();
    if (shape === "sphere" && !extent.every((axis) => axis === extent[0]))
        throw new Error("A sphere needs equal extents.");
    if (mass !== 0 && mass < 0.01) throw new Error("A moving body must weigh at least 0.01 kg.");
    return { shape, extent, center, velocity, mass };
}

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const bodies = reader.structured("bodies", [readBody(kDefaultBody)], (values: unknown) => {
        if (!Array.isArray(values) || values.length < 1 || values.length > kMaxBodies)
            throw new Error("Provide 1 to 32 bodies.");
        return values.map(readBody);
    });
    const settings = {
        bodies,
        stepSeconds: reader.number("stepSeconds", 1 / 60, 0.001, 0.05),
        substeps: reader.integer("substeps", 4, 1, 12),
        iterations: reader.integer("iterations", 8, 1, 16),
        floor: reader.number("floor", 0, -1000, 1000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        restitution: reader.number("restitution", 0.25, 0, 1),
        friction: reader.number("friction", 0.35, 0, 1),
    };
    reader.rejectUnknown();
    return settings;
}

type Impulse = { body: number; momentum: Vector3 };

/** Ordered contacts in one GPU invocation, for a bounded group of translation-only rigid bodies. */
export class RigidBodies extends RenderPass implements PhysicsStepPass {
    private readonly mSettings: ReturnType<typeof readSettings>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<Impulse>(this.mTimeline);
    private readonly mShapes: Float32Array;
    private readonly mInitial: Float32Array;
    private mState: Buffer | undefined;
    private mIntegrate: ComputePass | undefined;
    private mStep = 0;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSettings = readSettings(properties);
        const bodies = this.mSettings.bodies;
        this.mInitial = new Float32Array(
            bodies.flatMap(({ center, velocity, mass }) => [
                ...center,
                1,
                ...center,
                1,
                ...(mass > 0 ? velocity : [0, 0, 0]),
                0,
            ]),
        );
        this.mShapes = new Float32Array(
            bodies.flatMap(({ shape, extent, mass }) => [
                ...extent,
                Number(shape === "sphere"),
                mass === 0 ? 0 : 1 / mass,
                0,
                0,
                0,
            ]),
        );
    }

    override getProperties(): Properties {
        return new Properties(structuredClone(this.mSettings));
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        const { kind, ...fields } = readAction(value);
        if (kind !== "impulse" || fields.body === undefined || fields.momentum === undefined) {
            throw new Error("RigidBodies: provide the body index and momentum for an impulse.");
        }
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        const body = reader.integer("body", 0, 0, this.mSettings.bodies.length - 1);
        if (this.mSettings.bodies[body]!.mass === 0) throw new Error("Cannot apply an impulse to a static body.");
        const momentum = reader.vector3("momentum", [0, 0, 0], -100, 100);
        reader.rejectUnknown();
        this.mActions.add(step, { body, momentum });
    }

    setPhysicsStep(step: number): void {
        this.mStep = boundedPhysicsStep(step);
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.mSettings.stepSeconds));
    }

    temporalState() {
        return { step: this.mTimeline.completedStep, bodies: this.mSettings.bodies.length };
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection
            .addOutput("bodies", "Current position, previous position and velocity per rigid body")
            .rawBuffer(this.mInitial.byteLength)
            .bindFlags(kStorage);
        reflection
            .addInternal("shapes", "Fixed collider shapes and masses")
            .rawBuffer(this.mShapes.byteLength)
            .bindFlags(kStorage);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const state = data.getBuffer("bodies");
        const shapes = data.getBuffer("shapes");
        if (!state || !shapes) return;
        if (this.mState !== state) {
            this.mState = state;
            this.mTimeline.invalidate();
            shapes.setBlob(this.mShapes);
        }
        this.mTimeline.advanceTo(
            this.mStep,
            () => state.setBlob(this.mInitial),
            (step) => this.integrate(context, state, shapes, step),
        );
    }

    private integrate(context: RenderContext, state: Buffer, shapes: Buffer, step: number): void {
        const s = this.mSettings;
        const actions = this.mActions.at(step);
        const pass = (this.mIntegrate ??= ComputePass.create(this.device, {
            path: "RenderPasses/Physics/RigidBodies.cs.slang",
            csEntry: "integrate",
        }));
        const root = pass.getRootVar();
        root["gShapes"] = shapes;
        root["gBodies"] = state;
        const cb = root["CB"]!;
        cb["gCount"] = s.bodies.length;
        cb["gGravity"] = s.gravity;
        cb["gFloor"] = s.floor;
        cb["gRestitution"] = s.restitution;
        cb["gFriction"] = s.friction;
        // Dispatch queued impulses in submission order; zero substeps change only the selected velocity.
        cb["gSubsteps"] = 0;
        cb["gIterations"] = 0;
        cb["gDt"] = 0;
        for (const action of actions) {
            cb["gImpulseBody"] = action.body;
            cb["gImpulse"] = action.momentum;
            pass.execute(context, 1);
        }
        cb["gImpulseBody"] = 0xffffffff;
        cb["gImpulse"] = [0, 0, 0];
        cb["gSubsteps"] = s.substeps;
        cb["gIterations"] = s.iterations;
        cb["gDt"] = s.stepSeconds;
        pass.execute(context, 1);
    }
}

registerRenderPass(kName, (device, properties) => new RigidBodies(device, properties), {
    desc: "Small ordered sphere and box rigid-body solver with scheduled impulses",
});
