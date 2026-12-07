import {
    ComputePass, Properties, RenderPass, RenderPassReflection, ResourceBindFlags, registerRenderPass,
    type Buffer, type Device, type PropertyValue, type RenderContext, type RenderData,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector3 } from "../Utils/PropertyReader.js";
import { FixedStepTimeline, physicsStepAtTime, type PhysicsStepPass } from "./FixedStepTimeline.js";
import {
    PhysicsActions,
    addPhysicsClockInput,
    boundedPhysicsStep,
    extractActionsProperty,
    parsePhysicsActionsProperty,
    readAction,
    resolvePhysicsStep,
    type PhysicsActionSpec,
} from "./PhysicsActions.js";
import { packSoftBodyMesh, readSoftVertices, readTetrahedra } from "./SoftBodyMesh.js";

const kName = "XPBDSoftBody";
const kPath = "RenderPasses/Physics/XPBDSoftBody.cs.slang";
const kThreads = 128;
const kStorage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

function settings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const vertices = reader.structured<Vector3[]>(
        "vertices", readSoftVertices([[0, 1, 0], [0.2, 1, 0], [0, 1.2, 0], [0, 1, 0.2]]), readSoftVertices,
    );
    const tetrahedra = reader.structured<ReturnType<typeof readTetrahedra>>(
        "tetrahedra", [[0, 1, 2, 3]], (value) => readTetrahedra(value, vertices.length),
    );
    const result = {
        vertices, tetrahedra,
        density: reader.number("density", 100, 0.01, 10000),
        shearStiffness: reader.number("shearStiffness", 1500, 0.1, 10000000),
        volumeStiffness: reader.number("volumeStiffness", 5000, 0.1, 10000000),
        damping: reader.number("damping", 20, 0, 10000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        velocity: reader.vector3("velocity", [0, 0, 0], -100, 100),
        stepSeconds: reader.number("stepSeconds", 1 / 60, 0.001, 0.05),
        substeps: reader.integer("substeps", 4, 1, 12),
        iterations: reader.integer("iterations", 12, 1, 32),
        floor: reader.number("floor", 0, -1000, 1000),
        platen: reader.number("platen", 1000, -1000, 1000),
    };
    reader.rejectUnknown();
    if (result.platen <= result.floor) throw new Error("XPBDSoftBody: the platen must be above the floor.");
    return result;
}

export class XPBDSoftBody extends RenderPass implements PhysicsStepPass {
    private mSettings: ReturnType<typeof settings>;
    private mMesh: ReturnType<typeof packSoftBodyMesh>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<number>(this.mTimeline);
    private mPropertyActions: PhysicsActionSpec[] = [];
    private mState?: Buffer;
    private mInitial?: ComputePass;
    private mIntegrate?: ComputePass;
    private mStep = 0;
    private mPlaten: number;
    private mPreviousPlaten: number;

    constructor(device: Device, properties: Properties) {
        super(device);
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        this.mSettings = settings(rest);
        const { vertices, tetrahedra, density, platen } = this.mSettings;
        this.mMesh = packSoftBodyMesh(vertices, tetrahedra, density);
        this.mPlaten = this.mPreviousPlaten = platen;
        if (hasActions) {
            const parsed = parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, this.mSettings));
            this.mPropertyActions = parsed.specs;
            this.mActions.replaceAll(parsed.entries);
        }
    }

    private parseActionValue(value: unknown, cfg: ReturnType<typeof settings>): number {
        const { kind, ...fields } = readAction(value);
        if (kind !== "platen" || fields.height === undefined)
            throw new Error("XPBDSoftBody: provide a platen action with a height in metres.");
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        const height = reader.number("height", cfg.platen, cfg.floor, 1000);
        reader.rejectUnknown();
        if (height <= cfg.floor) throw new Error("XPBDSoftBody: the platen must remain above the floor.");
        return height;
    }

    override getProperties(): Properties {
        return new Properties(structuredClone({
            ...this.mSettings,
            ...(this.mPropertyActions.length > 0 ? { actions: this.mPropertyActions } : {}),
        }) as unknown as Record<string, PropertyValue>);
    }

    override setProperties(properties: Properties): void {
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        const { actions: _prevActions, ...curRest } = this.getProperties().toJSON();
        const next = settings(new Properties({ ...curRest, ...rest.toJSON() }));
        const mesh = packSoftBodyMesh(next.vertices, next.tetrahedra, next.density);
        const parsedActions = hasActions
            ? parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, next))
            : null;
        this.mSettings = next;
        this.mMesh = mesh;
        this.mPlaten = this.mPreviousPlaten = next.platen;
        if (parsedActions) {
            this.mPropertyActions = parsedActions.specs;
            this.mActions.replaceAll(parsedActions.entries);
        }
        this.mState = undefined;
        this.mTimeline.invalidate();
        this.requestRecompile();
    }

    get physicsStepSeconds(): number {
        return this.mSettings.stepSeconds;
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.physicsStepSeconds));
    }

    setPhysicsStep(step: number): void {
        this.mStep = boundedPhysicsStep(step);
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        this.mActions.add(step, this.parseActionValue(value, this.mSettings));
    }

    temporalState() {
        return { step: this.mTimeline.completedStep, platen: this.mPlaten };
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addPhysicsClockInput(reflection);
        const { rest, elements, ranges } = this.mMesh;
        reflection.addOutput("vertices", "Position, previous position, and velocity")
            .rawBuffer(this.mSettings.vertices.length * 48).bindFlags(kStorage);
        reflection.addOutput("platen", "Compression plane position and preceding position")
            .rawBuffer(32).bindFlags(kStorage);
        reflection.addInternal("rest", "Rest vertices and inverse masses").rawBuffer(rest.byteLength)
            .bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addInternal("elements", "Tetrahedron indices and inverse rest deformations").rawBuffer(elements.byteLength)
            .bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addInternal("colors", "Independent tetrahedra per color").rawBuffer(ranges.byteLength)
            .bindFlags(ResourceBindFlags.ShaderResource);
        reflection.addInternal("multipliers", "Strain and volume multipliers per tetrahedron")
            .rawBuffer(this.mSettings.tetrahedra.length * 8).bindFlags(kStorage);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const state = data.getBuffer("vertices");
        const rest = data.getBuffer("rest");
        const elements = data.getBuffer("elements");
        const colors = data.getBuffer("colors");
        const multipliers = data.getBuffer("multipliers");
        if (!state || !rest || !elements || !colors || !multipliers) throw new Error("Missing soft-body resources.");
        if (state !== this.mState) {
            this.mState = state;
            this.mTimeline.invalidate();
            rest.setBlob(this.mMesh.rest);
            elements.setBlob(this.mMesh.elements);
            colors.setBlob(this.mMesh.ranges);
        }
        const s = this.mSettings;
        const targetStep = resolvePhysicsStep(data, kName, this.mStep, s.stepSeconds);
        this.mTimeline.advanceTo(targetStep, () => {
            this.mPlaten = this.mPreviousPlaten = s.platen;
            const pass = this.mInitial ??= ComputePass.create(this.device, { path: kPath, csEntry: "initialize" });
            const root = pass.getRootVar();
            root["gRest"] = rest;
            root["gState"] = state;
            root["CB"]!["gVertexCount"] = s.vertices.length;
            root["CB"]!["gInitialVelocity"] = s.velocity;
            pass.execute(context, s.vertices.length);
        }, (step) => {
            this.mPreviousPlaten = this.mPlaten;
            for (const height of this.mActions.at(step)) this.mPlaten = height;
            const pass = this.mIntegrate ??= ComputePass.create(this.device, { path: kPath, csEntry: "integrate" });
            const root = pass.getRootVar();
            root["gRest"] = rest;
            root["gState"] = state;
            root["gElements"] = elements;
            root["gColors"] = colors;
            root["gMultipliers"] = multipliers;
            const cb = root["CB"]!;
            cb["gVertexCount"] = s.vertices.length;
            cb["gElementCount"] = s.tetrahedra.length;
            cb["gColorCount"] = this.mMesh.ranges.length / 2;
            cb["gGravity"] = s.gravity;
            cb["gDt"] = s.stepSeconds / s.substeps;
            cb["gIterations"] = s.iterations;
            cb["gShear"] = s.shearStiffness;
            cb["gBulk"] = s.volumeStiffness;
            cb["gDamping"] = s.damping;
            cb["gFloor"] = s.floor;
            for (let substep = 0; substep < s.substeps; ++substep) {
                cb["gPlaten"] = this.mPreviousPlaten +
                    ((substep + 1) / s.substeps) * (this.mPlaten - this.mPreviousPlaten);
                cb["gRememberPrevious"] = Number(substep === 0);
                pass.execute(context, kThreads);
            }
        });
        data.getBuffer("platen")?.setBlob(new Float32Array([
            0, this.mPlaten, 0, 1, 0, this.mPreviousPlaten, 0, 1,
        ]));
    }
}

registerRenderPass(kName, (device, properties) => new XPBDSoftBody(device, properties), {
    desc: "Deterministic Newton tetrahedral soft body with a floor and a movable compression plane",
});
