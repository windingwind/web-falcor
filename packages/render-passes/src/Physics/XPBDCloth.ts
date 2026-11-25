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

const kName = "XPBDCloth";
const kShader = "RenderPasses/Physics/XPBDCloth.cs.slang";
const kStateBytes = 48; // xyz/w position, previous position and velocity
const kThreads = 128;

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const settings = {
        columns: reader.integer("columns", 32, 2, 32),
        rows: reader.integer("rows", 32, 2, 32),
        spacing: reader.number("spacing", 0.055, 0.01, 2),
        stepSeconds: reader.number("stepSeconds", 1 / 60, 0.001, 0.05),
        substeps: reader.integer("substeps", 1, 1, 8),
        iterations: reader.integer("iterations", 8, 1, 32),
        compliance: reader.number("compliance", 1e-7, 0, 0.1),
        damping: reader.number("damping", 0.985, 0, 1),
        origin: reader.vector3("origin", [-0.85, 2.2, 0], -1000, 1000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        wind: reader.vector3("wind", [0, 0, 1.8], -100, 100),
        pinSpan: reader.integer("pinSpan", 1, 1, 16),
        pinMask: reader.integer("pinMask", 3, 0, 3),
        floor: reader.number("floor", 0.01, -1000, 1000),
        sphereCenter: reader.vector3("sphereCenter", [0, 0.5, 0], -1000, 1000),
        sphereRadius: reader.number("sphereRadius", 0, 0, 100),
    };
    reader.rejectUnknown();
    if (2 * settings.pinSpan > settings.columns) throw new Error("XPBDCloth: pin regions must not overlap.");
    if (settings.sphereRadius > 0 && settings.sphereCenter[1] < settings.floor) {
        throw new Error("XPBDCloth: the sphere center must be at or above the floor.");
    }
    return settings;
}

type ClothAction = { kind: "pins"; mask: number } | { kind: "wind"; acceleration: Vector3 };

/** One GPU workgroup solves one bounded sheet. The state stores the explicit preceding step for motion vectors. */
export class XPBDCloth extends RenderPass implements PhysicsStepPass {
    private readonly mSettings: ReturnType<typeof readSettings>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<ClothAction>(this.mTimeline);
    private mStep = 0;
    private mWind: Vector3;
    private mPinMask: number;
    private mState: Buffer | undefined;
    private mInit: ComputePass | undefined;
    private mIntegrate: ComputePass | undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSettings = readSettings(properties);
        this.mWind = this.mSettings.wind;
        this.mPinMask = this.mSettings.pinMask;
    }

    override getProperties(): Properties {
        return new Properties(structuredClone(this.mSettings));
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        const action = readAction(value);
        const { kind, ...fields } = action;
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        switch (kind) {
            case "pins": {
                if (fields.mask === undefined) throw new Error("XPBDCloth: provide a pin mask.");
                const mask = reader.integer("mask", 0, 0, 3);
                reader.rejectUnknown();
                this.mActions.add(step, { kind, mask });
                break;
            }
            case "wind": {
                if (fields.acceleration === undefined) throw new Error("XPBDCloth: provide acceleration in m/s².");
                const acceleration = reader.vector3("acceleration", [0, 0, 0], -100, 100);
                reader.rejectUnknown();
                this.mActions.add(step, { kind, acceleration });
                break;
            }
            default:
                throw new Error("XPBDCloth: action must be 'pins' or 'wind'.");
        }
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.mSettings.stepSeconds));
    }

    setPhysicsStep(step: number): void {
        this.mStep = boundedPhysicsStep(step);
    }

    temporalState() {
        return { step: this.mTimeline.completedStep, pinMask: this.mPinMask, wind: [...this.mWind] };
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addOutput("vertices", "Cloth position, preceding position and velocity")
            .rawBuffer(this.mSettings.columns * this.mSettings.rows * kStateBytes)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const state = data.getBuffer("vertices");
        if (!state) return;
        if (state !== this.mState) {
            this.mState = state;
            this.mTimeline.invalidate();
        }
        const s = this.mSettings;
        this.mTimeline.advanceTo(
            this.mStep,
            () => {
                this.mPinMask = s.pinMask;
                this.mWind = s.wind;
                const pass = (this.mInit ??= ComputePass.create(this.device, { path: kShader, csEntry: "initialize" }));
                const root = pass.getRootVar();
                root["gState"] = state;
                const cb = root["CB"]!;
                cb["gColumns"] = s.columns;
                cb["gRows"] = s.rows;
                cb["gSpacing"] = s.spacing;
                cb["gOrigin"] = s.origin;
                pass.execute(context, s.columns * s.rows);
            },
            (step) => {
                for (const action of this.mActions.at(step)) {
                    if (action.kind === "pins") this.mPinMask = action.mask;
                    else this.mWind = action.acceleration;
                }
                const pass = (this.mIntegrate ??= ComputePass.create(this.device, {
                    path: kShader,
                    csEntry: "integrate",
                }));
                const root = pass.getRootVar();
                root["gState"] = state;
                const cb = root["CB"]!;
                cb["gColumns"] = s.columns;
                cb["gRows"] = s.rows;
                cb["gSpacing"] = s.spacing;
                cb["gIterations"] = s.iterations;
                cb["gPinMask"] = this.mPinMask;
                cb["gDt"] = s.stepSeconds / s.substeps;
                cb["gPinSpan"] = s.pinSpan;
                cb["gCompliance"] = s.compliance;
                cb["gDamping"] = s.damping ** (1 / s.substeps);
                cb["gGravity"] = s.gravity;
                cb["gWind"] = this.mWind;
                cb["gFloor"] = s.floor;
                cb["gSphereCenter"] = s.sphereCenter;
                cb["gSphereRadius"] = s.sphereRadius;
                for (let substep = 0; substep < s.substeps; substep++) {
                    cb["gRememberPrevious"] = Number(substep === 0);
                    pass.execute(context, kThreads);
                }
            },
        );
    }
}

registerRenderPass(kName, (device, properties) => new XPBDCloth(device, properties), {
    desc: "Fixed-step XPBD cloth with timed pin and wind changes",
});
