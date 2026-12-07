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
import { clothHinges } from "./ClothHinges.js";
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

const kName = "XPBDCloth";
const kShader = "RenderPasses/Physics/XPBDCloth.cs.slang";
const kStateBytes = 48; // xyz/w position, previous position and velocity
const kThreads = 128;
const kSelfContactBytes = 48;
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;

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
        bending: reader.boolean("bending", false),
        bendCompliance: reader.number("bendCompliance", 0.02, 0, 10),
        selfThickness: reader.number("selfThickness", 0, 0, 1),
        edgeContacts: reader.boolean("edgeContacts", false),
        foldAngle: reader.number("foldAngle", 0, -Math.PI, Math.PI),
        damping: reader.number("damping", 0.985, 0, 1),
        origin: reader.vector3("origin", [-0.85, 2.2, 0], -1000, 1000),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        wind: reader.vector3("wind", [0, 0, 1.8], -100, 100),
        pinSpan: reader.integer("pinSpan", 1, 1, 16),
        pinMask: reader.integer("pinMask", 3, 0, 3),
        floor: reader.number("floor", 0.01, -1000, 1000),
        sphereCenter: reader.vector3("sphereCenter", [0, 0.5, 0], -1000, 1000),
        sphereRadius: reader.number("sphereRadius", 0, 0, 100),
        newton: reader.boolean("newton", false),
        arealDensity: reader.number("arealDensity", 0.24, 0.01, 20),
        stretchDamping: reader.number("stretchDamping", 0, 0, 100),
        bendDamping: reader.number("bendDamping", 0, 0, 100),
        contactFriction: reader.number("contactFriction", 0, 0, 1),
    };
    reader.rejectUnknown();
    if (2 * settings.pinSpan > settings.columns) throw new Error("XPBDCloth: pin regions must not overlap.");
    if (settings.sphereRadius > 0 && settings.sphereCenter[1] < settings.floor) {
        throw new Error("XPBDCloth: the sphere center must be at or above the floor.");
    }
    if (settings.selfThickness >= settings.spacing)
        throw new Error("XPBDCloth: self-collision thickness must be less than the vertex spacing.");
    if (!settings.newton && (settings.arealDensity !== 0.24 || settings.stretchDamping !== 0 ||
        settings.bendDamping !== 0 || settings.contactFriction !== 0))
        throw new Error("XPBDCloth: material and collider friction options require newton.");
    if (settings.edgeContacts && settings.selfThickness <= 0)
        throw new Error("XPBDCloth: edge contacts need positive self-collision thickness.");
    return settings;
}

type ClothAction = { kind: "pins"; mask: number } | { kind: "wind"; acceleration: Vector3 }
    | { kind: "sphere"; center: Vector3 };

/** One GPU workgroup solves one bounded sheet. The state stores the explicit preceding step for motion vectors. */
export class XPBDCloth extends RenderPass implements PhysicsStepPass {
    private mSettings: ReturnType<typeof readSettings>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<ClothAction>(this.mTimeline);
    private mPropertyActions: PhysicsActionSpec[] = [];
    private mHinges?: Uint32Array;
    private mStep = 0;
    private mWind: Vector3;
    private mSphereCenter: Vector3;
    private mPinMask: number;
    private mState: Buffer | undefined;
    private mInit: ComputePass | undefined;
    private mIntegrate: ComputePass | undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        this.mSettings = readSettings(rest);
        const s = this.mSettings;
        if (s.bending) this.mHinges = clothHinges(s.columns, s.rows);
        this.mWind = s.wind;
        this.mSphereCenter = s.sphereCenter;
        this.mPinMask = this.mSettings.pinMask;
        if (hasActions) {
            const parsed = parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, this.mSettings));
            this.mPropertyActions = parsed.specs;
            this.mActions.replaceAll(parsed.entries);
        }
    }

    private parseActionValue(value: unknown, cfg: ReturnType<typeof readSettings>): ClothAction {
        const action = readAction(value);
        const { kind, ...fields } = action;
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        switch (kind) {
            case "pins": {
                if (fields.mask === undefined) throw new Error("XPBDCloth: provide a pin mask.");
                const mask = reader.integer("mask", 0, 0, 3);
                reader.rejectUnknown();
                return { kind, mask };
            }
            case "wind": {
                if (fields.acceleration === undefined) throw new Error("XPBDCloth: provide acceleration in m/s².");
                const acceleration = reader.vector3("acceleration", [0, 0, 0], -100, 100);
                reader.rejectUnknown();
                return { kind, acceleration };
            }
            case "sphere": {
                if (!cfg.newton || cfg.sphereRadius <= 0 || fields.center === undefined)
                    throw new Error("XPBDCloth: moving sphere actions need newton, positive radius and a centre.");
                const center = reader.vector3("center", cfg.sphereCenter, -1000, 1000);
                if (center[1] < cfg.floor)
                    throw new Error("XPBDCloth: the sphere center must be at or above the floor.");
                reader.rejectUnknown();
                return { kind, center };
            }
            default:
                throw new Error("XPBDCloth: action must be 'pins', 'wind' or 'sphere'.");
        }
    }

    override getProperties(): Properties {
        const { newton, arealDensity, stretchDamping, bendDamping, contactFriction, ...legacy } = this.mSettings;
        return new Properties(structuredClone({
            ...(newton ? { ...legacy, newton, arealDensity, stretchDamping, bendDamping, contactFriction } : legacy),
            ...(this.mPropertyActions.length > 0 ? { actions: this.mPropertyActions } : {}),
        }) as unknown as Record<string, PropertyValue>);
    }

    override setProperties(properties: Properties): void {
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        const { actions: _prevActions, ...curRest } = this.getProperties().toJSON();
        const next = readSettings(new Properties({ ...curRest, ...rest.toJSON() }));
        const parsedActions = hasActions
            ? parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v, next))
            : null;
        this.mSettings = next;
        this.mHinges = next.bending ? clothHinges(next.columns, next.rows) : undefined;
        this.mWind = next.wind;
        this.mSphereCenter = next.sphereCenter;
        this.mPinMask = next.pinMask;
        if (parsedActions) {
            this.mPropertyActions = parsedActions.specs;
            this.mActions.replaceAll(parsedActions.entries);
        }
        this.mState = undefined;
        this.mInit = undefined;
        this.mIntegrate = undefined;
        this.mTimeline.invalidate();
        this.requestRecompile();
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        this.mActions.add(step, this.parseActionValue(value, this.mSettings));
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.mSettings.stepSeconds));
    }

    get physicsStepSeconds(): number {
        return this.mSettings.stepSeconds;
    }

    setPhysicsStep(step: number): void {
        this.mStep = boundedPhysicsStep(step);
    }

    temporalState() {
        return {
            step: this.mTimeline.completedStep, pinMask: this.mPinMask, wind: [...this.mWind],
            ...(this.mSettings.newton && { sphereCenter: [...this.mSphereCenter] }),
        };
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        addPhysicsClockInput(r);
        r.addOutput("vertices", "Cloth position, preceding position and velocity")
            .rawBuffer(this.mSettings.columns * this.mSettings.rows * kStateBytes)
            .bindFlags(kStorage);
        if (this.mHinges) {
            r.addInternal("hinges", "Regular grid hinge schedule").rawBuffer(this.mHinges.byteLength).bindFlags(kStorage);
            r.addInternal("hingeLambda", "Bending multipliers").rawBuffer(4 * this.mHinges[1]!).bindFlags(kStorage);
        }
        const { columns, rows, selfThickness, edgeContacts } = this.mSettings;
        if (selfThickness > 0)
            r.addInternal("selfContacts", "One ordered contact per vertex and optional edge")
                .rawBuffer(columns * rows * kSelfContactBytes * (edgeContacts ? 4 : 1))
                .bindFlags(kStorage);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const state = data.getBuffer("vertices");
        if (!state) return;
        const s = this.mSettings;
        const hinges = this.mHinges ? data.getBuffer("hinges") : undefined;
        const multipliers = this.mHinges ? data.getBuffer("hingeLambda") : undefined;
        const contacts = s.selfThickness > 0 ? data.getBuffer("selfContacts") : undefined;
        if ((this.mHinges && (!hinges || !multipliers)) || (s.selfThickness > 0 && !contacts))
            throw new Error("Missing cloth constraint resources.");
        if (state !== this.mState) {
            this.mState = state;
            this.mTimeline.invalidate();
            if (hinges) hinges.setBlob(this.mHinges!);
        }
        const targetStep = resolvePhysicsStep(data, kName, this.mStep, this.mSettings.stepSeconds);
        this.mTimeline.advanceTo(
            targetStep,
            () => {
                this.mPinMask = s.pinMask;
                this.mWind = s.wind;
                this.mSphereCenter = s.sphereCenter;
                const pass = (this.mInit ??= ComputePass.create(this.device, { path: kShader, csEntry: "initialize" }));
                const root = pass.getRootVar();
                root["gState"] = state;
                const cb = root["CB"]!;
                cb["gColumns"] = s.columns;
                cb["gRows"] = s.rows;
                cb["gSpacing"] = s.spacing;
                cb["gOrigin"] = s.origin;
                cb["gFoldAngle"] = s.foldAngle;
                pass.execute(context, s.columns * s.rows);
            },
            (step) => {
                const sphereStart = this.mSphereCenter;
                for (const action of this.mActions.at(step)) {
                    if (action.kind === "pins") this.mPinMask = action.mask;
                    else if (action.kind === "wind") this.mWind = action.acceleration;
                    else this.mSphereCenter = action.center;
                }
                const pass = (this.mIntegrate ??= ComputePass.create(this.device, {
                    path: kShader,
                    csEntry: "integrate",
                    defines: {
                        BEND: Number(s.bending),
                        SELF_COLLISION: Number(s.selfThickness > 0),
                        EDGE_CONTACTS: Number(s.edgeContacts),
                        ...(s.newton && { NEWTON_CLOTH: 1 }),
                    },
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
                if (s.newton) {
                    cb["gArealDensity"] = s.arealDensity;
                    cb["gStretchDamping"] = s.stretchDamping;
                    cb["gContactFriction"] = s.contactFriction;
                    if (hinges) cb["gBendDamping"] = s.bendDamping;
                }
                if (hinges && multipliers) {
                    root["gHinges"] = hinges;
                    root["gHingeLambda"] = multipliers;
                    cb["gBendCompliance"] = s.bendCompliance;
                }
                if (contacts) {
                    root["gSelfContacts"] = contacts;
                    cb["gSelfThickness"] = s.selfThickness;
                }
                const centerAt = (fraction: number) => sphereStart.map(
                    (start, i) => start + fraction * (this.mSphereCenter[i]! - start),
                );
                for (let substep = 0; substep < s.substeps; substep++) {
                    if (s.newton) {
                        cb["gSphereStart"] = centerAt(substep / s.substeps);
                        cb["gSphereCenter"] = centerAt((substep + 1) / s.substeps);
                    }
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
