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
import { PropertyReader } from "../Utils/PropertyReader.js";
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

const kName = "SPHLiquid";
const kShader = "RenderPasses/Physics/SPHLiquid.cs.slang";
const kMaxParticles = 1024;
export const kMaxProjectedLiquidParticles = 8192;
const kGridBuckets = 256;
const kWorldUnits = 4096;
const kDensityUnits = 1024;
const kForceCoefficientUnits = 256;
const kTicksPerSecond = 32768;
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
/** Three float4s per particle: current position/density, previous position/density, and velocity. */
export const kLiquidParticleBytes = 48;

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const settings = {
        width: reader.integer("width", 6, 1, 128),
        height: reader.integer("height", 8, 1, 32),
        depth: reader.integer("depth", 6, 1, 32),
        spacing: reader.number("spacing", 0.09, 0.01, 1),
        smoothing: reader.number("smoothing", 0.19, 0.02, 2),
        restDensity: reader.number("restDensity", 3.5, 1, 32),
        pressure: reader.number("pressure", 340, 0, 2000),
        viscosity: reader.number("viscosity", 5, 0, 30),
        gravity: reader.vector3("gravity", [0, -9.81, 0], -100, 100),
        low: reader.vector3("low", [-1.4, 0.1, -0.6], -1000, 1000),
        high: reader.vector3("high", [1.4, 1.1, 0.6], -1000, 1000),
        origin: reader.vector3("origin", [-1.15, 0.16, -0.28], -1000, 1000),
        gateX: reader.number("gateX", -0.48, -1000, 1000),
        gateOpen: reader.boolean("gateOpen", false),
        stepSeconds: reader.number("stepSeconds", 1 / 60, 0.001, 0.04),
        substeps: reader.integer("substeps", 4, 1, 8),
        dfsph: reader.boolean("dfsph", false),
        pressureIterations: reader.integer("pressureIterations", 2, 1, 24),
        cubicKernel: reader.boolean("cubicKernel", false),
        neighbourBudget: reader.integer("neighbourBudget", 0, 0, 512),
        wallPressure: reader.boolean("wallPressure", false),
        wallRestitution: reader.number("wallRestitution", 0.08, 0, 1),
        seed: reader.integer("seed", 1879, 0, 0xffffffff),
    };
    reader.rejectUnknown();
    const dimensions = [settings.width, settings.height, settings.depth];
    const count = settings.width * settings.height * settings.depth;
    const compact = settings.neighbourBudget > 0;
    if (count > (compact ? kMaxProjectedLiquidParticles : kMaxParticles) || settings.smoothing < settings.spacing) {
        throw new Error("SPH needs a smoothing radius at least one spacing wide and a block within the particle budget.");
    }
    if ((compact || settings.wallPressure || settings.cubicKernel) && !settings.dfsph) {
        throw new Error("Compact neighbours, wall pressure and the cubic kernel require density projection.");
    }
    if (settings.wallPressure && settings.smoothing > 4 * settings.spacing) {
        throw new Error("Wall pressure supports a kernel radius up to four particle spacings.");
    }
    if (settings.gateX <= settings.low[0] || settings.gateX >= settings.high[0])
        throw new Error("Gate must be inside the domain.");
    for (const [axis, count] of dimensions.entries()) {
        const max = axis === 0 && !settings.gateOpen ? settings.gateX : settings.high[axis]!;
        if (
            settings.origin[axis]! - 0.015 * settings.spacing < settings.low[axis]! ||
            settings.origin[axis]! + (count - 1 + 0.015) * settings.spacing > max
        ) {
            throw new Error("Initial liquid particles must fit inside the domain.");
        }
    }
    return settings;
}

type LiquidAction = { kind: "gate" } | { kind: "viscosity"; value: number };
type ProjectionKernel =
    | "binParticles"
    | "buildProjection"
    | "predictVelocity"
    | "measureCompression"
    | "projectVelocity"
    | "advanceProjected";
type Kernel = "initialize" | "density" | "predict" | "publish" | ProjectionKernel;

function world(value: number): number {
    return Math.round(value * kWorldUnits);
}

/** Fixed-step SPH using a stable particle index order, with a once-opened dam gate. */
export class SPHLiquid extends RenderPass implements PhysicsStepPass {
    private mSettings: ReturnType<typeof readSettings>;
    private readonly mTimeline = new FixedStepTimeline();
    private readonly mActions = new PhysicsActions<LiquidAction>(this.mTimeline);
    private mPropertyActions: PhysicsActionSpec[] = [];
    private readonly mKernels = new Map<Kernel, ComputePass>();
    private mCount: number;
    private mStep = 0;
    private mGateOpen: boolean;
    private mPreviousGateOpen: boolean;
    private mViscosity: number;
    private mState: Buffer | undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        this.mSettings = readSettings(rest);
        const s = this.mSettings;
        this.mCount = s.width * s.height * s.depth;
        this.mGateOpen = s.gateOpen;
        this.mPreviousGateOpen = s.gateOpen;
        this.mViscosity = s.viscosity;
        if (hasActions) {
            const parsed = parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v));
            this.mPropertyActions = parsed.specs;
            this.mActions.replaceAll(parsed.entries);
        }
    }

    private parseActionValue(value: unknown): LiquidAction {
        const { kind, ...fields } = readAction(value);
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        if (kind === "gate") {
            reader.rejectUnknown();
            return { kind };
        }
        if (kind === "viscosity" && fields.value !== undefined) {
            const next = reader.number("value", 0, 0, 30);
            reader.rejectUnknown();
            return { kind, value: next };
        }
        throw new Error("SPHLiquid: use 'gate' or 'viscosity' with a value.");
    }

    override getProperties(): Properties {
        const { cubicKernel, ...legacy } = this.mSettings;
        return new Properties(structuredClone({
            ...(cubicKernel ? { ...legacy, cubicKernel } : legacy),
            ...(this.mPropertyActions.length > 0 ? { actions: this.mPropertyActions } : {}),
        }) as unknown as Record<string, PropertyValue>);
    }

    override setProperties(properties: Properties): void {
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        const { actions: _prevActions, ...curRest } = this.getProperties().toJSON();
        const next = readSettings(new Properties({ ...curRest, ...rest.toJSON() }));
        const parsedActions = hasActions
            ? parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v))
            : null;
        this.mSettings = next;
        this.mCount = next.width * next.height * next.depth;
        this.mGateOpen = next.gateOpen;
        this.mPreviousGateOpen = next.gateOpen;
        this.mViscosity = next.viscosity;
        if (parsedActions) {
            this.mPropertyActions = parsedActions.specs;
            this.mActions.replaceAll(parsedActions.entries);
        }
        this.mState = undefined;
        this.mKernels.clear();
        this.mTimeline.invalidate();
        this.requestRecompile();
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        this.mActions.add(step, this.parseActionValue(value));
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
        return { step: this.mTimeline.completedStep, gateOpen: this.mGateOpen, viscosity: this.mViscosity };
    }

    override reflect(): RenderPassReflection {
        const r = new RenderPassReflection();
        addPhysicsClockInput(r);
        const bytes = this.mCount * kLiquidParticleBytes;
        r.addOutput("particles", "SPH particle positions, preceding positions and velocities")
            .rawBuffer(bytes)
            .bindFlags(kStorage);
        r.addOutput("gate", "Gate center and preceding center").rawBuffer(32).bindFlags(kStorage);
        if (this.mSettings.dfsph) {
            r.addInternal("grid", "Sparse neighbour buckets").rawBuffer(this.gridBytes).bindFlags(kStorage);
            r.addInternal("neighbours", "Stable particle indices and kernel gradients")
                .rawBuffer(8 * this.mCount * (this.mSettings.neighbourBudget || this.mCount))
                .bindFlags(kStorage);
            r.addInternal("projection", "Per-particle density and pressure diagonal")
                .rawBuffer(32 * this.mCount)
                .bindFlags(kStorage);
            r.addInternal("velocityA", "First pressure velocity buffer")
                .rawBuffer(16 * this.mCount)
                .bindFlags(kStorage);
            r.addInternal("velocityB", "Second pressure velocity buffer")
                .rawBuffer(16 * this.mCount)
                .bindFlags(kStorage);
            r.addInternal("correction", "Per-particle pressure correction")
                .rawBuffer(4 * this.mCount)
                .bindFlags(kStorage);
        } else {
            r.addInternal("next", "Next particle state").rawBuffer(bytes).bindFlags(kStorage);
            r.addInternal("density", "Per-particle SPH density")
                .rawBuffer(4 * this.mCount)
                .bindFlags(kStorage);
        }
        return r;
    }

    override execute(ctx: RenderContext, data: RenderData): void {
        const state = data.getBuffer("particles");
        if (!state) return;
        if (state !== this.mState) {
            this.mState = state;
            this.mTimeline.invalidate();
        }
        const s = this.mSettings;
        const targetStep = resolvePhysicsStep(data, kName, this.mStep, s.stepSeconds);
        this.mTimeline.advanceTo(
            targetStep,
            () => {
                this.mGateOpen = s.gateOpen;
                this.mPreviousGateOpen = s.gateOpen;
                this.mViscosity = s.viscosity;
                const pass = this.kernel("initialize");
                const root = pass.getRootVar();
                root["gState"] = state;
                const cb = root["CB"]!;
                cb["gCount"] = this.mCount;
                cb["gWidth"] = s.width;
                cb["gHeight"] = s.height;
                cb["gSeed"] = s.seed;
                cb["gSpacing"] = world(s.spacing);
                cb["gOrigin"] = s.origin.map(world);
                cb["gRestDensity"] = Math.round(s.restDensity * kDensityUnits);
                pass.execute(ctx, this.mCount);
            },
            (step) => {
                this.mPreviousGateOpen = this.mGateOpen;
                for (const action of this.mActions.at(step)) {
                    if (action.kind === "gate") this.mGateOpen = true;
                    else this.mViscosity = action.value;
                }
                if (s.dfsph) this.advanceProjection(ctx, data, state);
                else this.advanceExplicit(ctx, state, data.getBuffer("next")!, data.getBuffer("density")!);
            },
        );
        const gate = data.getBuffer("gate");
        if (gate) {
            const y = (s.low[1] + s.high[1]) / 2,
                z = (s.low[2] + s.high[2]) / 2;
            const lift = s.high[1] - s.low[1] + 0.1;
            gate.setBlob(
                new Float32Array([
                    s.gateX,
                    y + (this.mGateOpen ? lift : 0),
                    z,
                    1,
                    s.gateX,
                    y + (this.mPreviousGateOpen ? lift : 0),
                    z,
                    1,
                ]),
            );
        }
    }

    private get gridBytes(): number {
        return 4 * kGridBuckets * Math.ceil(this.mCount / 32);
    }

    private advanceExplicit(ctx: RenderContext, state: Buffer, next: Buffer, density: Buffer): void {
        const s = this.mSettings;
        const densityPass = this.kernel("density"),
            prediction = this.kernel("predict"),
            publish = this.kernel("publish");
        const densityRoot = densityPass.getRootVar();
        densityRoot["gState"] = state;
        densityRoot["gDensity"] = density;
        densityRoot["CB"]!["gCount"] = this.mCount;
        densityRoot["CB"]!["gSmoothing"] = world(s.smoothing);
        const root = prediction.getRootVar();
        root["gState"] = state;
        root["gNext"] = next;
        root["gDensity"] = density;
        const cb = root["CB"]!;
        cb["gCount"] = this.mCount;
        cb["gGateOpen"] = Number(this.mGateOpen);
        cb["gStepTicks"] = Math.round((s.stepSeconds * kTicksPerSecond) / s.substeps);
        cb["gWallRestitution"] = Math.round(1000 * s.wallRestitution);
        cb["gSmoothing"] = world(s.smoothing);
        cb["gRestDensity"] = Math.round(s.restDensity * kDensityUnits);
        cb["gPressure"] = Math.round(s.pressure * kForceCoefficientUnits);
        cb["gViscosity"] = Math.round(this.mViscosity * kForceCoefficientUnits);
        cb["gGateX"] = world(s.gateX);
        cb["gGravity"] = s.gravity.map(world);
        cb["gLow"] = s.low.map(world);
        cb["gHigh"] = s.high.map(world);
        const publishRoot = publish.getRootVar();
        publishRoot["gState"] = state;
        publishRoot["gNext"] = next;
        publishRoot["CB"]!["gCount"] = this.mCount;
        for (let substep = 0; substep < s.substeps; substep++) {
            densityPass.execute(ctx, this.mCount);
            cb["gBeginStep"] = Number(substep === 0);
            prediction.execute(ctx, this.mCount);
            publish.execute(ctx, this.mCount);
        }
    }

    private advanceProjection(ctx: RenderContext, data: RenderData, state: Buffer): void {
        const s = this.mSettings;
        const grid = data.getBuffer("grid")!;
        const neighbours = data.getBuffer("neighbours")!;
        const projection = data.getBuffer("projection")!;
        const correction = data.getBuffer("correction")!;
        const velocityA = data.getBuffer("velocityA")!;
        const velocityB = data.getBuffer("velocityB")!;
        const stepTicks = Math.round((s.stepSeconds * kTicksPerSecond) / s.substeps);
        const smoothing = world(s.smoothing);
        const neighbourCapacity = s.neighbourBudget || this.mCount;
        const dispatch = (
            entry: ProjectionKernel,
            buffers: Record<string, Buffer>,
            params: Record<string, number | number[]> = {},
        ) => {
            const pass = this.kernel(entry);
            const root = pass.getRootVar();
            for (const [name, buffer] of Object.entries(buffers)) root[name] = buffer;
            const cb = root["CB"]!;
            cb["gCount"] = this.mCount;
            for (const [name, value] of Object.entries(params)) cb[name] = value;
            pass.execute(ctx, this.mCount);
        };
        for (let substep = 0; substep < s.substeps; substep++) {
            ctx.clearBuffer(grid);
            dispatch("binParticles", { gGrid: grid, gState: state }, { gSmoothing: smoothing });
            dispatch(
                "buildProjection",
                { gGrid: grid, gState: state, gNeighbours: neighbours, gProjection: projection },
                {
                    gSmoothing: smoothing,
                    gNeighbourCapacity: neighbourCapacity,
                    gWallPressure: Number(s.wallPressure),
                    gSpacing: world(s.spacing),
                    gLow: s.low.map(world),
                    gHigh: s.high.map(world),
                    gGateX: world(s.gateX),
                    gGateOpen: Number(this.mGateOpen),
                },
            );
            dispatch(
                "predictVelocity",
                { gState: state, gNeighbours: neighbours, gProjection: projection, gVelocityOut: velocityA },
                {
                    gStepTicks: stepTicks,
                    gGravity: s.gravity.map(world),
                    gNeighbourCapacity: neighbourCapacity,
                    gViscosity: Math.round(this.mViscosity * kForceCoefficientUnits),
                },
            );
            let src = velocityA,
                dst = velocityB;
            for (let iteration = 0; iteration <= s.pressureIterations; iteration++) {
                dispatch(
                    "measureCompression",
                    { gNeighbours: neighbours, gProjection: projection, gVelocityIn: src, gCorrection: correction },
                    {
                        gDensityProjection: Number(iteration > 0),
                        gNeighbourCapacity: neighbourCapacity,
                        gSmoothing: smoothing,
                        gStepTicks: stepTicks,
                        gRestDensity: Math.round(s.restDensity * kDensityUnits),
                        gPressure: Math.round(Math.min(s.pressure / 1000, 0.75) * 256),
                    },
                );
                dispatch("projectVelocity", {
                    gNeighbours: neighbours,
                    gProjection: projection,
                    gVelocityIn: src,
                    gVelocityOut: dst,
                    gCorrection: correction,
                }, { gNeighbourCapacity: neighbourCapacity });
                [src, dst] = [dst, src];
            }
            dispatch(
                "advanceProjected",
                { gState: state, gVelocityIn: src, gProjection: projection },
                {
                    gBeginStep: Number(substep === 0),
                    gWallRestitution: Math.round(1000 * s.wallRestitution),
                    gGateOpen: Number(this.mGateOpen),
                    gStepTicks: stepTicks,
                    gGateX: world(s.gateX),
                    gLow: s.low.map(world),
                    gHigh: s.high.map(world),
                },
            );
        }
    }

    private kernel(entry: Kernel): ComputePass {
        let pass = this.mKernels.get(entry);
        if (!pass) {
            pass = ComputePass.create(this.device, {
                path: kShader,
                csEntry: entry,
                defines: {
                    DFSPH: Number(this.mSettings.dfsph),
                    ...(entry === "buildProjection" && this.mSettings.cubicKernel && { CUBIC_DFSPH: 1 }),
                },
            });
            this.mKernels.set(entry, pass);
        }
        return pass;
    }
}

registerRenderPass(kName, (device, properties) => new SPHLiquid(device, properties), {
    desc: "Fixed-step three-dimensional SPH with timed gate and viscosity changes",
});
