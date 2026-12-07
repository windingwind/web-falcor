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

const kName = "SmokeFireGrid";
const kShader = "RenderPasses/Physics/SmokeFireGrid.cs.slang";
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
const kFineFactor = 2;
const kFloat4Bytes = 16;
const kMaximumDetailedCells = 56 * 1024;
/** Two float4s: face velocities and padding, then density, excess temperature, fuel and burn rate. */
export const kSmokeCellBytes = 32;
/** Unsigned grid dimensions, then world-space domain minimum and cubic cell size. */
export const kSmokeDomainBytes = 32;

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const dims: Vector3 = [
        reader.integer("width", 24, 4, 64),
        reader.integer("height", 32, 4, 64),
        reader.integer("depth", 20, 4, 64),
    ];
    const settings = {
        dims,
        low: reader.vector3("low", [-0.6, 0, -0.5], -1000, 1000),
        cellSize: reader.number("cellSize", 0.05, 0.01, 1),
        stepSeconds: reader.number("stepSeconds", 1 / 60, 1 / 240, 1 / 24),
        pressureIterations: reader.integer("pressureIterations", 24, 4, 80),
        source: reader.vector3("source", [0, 0.16, 0], -1000, 1000),
        radius: reader.number("radius", 0.09, 0.01, 10),
        enabled: reader.boolean("enabled", true),
        smokeRate: reader.number("smokeRate", 2.4, 0, 50),
        heatRate: reader.number("heatRate", 220, 0, 20000),
        fuelRate: reader.number("fuelRate", 0, 0, 50),
        sourceVelocity: reader.vector3("sourceVelocity", [0, 0.2, 0], -5, 5),
        wind: reader.vector3("wind", [0, 0, 0], -5, 5),
        prescribedSource: reader.boolean("prescribedSource", false),
        sourceDensity: reader.number("sourceDensity", 1, 0, 20),
        inletSurfaceBand: reader.number("inletSurfaceBand", 0, 0, 2),
        sourceTemperatureOffset: reader.number("sourceTemperatureOffset", 0, -500, 2000),
        mantaflowStep: reader.boolean("mantaflowStep", false),
        pressureCg: reader.boolean("pressureCg", false),
        secondOrderAdvection: reader.boolean("secondOrderAdvection", false),
        densityBuoyancy: reader.number("densityBuoyancy", 0, -20, 20),
        windInletCenter: reader.vector3("windInletCenter", [0, 0, 0], -1000, 1000),
        windInletHalfSize: reader.vector3("windInletHalfSize", [0, 0, 0], 0, 1000),
        buoyancy: reader.number("buoyancy", 0.018, 0, 0.1),
        cooling: reader.number("cooling", 1.2, 0, 20),
        dissipation: reader.number("dissipation", 0.35, 0, 20),
        ignition: reader.number("ignition", 40, 0, 1000),
        burnRate: reader.number("burnRate", 4, 0, 30),
        vorticity: reader.number("vorticity", 0, 0, 12),
        detailStrength: reader.number("detailStrength", 0, 0, 2),
        detailSeed: reader.integer("detailSeed", 839, 0, 0xffffffff),
    };
    reader.rejectUnknown();
    const maximumCells = settings.detailStrength > 0 ? kMaximumDetailedCells : 64 * 1024;
    if (dims[0] * dims[1] * dims[2] > maximumCells)
        throw new Error(`SmokeFireGrid supports up to ${maximumCells} base cells in this mode.`);
    if (settings.radius < settings.cellSize)
        throw new Error("SmokeFireGrid source radius needs to be at least one cell wide.");
    const high = settings.low.map((value, axis) => value + dims[axis]! * settings.cellSize);
    if (settings.source.some((value, axis) => value < settings.low[axis]! || value > high[axis]!))
        throw new Error("SmokeFireGrid source must be inside the domain.");
    if (settings.secondOrderAdvection && !settings.mantaflowStep) {
        throw new Error("Second-order smoke transport requires the Mantaflow step order.");
    }
    if (settings.windInletHalfSize.some((value) => value > 0)) {
        if (settings.windInletHalfSize.some((size, axis) => size === 0 ||
            settings.windInletCenter[axis]! - size < settings.low[axis]! ||
            settings.windInletCenter[axis]! + size > high[axis]!)) {
            throw new Error("SmokeFireGrid wind inlet must have positive extents and fit inside the domain.");
        }
    }
    return settings;
}

type SmokeAction =
    | { kind: "wind"; velocity: Vector3 }
    | { kind: "emitter"; enabled: boolean };
type Kernel =
    | "clearCells" | "measureCurl" | "publishDetail" | "injectForces" | "emitMedium" | "referenceForces"
    | "measureDivergence" | "relaxPressure" | "applyPressure" | "advect" | "correctAdvection"
    | "initCg" | "cgMatrixProduct" | "cgResidualDot" | "cgReduceDot" | "cgUpdate" | "cgDirection";
const kCgThreads = 128;

/** A bounded 3D fixed-step Stable Fluids solver with closed walls and a timed smoke/heat/fuel source. */
export class SmokeFireGrid extends RenderPass implements PhysicsStepPass {
    private settings: ReturnType<typeof readSettings>;
    private readonly timeline = new FixedStepTimeline();
    private readonly actions = new PhysicsActions<SmokeAction>(this.timeline);
    private propertyActions: PhysicsActionSpec[] = [];
    private readonly passes = new Map<Kernel, ComputePass>();
    private count: number;
    private requestedStep = 0;
    private cells?: Buffer;
    private domain?: Buffer;
    private source?: Buffer;
    private fine?: Buffer;
    private publishedDetailStep: number | undefined;
    private enabled: boolean;
    private wind: Vector3;

    constructor(device: Device, properties: Properties) {
        super(device);
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        this.settings = readSettings(rest);
        const { dims, enabled, wind } = this.settings;
        this.count = dims[0] * dims[1] * dims[2];
        this.enabled = enabled;
        this.wind = wind;
        if (hasActions) {
            const parsed = parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v));
            this.propertyActions = parsed.specs;
            this.actions.replaceAll(parsed.entries);
        }
    }

    private parseActionValue(value: unknown): SmokeAction {
        const { kind, ...fields } = readAction(value);
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        if (kind === "wind" && fields.velocity !== undefined) {
            const velocity = reader.vector3("velocity", [0, 0, 0], -5, 5);
            reader.rejectUnknown();
            return { kind, velocity };
        }
        if (kind === "emitter" && fields.enabled !== undefined) {
            const enabled = reader.boolean("enabled", false);
            reader.rejectUnknown();
            return { kind, enabled };
        }
        throw new Error("SmokeFireGrid: use 'wind' with a velocity or 'emitter' with an enabled flag.");
    }

    override getProperties(): Properties {
        const { dims: [width, height, depth], vorticity, detailStrength, detailSeed, ...settings } = this.settings;
        return new Properties(structuredClone({
            width, height, depth, ...settings,
            ...(vorticity > 0 && { vorticity }),
            ...(detailStrength > 0 && { detailStrength }),
            ...((detailStrength > 0 || detailSeed !== 839) && { detailSeed }),
            ...(this.propertyActions.length > 0 && { actions: this.propertyActions }),
        }) as unknown as Record<string, PropertyValue>);
    }

    override setProperties(properties: Properties): void {
        const { hasActions, actionsRaw, rest } = extractActionsProperty(properties);
        const { actions: _prevActions, ...curRest } = this.getProperties().toJSON();
        const next = readSettings(new Properties({ ...curRest, ...rest.toJSON() }));
        const parsedActions = hasActions
            ? parsePhysicsActionsProperty(kName, actionsRaw, (v) => this.parseActionValue(v))
            : null;
        this.settings = next;
        const { dims, enabled, wind } = next;
        this.count = dims[0] * dims[1] * dims[2];
        this.enabled = enabled;
        this.wind = wind;
        if (parsedActions) {
            this.propertyActions = parsedActions.specs;
            this.actions.replaceAll(parsedActions.entries);
        }
        this.cells = undefined;
        this.domain = undefined;
        this.source = undefined;
        this.fine = undefined;
        this.publishedDetailStep = undefined;
        this.passes.clear();
        this.timeline.invalidate();
        this.requestRecompile();
    }

    setTime(time: number): void {
        this.setPhysicsStep(physicsStepAtTime(time, this.settings.stepSeconds));
    }

    get physicsStepSeconds(): number {
        return this.settings.stepSeconds;
    }

    setPhysicsStep(step: number): void {
        this.requestedStep = boundedPhysicsStep(step);
    }

    schedulePhysicsAction(step: number, value: unknown): void {
        this.actions.add(step, this.parseActionValue(value));
    }

    temporalState() {
        return { step: this.timeline.completedStep, enabled: this.enabled, wind: [...this.wind] };
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        addPhysicsClockInput(reflection);
        const cellBytes = this.count * kSmokeCellBytes;
        reflection.addOutput("cells", "Face velocities and smoke, temperature, fuel, burn rate").rawBuffer(cellBytes).bindFlags(kStorage);
        reflection.addOutput("domain", "Dimensions, origin and cell spacing").rawBuffer(kSmokeDomainBytes).bindFlags(kStorage);
        reflection.addOutput("source", "Actual source position and radius in metres").rawBuffer(16).bindFlags(kStorage);
        reflection.addInternal("forced", "State after applying the source and forces").rawBuffer(cellBytes).bindFlags(kStorage);
        reflection.addInternal("projected", "Transported or pressure-projected state").rawBuffer(cellBytes).bindFlags(kStorage);
        if (this.settings.secondOrderAdvection) {
            reflection.addInternal("corrected", "Second-order transported state").rawBuffer(cellBytes).bindFlags(kStorage);
        }
        reflection.addInternal("divergence", "Face flux imbalance").rawBuffer(4 * this.count).bindFlags(kStorage);
        reflection.addInternal("pressureA", "First pressure iterate").rawBuffer(4 * this.count).bindFlags(kStorage);
        if (this.settings.pressureCg) {
            reflection.addInternal("residual", "Pressure residual").rawBuffer(4 * this.count).bindFlags(kStorage);
            reflection.addInternal("direction", "Conjugate search direction").rawBuffer(4 * this.count).bindFlags(kStorage);
            reflection.addInternal("product", "Laplacian times the search direction").rawBuffer(4 * this.count).bindFlags(kStorage);
            reflection.addInternal("dotParts", "Fixed-order workgroup dot products")
                .rawBuffer(4 * Math.ceil(this.count / kCgThreads)).bindFlags(kStorage);
            reflection.addInternal("dotValues", "Two residual dot products and one direction dot product")
                .rawBuffer(12).bindFlags(kStorage);
        } else {
            reflection.addInternal("pressureB", "Second pressure iterate").rawBuffer(4 * this.count).bindFlags(kStorage);
        }
        if (this.settings.vorticity > 0)
            reflection.addInternal("curl", "Vorticity vector and magnitude").rawBuffer(kFloat4Bytes * this.count)
                .bindFlags(kStorage);
        if (this.settings.detailStrength > 0) {
            const baseBytes = kFloat4Bytes * this.count;
            reflection.addInternal("flowA", "Advected noise coordinates on even steps").rawBuffer(baseBytes)
                .bindFlags(kStorage);
            reflection.addInternal("flowB", "Advected noise coordinates on odd steps").rawBuffer(baseBytes)
                .bindFlags(kStorage);
            reflection.addOutput("fine", "Double-density display medium: smoke, K above ambient, fuel and burn rate")
                .rawBuffer(baseBytes * kFineFactor ** 3).bindFlags(kStorage);
        }
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const cells = data.getBuffer("cells")!;
        const domain = data.getBuffer("domain")!;
        const source = data.getBuffer("source")!;
        const settings = this.settings;
        const flow = settings.detailStrength > 0 ? [data.getBuffer("flowA")!, data.getBuffer("flowB")!] : undefined;
        if (domain !== this.domain) {
            this.domain = domain;
            const bytes = new ArrayBuffer(kSmokeDomainBytes);
            new Uint32Array(bytes, 0, 4).set(settings.dims);
            new Float32Array(bytes, 16, 4).set([...settings.low, settings.cellSize]);
            domain.setBlob(new Uint8Array(bytes));
        }
        if (source !== this.source) {
            this.source = source;
            source.setBlob(new Float32Array([...settings.source, settings.radius]));
        }
        if (cells !== this.cells) {
            this.cells = cells;
            this.timeline.invalidate();
        }
        const targetStep = resolvePhysicsStep(data, kName, this.requestedStep, settings.stepSeconds);
        this.timeline.advanceTo(targetStep, () => {
            this.enabled = settings.enabled;
            this.wind = settings.wind;
            this.publishedDetailStep = undefined;
            if (flow) {
                context.clearBuffer(flow[0]!);
                context.clearBuffer(flow[1]!);
            }
            this.dispatch(context, "clearCells", { gOutCells: cells });
        }, (step) => {
            for (const action of this.actions.at(step)) {
                if (action.kind === "wind") this.wind = action.velocity;
                else this.enabled = action.enabled;
            }
            this.advance(context, data, cells, flow, step);
        });
        if (flow) {
            const fine = data.getBuffer("fine")!;
            if (this.fine !== fine || this.publishedDetailStep !== this.requestedStep) {
                this.dispatch(context, "publishDetail", {
                    gInCells: cells, gInFlow: flow[this.requestedStep % 2]!, gFineMedium: fine,
                }, { gDetailStrength: settings.detailStrength, gDetailSeed: settings.detailSeed },
                   settings.dims.map((n) => n * kFineFactor) as Vector3);
                this.fine = fine;
                this.publishedDetailStep = this.requestedStep;
            }
        }
    }

    private advance(
        context: RenderContext, data: RenderData, cells: Buffer, flow: Buffer[] | undefined, step: number,
    ): void {
        const settings = this.settings;
        const forced = data.getBuffer("forced")!;
        const projected = data.getBuffer("projected")!;
        const divergence = data.getBuffer("divergence")!;
        let pressure = data.getBuffer("pressureA")!;
        const curl = settings.vorticity > 0 ? data.getBuffer("curl")! : undefined;
        const applyForce = (entry: "injectForces" | "referenceForces", input: Buffer, constants: Record<string, number | Vector3>) => {
            if (curl) this.dispatch(context, "measureCurl", { gInCells: input, gWriteCurl: curl });
            this.dispatch(context, entry, { gInCells: input, gOutCells: forced, ...(curl && { gCurl: curl }) },
                { ...constants, ...(curl && { gVorticity: settings.vorticity }) });
        };
        const advect = (input: Buffer, output: Buffer) => this.dispatch(context, "advect", {
            gInCells: input, gOutCells: output,
            ...(flow && { gInFlow: flow[(step - 1) % 2]!, gOutFlow: flow[step % 2]! }),
        });
        const sourceConstants = {
            gSource: settings.source, gRadius: settings.radius, gEnabled: Number(this.enabled),
            gSourceVelocity: settings.sourceVelocity, gWind: this.wind,
            gPrescribedSource: Number(settings.prescribedSource), gSourceDensity: settings.sourceDensity,
            gInletSurfaceBand: settings.inletSurfaceBand, gSourceTemperatureOffset: settings.sourceTemperatureOffset,
            gWindInletCenter: settings.windInletCenter, gWindInletHalfSize: settings.windInletHalfSize,
            gSmokeRate: settings.smokeRate, gHeatRate: settings.heatRate, gFuelRate: settings.fuelRate,
            gBuoyancy: settings.buoyancy, gDensityBuoyancy: settings.densityBuoyancy,
            gCooling: settings.cooling, gDissipation: settings.dissipation,
            gIgnition: settings.ignition, gBurnRate: settings.burnRate,
        };
        if (settings.mantaflowStep) {
            this.dispatch(context, "emitMedium", { gInCells: cells, gOutCells: forced }, sourceConstants);
            advect(forced, projected);
            let transported = projected;
            if (settings.secondOrderAdvection) {
                transported = data.getBuffer("corrected")!;
                this.dispatch(context, "correctAdvection", {
                    gInCells: forced, gAdvectedCells: projected, gOutCells: transported,
                });
            }
            applyForce("referenceForces", transported, sourceConstants);
        } else {
            applyForce("injectForces", cells, sourceConstants);
        }
        this.dispatch(context, "measureDivergence", {
            gInCells: forced, gWriteDivergence: divergence, gOutPressure: pressure,
        });
        if (settings.pressureCg) {
            this.solvePressureCg(context, data, pressure, divergence);
        } else {
            let next = data.getBuffer("pressureB")!;
            for (let iteration = 0; iteration < settings.pressureIterations; iteration++) {
                this.dispatch(context, "relaxPressure", {
                    gDivergence: divergence, gInPressure: pressure, gOutPressure: next,
                });
                [pressure, next] = [next, pressure];
            }
        }
        this.dispatch(context, "applyPressure", {
            gInCells: forced, gInPressure: pressure, gOutCells: settings.mantaflowStep ? cells : projected,
        });
        if (!settings.mantaflowStep) {
            advect(projected, cells);
        }
    }

    private solvePressureCg(context: RenderContext, data: RenderData, pressure: Buffer, divergence: Buffer): void {
        const buffers = {
            gResidual: data.getBuffer("residual")!,
            gDirection: data.getBuffer("direction")!,
            gProduct: data.getBuffer("product")!,
            gDotParts: data.getBuffer("dotParts")!,
            gDotValues: data.getBuffer("dotValues")!,
        };
        const groupCount = Math.ceil(this.count / kCgThreads);
        const run = (entry: Kernel, used: readonly (keyof typeof buffers)[], slot = 0, threads = this.count,
                     extra: Record<string, Buffer> = {}) => {
            const selected = Object.fromEntries(used.map((name) => [name, buffers[name]]));
            this.dispatch(context, entry, { ...selected, ...extra },
                { gCgCount: this.count, gCgGroups: groupCount, gCgSlot: slot }, [threads, 1, 1]);
        };
        const measureResidual = (slot: number) => {
            run("cgResidualDot", ["gResidual", "gDotParts"]);
            run("cgReduceDot", ["gDotParts", "gDotValues"], slot, 1);
        };
        run("initCg", ["gResidual", "gDirection"], 0, this.count, { gDivergence: divergence });
        measureResidual(0);
        for (let iteration = 0; iteration < this.settings.pressureIterations; iteration++) {
            const current = iteration % 2;
            run("cgMatrixProduct", ["gDirection", "gProduct", "gDotParts"]);
            run("cgReduceDot", ["gDotParts", "gDotValues"], 2, 1);
            run("cgUpdate", ["gResidual", "gDirection", "gProduct", "gDotValues"], current,
                this.count, { gOutPressure: pressure });
            measureResidual(1 - current);
            run("cgDirection", ["gResidual", "gDirection", "gDotValues"], current);
        }
    }

    private dispatch(
        context: RenderContext, entry: Kernel, buffers: Record<string, Buffer>, constants: Record<string, number | Vector3> = {},
        dispatchSize: Vector3 = this.settings.dims,
    ): void {
        let pass = this.passes.get(entry);
        if (!pass) {
            pass = ComputePass.create(this.device, {
                path: kShader, csEntry: entry,
                defines: {
                    ...(this.settings.vorticity > 0 && { SMOKE_VORTICITY: 1 }),
                    ...(this.settings.detailStrength > 0 && { SMOKE_DETAIL: 1 }),
                },
            });
            this.passes.set(entry, pass);
        }
        const root = pass.getRootVar();
        const { dims, low, cellSize, stepSeconds } = this.settings;
        for (const [name, buffer] of Object.entries(buffers)) root[name] = buffer;
        for (const [name, value] of Object.entries({
            gDims: dims, gLow: low, gCellSize: cellSize, gStep: stepSeconds, ...constants,
        })) root["CB"]![name] = value;
        pass.execute(context, ...dispatchSize);
    }
}

registerRenderPass(kName, (device, properties) => new SmokeFireGrid(device, properties), {
    desc: "Fixed-step 3D smoke and fire with pressure projection, buoyancy and timed wind or emitter changes",
});
