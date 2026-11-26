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

const kName = "SmokeFireGrid";
const kShader = "RenderPasses/Physics/SmokeFireGrid.cs.slang";
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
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
        windInletCenter: reader.vector3("windInletCenter", [0, 0, 0], -1000, 1000),
        windInletHalfSize: reader.vector3("windInletHalfSize", [0, 0, 0], 0, 1000),
        buoyancy: reader.number("buoyancy", 0.018, 0, 0.1),
        cooling: reader.number("cooling", 1.2, 0, 20),
        dissipation: reader.number("dissipation", 0.35, 0, 20),
        ignition: reader.number("ignition", 40, 0, 1000),
        burnRate: reader.number("burnRate", 4, 0, 30),
    };
    reader.rejectUnknown();
    if (dims[0] * dims[1] * dims[2] > 64 * 1024)
        throw new Error("SmokeFireGrid supports up to 65,536 cells.");
    if (settings.radius < settings.cellSize)
        throw new Error("SmokeFireGrid source radius needs to be at least one cell wide.");
    const high = settings.low.map((value, axis) => value + dims[axis]! * settings.cellSize);
    if (settings.source.some((value, axis) => value < settings.low[axis]! || value > high[axis]!))
        throw new Error("SmokeFireGrid source must be inside the domain.");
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
type Kernel = "clearCells" | "injectForces" | "measureDivergence" | "relaxPressure" | "applyPressure" | "advect";

/** A bounded 3D fixed-step Stable Fluids solver with closed walls and a timed smoke/heat/fuel source. */
export class SmokeFireGrid extends RenderPass implements PhysicsStepPass {
    private readonly settings: ReturnType<typeof readSettings>;
    private readonly timeline = new FixedStepTimeline();
    private readonly actions = new PhysicsActions<SmokeAction>(this.timeline);
    private readonly passes = new Map<Kernel, ComputePass>();
    private readonly count: number;
    private requestedStep = 0;
    private cells?: Buffer;
    private domain?: Buffer;
    private source?: Buffer;
    private enabled: boolean;
    private wind: Vector3;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.settings = readSettings(properties);
        const { dims, enabled, wind } = this.settings;
        this.count = dims[0] * dims[1] * dims[2];
        this.enabled = enabled;
        this.wind = wind;
    }

    override getProperties(): Properties {
        const { dims: [width, height, depth], ...settings } = this.settings;
        return new Properties(structuredClone({ width, height, depth, ...settings }));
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
        const { kind, ...fields } = readAction(value);
        const reader = new PropertyReader(kName, new Properties(fields as Record<string, PropertyValue>));
        if (kind === "wind" && fields.velocity !== undefined) {
            const velocity = reader.vector3("velocity", [0, 0, 0], -5, 5);
            reader.rejectUnknown();
            this.actions.add(step, { kind, velocity });
        } else if (kind === "emitter" && fields.enabled !== undefined) {
            const enabled = reader.boolean("enabled", false);
            reader.rejectUnknown();
            this.actions.add(step, { kind, enabled });
        } else {
            throw new Error("SmokeFireGrid: use 'wind' with a velocity or 'emitter' with an enabled flag.");
        }
    }

    temporalState() {
        return { step: this.timeline.completedStep, enabled: this.enabled, wind: [...this.wind] };
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const cellBytes = this.count * kSmokeCellBytes;
        reflection.addOutput("cells", "Face velocities and smoke, temperature, fuel, burn rate").rawBuffer(cellBytes).bindFlags(kStorage);
        reflection.addOutput("domain", "Dimensions, origin and cell spacing").rawBuffer(kSmokeDomainBytes).bindFlags(kStorage);
        reflection.addOutput("source", "Actual source position and radius in metres").rawBuffer(16).bindFlags(kStorage);
        reflection.addInternal("forced", "State after applying the source and forces").rawBuffer(cellBytes).bindFlags(kStorage);
        reflection.addInternal("projected", "Pressure-projected state").rawBuffer(cellBytes).bindFlags(kStorage);
        reflection.addInternal("divergence", "Face flux imbalance").rawBuffer(4 * this.count).bindFlags(kStorage);
        reflection.addInternal("pressureA", "First pressure iterate").rawBuffer(4 * this.count).bindFlags(kStorage);
        reflection.addInternal("pressureB", "Second pressure iterate").rawBuffer(4 * this.count).bindFlags(kStorage);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const cells = data.getBuffer("cells")!;
        const domain = data.getBuffer("domain")!;
        const source = data.getBuffer("source")!;
        const settings = this.settings;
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
        this.timeline.advanceTo(this.requestedStep, () => {
            this.enabled = settings.enabled;
            this.wind = settings.wind;
            this.dispatch(context, "clearCells", { gOutCells: cells });
        }, (step) => {
            for (const action of this.actions.at(step)) {
                if (action.kind === "wind") this.wind = action.velocity;
                else this.enabled = action.enabled;
            }
            this.advance(context, data, cells);
        });
    }

    private advance(context: RenderContext, data: RenderData, cells: Buffer): void {
        const settings = this.settings;
        const forced = data.getBuffer("forced")!;
        const projected = data.getBuffer("projected")!;
        const divergence = data.getBuffer("divergence")!;
        let pressureIn = data.getBuffer("pressureA")!;
        let pressureOut = data.getBuffer("pressureB")!;
        this.dispatch(context, "injectForces", { gInCells: cells, gOutCells: forced }, {
            gSource: settings.source, gRadius: settings.radius, gEnabled: Number(this.enabled),
            gSourceVelocity: settings.sourceVelocity, gWind: this.wind,
            gPrescribedSource: Number(settings.prescribedSource), gSourceDensity: settings.sourceDensity,
            gWindInletCenter: settings.windInletCenter, gWindInletHalfSize: settings.windInletHalfSize,
            gSmokeRate: settings.smokeRate, gHeatRate: settings.heatRate, gFuelRate: settings.fuelRate,
            gBuoyancy: settings.buoyancy, gCooling: settings.cooling, gDissipation: settings.dissipation,
            gIgnition: settings.ignition, gBurnRate: settings.burnRate,
        });
        this.dispatch(context, "measureDivergence", {
            gInCells: forced, gWriteDivergence: divergence, gOutPressure: pressureIn,
        });
        for (let iteration = 0; iteration < settings.pressureIterations; iteration++) {
            this.dispatch(context, "relaxPressure", {
                gDivergence: divergence, gInPressure: pressureIn, gOutPressure: pressureOut,
            });
            [pressureIn, pressureOut] = [pressureOut, pressureIn];
        }
        this.dispatch(context, "applyPressure", { gInCells: forced, gInPressure: pressureIn, gOutCells: projected });
        this.dispatch(context, "advect", { gInCells: projected, gOutCells: cells });
    }

    private dispatch(
        context: RenderContext, entry: Kernel, buffers: Record<string, Buffer>, constants: Record<string, number | Vector3> = {},
    ): void {
        let pass = this.passes.get(entry);
        if (!pass) {
            pass = ComputePass.create(this.device, { path: kShader, csEntry: entry });
            this.passes.set(entry, pass);
        }
        const root = pass.getRootVar();
        const { dims, low, cellSize, stepSeconds } = this.settings;
        for (const [name, buffer] of Object.entries(buffers)) root[name] = buffer;
        for (const [name, value] of Object.entries({
            gDims: dims, gLow: low, gCellSize: cellSize, gStep: stepSeconds, ...constants,
        })) root["CB"]![name] = value;
        pass.execute(context, ...dims);
    }
}

registerRenderPass(kName, (device, properties) => new SmokeFireGrid(device, properties), {
    desc: "Fixed-step 3D smoke and fire with pressure projection, buoyancy and timed wind or emitter changes",
});
