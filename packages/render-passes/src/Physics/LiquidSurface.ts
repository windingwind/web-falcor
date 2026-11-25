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
import { PropertyReader } from "../Utils/PropertyReader.js";
import { kLiquidParticleBytes } from "./SPHLiquid.js";

const kName = "LiquidSurface";
const kShader = "RenderPasses/Physics/LiquidSurface.cs.slang";
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
const kTetrahedraPerCell = 6;
const kVerticesPerTetrahedron = 6;
const kSurfaceVertexBytes = 32;

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const settings = {
        x: reader.integer("x", 16, 2, 24),
        y: reader.integer("y", 8, 2, 24),
        z: reader.integer("z", 8, 2, 24),
        origin: reader.vector3("origin", [-1.55, 0.02, -0.75], -1000, 1000),
        cellSize: reader.vector3("cellSize", [0.19, 0.15, 0.19], 0.01, 4),
        radius: reader.number("radius", 0.19, 0.02, 2),
        splashsurf: reader.boolean("splashsurf", false),
        iso: reader.number("iso", 0.6, 0.05, 32),
    };
    reader.rejectUnknown();
    if (settings.x * settings.y * settings.z > 2700) throw new Error("LiquidSurface supports at most 2,700 cells.");
    return settings;
}

/** Deterministic marching tetrahedra. Unused triangle slots are collapsed, with no artificial motion on a topology change. */
export class LiquidSurface extends RenderPass {
    private readonly mSettings: ReturnType<typeof readSettings>;
    private mSample: ComputePass | undefined;
    private mExtract: ComputePass | undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSettings = readSettings(properties);
    }

    override getProperties(): Properties {
        return new Properties(structuredClone(this.mSettings));
    }

    override reflect(data: CompileData): RenderPassReflection {
        const s = this.mSettings;
        const r = new RenderPassReflection();
        const bytes = data.connectedResources?.getField("particles")?.width ?? kLiquidParticleBytes;
        if (bytes < kLiquidParticleBytes || bytes > 1024 * kLiquidParticleBytes || bytes % kLiquidParticleBytes !== 0) {
            throw new Error("LiquidSurface needs 1–1,024 SPH particle records.");
        }
        r.addInput("particles", "SPH particle state").rawBuffer(bytes).bindFlags(kStorage);
        r.addInternal("field", "Current and previous scalar fields")
            .rawBuffer((s.x + 1) * (s.y + 1) * (s.z + 1) * (s.splashsurf ? 20 : 8))
            .bindFlags(kStorage);
        r.addOutput("vertices", "Fixed triangle slots, with current and previous xyz and optional encoded normals")
            .rawBuffer(s.x * s.y * s.z * kTetrahedraPerCell * kVerticesPerTetrahedron * kSurfaceVertexBytes)
            .bindFlags(kStorage);
        return r;
    }

    override execute(ctx: RenderContext, data: RenderData): void {
        const particles = data.getBuffer("particles"),
            field = data.getBuffer("field"),
            surface = data.getBuffer("vertices");
        if (!particles || !field || !surface) return;
        const s = this.mSettings;
        const defines = { SPLASHSURF: Number(s.splashsurf) };
        const sample = (this.mSample ??= ComputePass.create(this.device, { path: kShader, csEntry: "sampleDensity", defines }));
        const extract = (this.mExtract ??= ComputePass.create(this.device, {
            path: kShader,
            csEntry: "extract",
            defines,
        }));
        const sampleRoot = this.bindField(sample, field);
        sampleRoot["gParticles"] = particles;
        sampleRoot["CB"]!["gParticleCount"] = particles.size / kLiquidParticleBytes;
        sampleRoot["CB"]!["gRadius"] = s.radius;
        sampleRoot["CB"]!["gIso"] = s.iso;
        sample.execute(ctx, (s.x + 1) * (s.y + 1) * (s.z + 1));
        this.bindField(extract, field)["gSurface"] = surface;
        extract.execute(ctx, s.x * s.y * s.z * kTetrahedraPerCell);
    }

    private bindField(pass: ComputePass, field: Buffer) {
        const s = this.mSettings;
        const root = pass.getRootVar();
        root["gField"] = field;
        const cb = root["CB"]!;
        cb["gCells"] = [s.x, s.y, s.z];
        cb["gOrigin"] = s.origin;
        cb["gCellSize"] = s.cellSize;
        return root;
    }
}
registerRenderPass(kName, (device, properties) => new LiquidSurface(device, properties), {
    desc: "Extract a replayable triangle surface from current and previous SPH positions",
});
