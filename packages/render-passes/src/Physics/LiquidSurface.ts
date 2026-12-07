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
import { splashsurfCases } from "./SplashsurfCases.js";
import { kLiquidParticleBytes, kMaxProjectedLiquidParticles } from "./SPHLiquid.js";

const kName = "LiquidSurface";
const kShader = "RenderPasses/Physics/LiquidSurface.cs.slang";
const kStorage = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;
const kTetrahedraPerCell = 6;
const kVerticesPerTetrahedron = 6;
const kSurfaceVertexBytes = 32;
const kMeshEdgeBytes = 48;
const kVerticesPerCube = 15;
const kEdgeNeighbours = 24;

function readSettings(properties: Properties) {
    const reader = new PropertyReader(kName, properties);
    const settings = {
        x: reader.integer("x", 16, 2, 48),
        y: reader.integer("y", 8, 2, 48),
        z: reader.integer("z", 8, 2, 48),
        origin: reader.vector3("origin", [-1.55, 0.02, -0.75], -1000, 1000),
        cellSize: reader.vector3("cellSize", [0.19, 0.15, 0.19], 0.01, 4),
        radius: reader.number("radius", 0.19, 0.02, 2),
        splashsurf: reader.boolean("splashsurf", false),
        meshReconstruction: reader.boolean("meshReconstruction", false),
        fluidDensity: reader.boolean("fluidDensity", false),
        positionIterations: reader.integer("positionIterations", 5, 0, 15),
        normalIterations: reader.integer("normalIterations", 4, 0, 15),
        meshRelaxation: reader.number("meshRelaxation", 0.62, 0, 1),
        featureNeighbours: reader.number("featureNeighbours", 5, 0.1, 64),
        featureMinWeight: reader.number("featureMinWeight", 0, 0, 1),
        iso: reader.number("iso", 0.6, 0.05, 32),
    };
    reader.rejectUnknown();
    if (settings.meshReconstruction && !settings.splashsurf)
        throw new Error("Cubic mesh reconstruction requires the splashsurf density field.");
    if (settings.fluidDensity && !settings.meshReconstruction)
        throw new Error("Fluid-only density requires cubic mesh reconstruction.");
    const limit = settings.meshReconstruction ? 6600 : 2700;
    if (settings.x * settings.y * settings.z > limit)
        throw new Error(`LiquidSurface supports at most ${limit} cells in this mode.`);
    if (!settings.meshReconstruction && Math.max(settings.x, settings.y, settings.z) > 24)
        throw new Error("Tetrahedral reconstruction supports at most 24 cells per axis.");
    return settings;
}

/** Fixed-slot liquid meshes with matching current and previous poses wherever the topology persists. */
export class LiquidSurface extends RenderPass {
    private mSettings: ReturnType<typeof readSettings>;
    private mBinSlabs: ComputePass | undefined;
    private mSample: ComputePass | undefined;
    private mExtract: ComputePass | undefined;
    private readonly mMeshPasses = new Map<string, ComputePass>();
    private mUploadedCases: Buffer | undefined;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mSettings = readSettings(properties);
    }

    override getProperties(): Properties {
        const { fluidDensity, ...settings } = this.mSettings;
        return new Properties(structuredClone({ ...settings, ...(fluidDensity && { fluidDensity }) }));
    }

    override setProperties(properties: Properties): void {
        const next = readSettings(new Properties({ ...this.getProperties().toJSON(), ...properties.toJSON() }));
        this.mSettings = next;
        this.mBinSlabs = undefined;
        this.mSample = undefined;
        this.mExtract = undefined;
        this.mMeshPasses.clear();
        this.mUploadedCases = undefined;
        this.requestRecompile();
    }

    override reflect(data: CompileData): RenderPassReflection {
        const s = this.mSettings;
        const r = new RenderPassReflection();
        const bytes = data.connectedResources?.getField("particles")?.width ?? kLiquidParticleBytes;
        if (bytes < kLiquidParticleBytes || bytes > kMaxProjectedLiquidParticles * kLiquidParticleBytes || bytes % kLiquidParticleBytes !== 0) {
            throw new Error(`LiquidSurface needs 1–${kMaxProjectedLiquidParticles} SPH particle records.`);
        }
        r.addInput("particles", "SPH particle state").rawBuffer(bytes).bindFlags(kStorage);
        r.addInternal("field", "Current and previous scalar fields")
            .rawBuffer((s.x + 1) * (s.y + 1) * (s.z + 1) * (s.splashsurf && !s.meshReconstruction ? 20 : 8))
            .bindFlags(kStorage);
        const words = Math.ceil(bytes / (kLiquidParticleBytes * 32));
        r.addInternal("slabs", "Particle candidates in each X slice")
            .rawBuffer(4 * (s.x + 1) * words)
            .bindFlags(kStorage);
        if (s.fluidDensity) {
            r.addInternal("fluidDensity", "Density of fluid neighbours at current and previous particle positions")
                .rawBuffer((bytes / kLiquidParticleBytes) * 8)
                .bindFlags(kStorage);
        }
        const cells = s.x * s.y * s.z;
        const slots = s.meshReconstruction ? kVerticesPerCube : kTetrahedraPerCell * kVerticesPerTetrahedron;
        r.addOutput("vertices", "Fixed triangle slots, with current and previous xyz and optional encoded normals")
            .rawBuffer(cells * slots * kSurfaceVertexBytes)
            .bindFlags(kStorage);
        if (s.meshReconstruction) {
            const edges = 3 * (s.x + 1) * (s.y + 1) * (s.z + 1);
            r.addInternal("caseTable", "Packed marching-cubes cases")
                .rawBuffer(splashsurfCases.byteLength)
                .bindFlags(kStorage);
            r.addInternal("cubeCases", "Current and prior cube cases")
                .rawBuffer(cells * 8)
                .bindFlags(kStorage);
            r.addInternal("neighbourCounts", "Weighted SPH neighbour counts")
                .rawBuffer((bytes / kLiquidParticleBytes) * 8)
                .bindFlags(kStorage);
            r.addInternal("adjacency", "Current and prior mesh neighbour indices")
                .rawBuffer(8 * edges * (1 + kEdgeNeighbours))
                .bindFlags(kStorage);
            r.addInternal("edgesA", "Shared mesh edges")
                .rawBuffer(edges * kMeshEdgeBytes)
                .bindFlags(kStorage);
            r.addInternal("edgesB", "Mesh smoothing scratch")
                .rawBuffer(edges * kMeshEdgeBytes)
                .bindFlags(kStorage);
        }
        return r;
    }

    override execute(ctx: RenderContext, data: RenderData): void {
        const particles = data.getBuffer("particles"),
            field = data.getBuffer("field"),
            surface = data.getBuffer("vertices");
        if (!particles || !field || !surface) return;
        const s = this.mSettings;
        const defines = { SPLASHSURF: Number(s.splashsurf), RECONSTRUCT_MESH: Number(s.meshReconstruction),
            ...(s.fluidDensity && { FLUID_SURFACE_DENSITY: 1 }) };
        const slabs = data.getBuffer("slabs")!;
        const particleCount = particles.size / kLiquidParticleBytes;
        const binSlabs = (this.mBinSlabs ??= ComputePass.create(this.device, {
            path: kShader,
            csEntry: "binSlabs",
            defines,
        }));
        this.bindSlabs(binSlabs, particles, slabs);
        binSlabs.execute(ctx, (s.x + 1) * Math.ceil(particleCount / 32));
        const fluidDensity = s.fluidDensity ? data.getBuffer("fluidDensity")! : undefined;
        if (fluidDensity) this.measureNeighbours(ctx, data, particles, slabs, fluidDensity);
        const sample = (this.mSample ??= ComputePass.create(this.device, {
            path: kShader,
            csEntry: "sampleDensity",
            defines,
        }));
        const sampleRoot = this.bindSlabs(sample, particles, slabs);
        sampleRoot["gField"] = field;
        if (fluidDensity) sampleRoot["gFluidDensity"] = fluidDensity;
        sampleRoot["CB"]!["gIso"] = s.iso;
        sample.execute(ctx, (s.x + 1) * (s.y + 1) * (s.z + 1));
        if (s.meshReconstruction) {
            this.mesh(ctx, data, particles, field, surface, slabs, fluidDensity);
            return;
        }
        const extract = (this.mExtract ??= ComputePass.create(this.device, {
            path: kShader,
            csEntry: "extract",
            defines,
        }));
        this.bindField(extract, field)["gSurface"] = surface;
        extract.execute(ctx, s.x * s.y * s.z * kTetrahedraPerCell);
    }

    private measureNeighbours(ctx: RenderContext, data: RenderData, particles: Buffer, slabs: Buffer,
        fluidDensity?: Buffer): void {
        const pass = this.meshPass("countNeighbours");
        const root = this.bindSlabs(pass, particles, slabs);
        root["gNeighbourCounts"] = data.getBuffer("neighbourCounts")!;
        if (fluidDensity) root["gWriteFluidDensity"] = fluidDensity;
        pass.execute(ctx, particles.size / kLiquidParticleBytes);
    }

    private mesh(
        ctx: RenderContext,
        data: RenderData,
        particles: Buffer,
        field: Buffer,
        surface: Buffer,
        slabs: Buffer,
        fluidDensity?: Buffer,
    ): void {
        const table = data.getBuffer("caseTable")!;
        const cases = data.getBuffer("cubeCases")!;
        const counts = data.getBuffer("neighbourCounts")!;
        const adjacency = data.getBuffer("adjacency")!;
        let front = data.getBuffer("edgesA")!;
        let back = data.getBuffer("edgesB")!;
        if (this.mUploadedCases !== table) {
            this.mUploadedCases = table;
            table.setBlob(splashsurfCases);
        }
        const s = this.mSettings;
        const cells = s.x * s.y * s.z;
        const edgeCount = 3 * (s.x + 1) * (s.y + 1) * (s.z + 1);
        if (!fluidDensity) this.measureNeighbours(ctx, data, particles, slabs);

        const classify = this.meshPass("classifyCubes");
        const classifyRoot = this.bindField(classify, field);
        classifyRoot["gCubeCases"] = cases;
        classify.execute(ctx, cells);

        const edgePass = this.meshPass("makeMeshEdges");
        const edgeRoot = this.bindSlabs(edgePass, particles, slabs);
        edgeRoot["gField"] = field;
        edgeRoot["gNeighbourCounts"] = counts;
        if (fluidDensity) edgeRoot["gFluidDensity"] = fluidDensity;
        edgeRoot["gEdgeTarget"] = front;
        edgeRoot["CB"]!["gFeatureMinWeight"] = s.featureMinWeight;
        edgeRoot["CB"]!["gFeatureNeighbours"] = s.featureNeighbours;
        edgePass.execute(ctx, edgeCount);

        const cache = this.meshPass("cacheAdjacency");
        const cacheRoot = cache.getRootVar();
        cacheRoot["gEdgeSource"] = front;
        cacheRoot["gCubeCases"] = cases;
        cacheRoot["gCaseTable"] = table;
        cacheRoot["gAdjacency"] = adjacency;
        cacheRoot["CB"]!["gCells"] = [s.x, s.y, s.z];
        cache.execute(ctx, edgeCount);

        const smooth = (entry: "smoothMeshPositions" | "sampleMeshNormals" | "smoothMeshNormals") => {
            const pass = this.meshPass(entry);
            const root = pass.getRootVar();
            const cb = root["CB"]!;
            cb["gCells"] = [s.x, s.y, s.z];
            root["gEdgeSource"] = front;
            root["gEdgeTarget"] = back;
            if (entry === "sampleMeshNormals") {
                this.bindSlabs(pass, particles, slabs);
                if (fluidDensity) root["gFluidDensity"] = fluidDensity;
            } else {
                root["gAdjacency"] = adjacency;
                if (entry === "smoothMeshPositions") cb["gMeshRelaxation"] = s.meshRelaxation;
            }
            pass.execute(ctx, edgeCount);
            [front, back] = [back, front];
        };
        for (let i = 0; i < s.positionIterations; ++i) smooth("smoothMeshPositions");
        smooth("sampleMeshNormals");
        for (let i = 0; i < s.normalIterations; ++i) smooth("smoothMeshNormals");

        const emit = this.meshPass("emitMesh");
        const emitRoot = emit.getRootVar();
        emitRoot["gEdgeSource"] = front;
        emitRoot["gCubeCases"] = cases;
        emitRoot["gCaseTable"] = table;
        emitRoot["gSurface"] = surface;
        const cb = emitRoot["CB"]!;
        cb["gCells"] = [s.x, s.y, s.z];
        cb["gOrigin"] = s.origin;
        cb["gCellSize"] = s.cellSize;
        emit.execute(ctx, cells);
    }

    private meshPass(csEntry: string): ComputePass {
        let pass = this.mMeshPasses.get(csEntry);
        if (!pass) {
            pass = ComputePass.create(this.device, {
                path: kShader,
                csEntry,
                defines: { SPLASHSURF: 1, RECONSTRUCT_MESH: 1,
                    ...(this.mSettings.fluidDensity && { FLUID_SURFACE_DENSITY: 1 }) },
            });
            this.mMeshPasses.set(csEntry, pass);
        }
        return pass;
    }

    private bindSlabs(pass: ComputePass, particles: Buffer, slabs: Buffer) {
        const s = this.mSettings;
        const root = pass.getRootVar();
        const cb = root["CB"]!;
        root["gParticles"] = particles;
        root["gSlabs"] = slabs;
        cb["gParticleCount"] = particles.size / kLiquidParticleBytes;
        cb["gRadius"] = s.radius;
        cb["gCells"] = [s.x, s.y, s.z];
        cb["gOrigin"] = s.origin;
        cb["gCellSize"] = s.cellSize;
        return root;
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
