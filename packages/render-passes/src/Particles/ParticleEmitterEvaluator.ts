/**
 * ParticleEmitterEvaluator: the GPU side of the emitter-binding hook. A pass that draws emitter-driven particles owns one
 * evaluator; each frame it evaluates every emitter slot at the explicit time into a record buffer (ParticleRecord in
 * ParticleEmitter.slang) that the pass's own kernels read. ParticleEmitterEvaluate.cs.slang holds the kernels and
 * ParticleEmitter.ts the model and its CPU reference.
 *
 * The records depend only on the settings (time and seeds included) and, for instance-bound emitters, on the bound
 * instance's current world matrix and triangles: there is no history, so any time can be evaluated in any order.
 */

import {
    Buffer,
    ComputePass,
    MemoryType,
    ResourceBindFlags,
    RuntimeError,
    type Device,
    type RenderContext,
    type Scene,
    type ShaderVar,
} from "@web-falcor/falcor";
import {
    EmitterShape,
    burstSeed,
    emitterClock,
    kMaximumBursts,
    kParticleRecordBytes,
    kWorldFrame,
    particleSlotCount,
    streamSlotCount,
    type ParticleEmitterSettings,
} from "./ParticleEmitter.js";

const kShaderFile = "RenderPasses/Particles/ParticleEmitterEvaluate.cs.slang";
const kRadiansPerDegree = Math.PI / 180;
// One float per triangle in the area / CDF buffer.
const kCdfBytesPerTriangle = 4;
// Burst ages and seeds are packed four per float4 / uint4 constant.
const kBurstsPerVector = 4;
const kStorageFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

/** Compute entry points of ParticleEmitterEvaluate.cs.slang, in frame order. */
enum Kernel {
    SurfaceAreas = "surfaceAreas",
    SurfacePrefix = "surfacePrefix",
    Evaluate = "evaluate",
}

/** Evaluates an emitter's particle records on the GPU; see the file comment. */
export class ParticleEmitterEvaluator {
    private readonly mKernels = new Map<Kernel, ComputePass>();
    /** Define key of the cached kernels (scene defines for bound emitters, empty otherwise). */
    private mDefinesKey = "";
    private mRecords: Buffer | null = null;
    private mTriangleCdf: Buffer | null = null;
    private mSlotCount = 0;

    constructor(
        private readonly mDevice: Device,
        private readonly mOwnerName: string,
    ) {}

    /** The record buffer of the last evaluate() (kParticleRecordBytes per slot), or null before the first one. */
    get records(): Buffer | null {
        return this.mRecords;
    }

    /** The per-triangle area prefix sums of the last MeshSurface evaluation (float per triangle), for tests. */
    get triangleCdf(): Buffer | null {
        return this.mTriangleCdf;
    }

    /** Slots evaluated by the last evaluate(). */
    get slotCount(): number {
        return this.mSlotCount;
    }

    /**
     * Evaluates every slot of `settings` at its time and returns the record buffer. Throws when the emitter is bound to
     * an instance that `scene` does not have (MeshSurface needs a triangle-mesh instance).
     */
    evaluate(context: RenderContext, scene: Scene | null, settings: ParticleEmitterSettings): Buffer {
        const slots = particleSlotCount(settings);
        const triangleCount = this.boundTriangleCount(scene, settings);
        this.allocate(slots, triangleCount);
        this.mSlotCount = slots;
        if (slots === 0) return this.mRecords!;

        const bound = settings.instance >= 0 ? scene : null;
        if (settings.shape === EmitterShape.MeshSurface && triangleCount > 0) {
            this.run(context, bound, Kernel.SurfaceAreas, settings, triangleCount, triangleCount);
            this.run(context, bound, Kernel.SurfacePrefix, settings, triangleCount, 1);
        }
        this.run(context, bound, Kernel.Evaluate, settings, triangleCount, slots);
        return this.mRecords!;
    }

    /** Triangles of the bound mesh instance (0 for other shapes); validates the binding against the scene. */
    private boundTriangleCount(scene: Scene | null, settings: ParticleEmitterSettings): number {
        if (settings.instance < 0) return 0;
        if (!scene) throw new RuntimeError(`${this.mOwnerName}: emitter bound to instance ${settings.instance} needs a scene`);
        if (settings.shape !== EmitterShape.MeshSurface) {
            if (settings.instance >= scene.getGeometryInstanceCount()) {
                throw new RuntimeError(
                    `${this.mOwnerName}: emitter instance ${settings.instance} is out of range (${scene.getGeometryInstanceCount()} instances)`,
                );
            }
            return 0;
        }
        // Triangle-mesh instances come first and draw i belongs to instance i.
        const draws = scene.getMeshDrawData().draws;
        const draw = draws[settings.instance];
        if (!draw) {
            throw new RuntimeError(
                `${this.mOwnerName}: MeshSurface instance ${settings.instance} is not a triangle-mesh instance (${draws.length} meshes)`,
            );
        }
        return draw.indexCount / 3;
    }

    private allocate(slots: number, triangles: number): void {
        const recordBytes = Math.max(slots, 1) * kParticleRecordBytes;
        if (!this.mRecords || this.mRecords.size !== recordBytes) this.mRecords = this.createBuffer(recordBytes, 16, "records");
        const cdfBytes = Math.max(triangles, 1) * kCdfBytesPerTriangle;
        if (!this.mTriangleCdf || this.mTriangleCdf.size !== cdfBytes) this.mTriangleCdf = this.createBuffer(cdfBytes, 4, "triangleCdf");
    }

    private createBuffer(size: number, structSize: number, name: string): Buffer {
        return new Buffer(this.mDevice, {
            size,
            structSize,
            bindFlags: kStorageFlags,
            memoryType: MemoryType.DeviceLocal,
            name: `${this.mOwnerName}::${name}`,
        });
    }

    private run(
        context: RenderContext,
        scene: Scene | null,
        kernel: Kernel,
        settings: ParticleEmitterSettings,
        triangleCount: number,
        threads: number,
    ): void {
        const pass = this.kernel(kernel, scene);
        const root = pass.getRootVar();
        const constants = root["CB"]!;
        bindParticleEmitter(constants["gEmitter"]!, settings, triangleCount);
        bindParticleMotion(constants["gMotion"]!, settings);
        constants["gInstance"] = Math.max(settings.instance, 0);
        if (scene) scene.bindShaderData(root);
        root["gTriangleCdf"] = this.mTriangleCdf!;
        root["gRecords"] = this.mRecords!;
        pass.execute(context, threads, 1);
    }

    /** The kernel, compiled with the scene defines for instance-bound emitters; rebuilt when the defines change. */
    private kernel(kernel: Kernel, scene: Scene | null): ComputePass {
        const defines = scene ? scene.getSceneDefines().addAll({ PARTICLE_EMITTER_SCENE: 1 }) : null;
        const key = defines ? defines.key() : "";
        if (key !== this.mDefinesKey) {
            this.mKernels.clear();
            this.mDefinesKey = key;
        }
        let pass = this.mKernels.get(kernel);
        if (!pass) {
            pass = ComputePass.create(
                this.mDevice,
                defines ? { path: kShaderFile, csEntry: kernel, defines } : { path: kShaderFile, csEntry: kernel },
            );
            this.mKernels.set(kernel, pass);
        }
        return pass;
    }
}

/** Fills a ParticleEmitterParams shader struct for `settings` at its time (frame = identity; bound instances override it). */
export function bindParticleEmitter(variable: ShaderVar, settings: ParticleEmitterSettings, triangleCount = 0): void {
    const clock = emitterClock(settings);
    const axisLength = Math.hypot(...settings.axis);
    const burstAges: number[][] = [];
    const burstSeeds: number[][] = [];
    for (let vector = 0; vector < kMaximumBursts / kBurstsPerVector; vector++) {
        const events = [0, 1, 2, 3].map((component) => vector * kBurstsPerVector + component);
        burstAges.push(events.map((event) => (event < clock.burstAges.length ? clock.burstAges[event]! : -1)));
        burstSeeds.push(events.map((event) => (event < settings.burstTimes.length ? burstSeed(settings, event) : 0)));
    }
    variable["shape"] = settings.shape;
    variable["streamSlots"] = streamSlotCount(settings);
    variable["burstCount"] = settings.burstCount;
    variable["burstEvents"] = settings.burstCount > 0 ? settings.burstTimes.length : 0;
    variable["seed"] = settings.seed;
    variable["newestIndex"] = clock.newestIndex;
    variable["phase"] = clock.phase;
    variable["inverseRate"] = settings.rate > 0 ? 1 / settings.rate : 0;
    variable["lifetime"] = settings.lifetime;
    variable["lifetimeVariation"] = settings.lifetimeVariation;
    variable["cosSpread"] = Math.cos(settings.spreadAngle * kRadiansPerDegree);
    variable["speed"] = settings.speed;
    variable["speedVariation"] = settings.speedVariation;
    variable["triangleCount"] = triangleCount;
    variable["position"] = [...settings.position];
    variable["boxHalfExtent"] = [...settings.boxHalfExtent];
    variable["axis"] = settings.axis.map((component) => component / axisLength);
    variable["frame0"] = [...kWorldFrame[0]];
    variable["frame1"] = [...kWorldFrame[1]];
    variable["frame2"] = [...kWorldFrame[2]];
    variable["burstAges"] = burstAges;
    variable["burstSeeds"] = burstSeeds;
}

/** Fills a ParticleMotionParams shader struct; render passes bind it to re-evaluate particle motion at other ages. */
export function bindParticleMotion(variable: ShaderVar, settings: ParticleEmitterSettings): void {
    variable["gravity"] = [...settings.gravity];
    variable["drag"] = settings.drag;
    variable["wind"] = [...settings.wind];
    variable["turbulence"] = settings.turbulence;
    variable["turbulenceFrequency"] = settings.turbulenceFrequency;
}
