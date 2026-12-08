/**
 * Graph-controlled GPU physics geometry write-back node (`PhysicsMeshWriteback`, A437).
 *
 * Replaces the driver's `v2r/physics-geometry.ts` side channel with an explicit render-graph node:
 * connects directly from a physics solver's raw buffer output (`RigidBodies.bodies`,
 * `XPBDCloth.vertices`, `XPBDSoftBody.vertices`, etc.) to `buffer`, writes solved current/previous
 * world-space vertices directly into `Scene::vertices` + `Scene::prevVertices` on the GPU, refits
 * the GPU ray-tracing BVH synchronously (`Scene.refitGpuPhysicsBvh()`), and emits `deformState` to
 * order downstream `GBufferRaster`, `VBufferRT`, `PathTracer`, and `CascadedShadowMap`.
 *
 * Pre-chain scene deformation state is captured and restored automatically at outermost
 * `RenderGraph.execute()` when the node is removed or disabled.
 */
import {
    Buffer,
    ComputePass,
    FieldFlags,
    FieldType,
    MemoryType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    readFrameClockState,
    registerRenderPass,
    type CompileData,
    type Device,
    type PropertyValue,
    type RenderContext,
    type Scene,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "PhysicsMeshWriteback";
const kShaderFile = "RenderPasses/Physics/PhysicsMeshWriteback.cs.slang";
const kMaxBindings = 32;
const kMaxStride = 64;
const kMaxBodyIndex = 31;

export interface PhysicsMeshBinding {
    readonly mesh: number;
    readonly stride: number;
    readonly previous?: number;
    readonly body?: number;
    readonly orientation?: readonly [number, number];
    readonly normalOct?: number;
}

export interface PhysicsMeshWritebackParams {
    enabled: boolean;
    bindings: PhysicsMeshBinding[];
    resetMotion: boolean;
}

const kDefaults: PhysicsMeshWritebackParams = {
    enabled: true,
    bindings: [],
    resetMotion: false,
};

const kBindingKeys = new Set(["mesh", "stride", "previous", "body", "orientation", "normalOct"]);

function parseBindings(raw: unknown): PhysicsMeshBinding[] {
    if (!Array.isArray(raw)) {
        throw new Error(`${kPassName}: 'bindings' must be an array of mesh pose binding objects.`);
    }
    if (raw.length > kMaxBindings) {
        throw new Error(`${kPassName}: 'bindings' may contain at most ${kMaxBindings} entries.`);
    }
    const seen = new Set<number>();
    return raw.map((item, idx) => {
        if (!item || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${kPassName}: bindings[${idx}] must be an object.`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (!kBindingKeys.has(k)) throw new Error(`${kPassName}: bindings[${idx}] has unknown key '${k}'.`);
        }
        const mesh = obj["mesh"];
        const stride = obj["stride"];
        if (typeof mesh !== "number" || !Number.isInteger(mesh) || mesh < 0) {
            throw new Error(`${kPassName}: bindings[${idx}].mesh must be a nonnegative integer.`);
        }
        if (seen.has(mesh)) {
            throw new Error(`${kPassName}: duplicate binding for mesh ${mesh}.`);
        }
        seen.add(mesh);
        if (typeof stride !== "number" || !Number.isInteger(stride) || stride < 3 || stride > kMaxStride) {
            throw new Error(`${kPassName}: bindings[${idx}].stride must be an integer in [3, ${kMaxStride}].`);
        }
        let previous: number | undefined;
        if (obj["previous"] !== undefined) {
            if (typeof obj["previous"] !== "number" || !Number.isInteger(obj["previous"]) || obj["previous"] < 3 || obj["previous"] + 3 > stride) {
                throw new Error(`${kPassName}: bindings[${idx}].previous must be an integer in [3, ${stride - 3}].`);
            }
            previous = obj["previous"];
        }
        let body: number | undefined;
        if (obj["body"] !== undefined) {
            if (typeof obj["body"] !== "number" || !Number.isInteger(obj["body"]) || obj["body"] < 0 || obj["body"] > kMaxBodyIndex) {
                throw new Error(`${kPassName}: bindings[${idx}].body must be an integer in [0, ${kMaxBodyIndex}].`);
            }
            body = obj["body"];
        }
        let orientation: [number, number] | undefined;
        if (obj["orientation"] !== undefined) {
            const o = obj["orientation"];
            if (
                body === undefined ||
                !Array.isArray(o) ||
                o.length !== 2 ||
                !o.every((v) => typeof v === "number" && Number.isInteger(v) && v >= 3 && v + 4 <= stride)
            ) {
                throw new Error(`${kPassName}: bindings[${idx}].orientation requires 'body' and two integer offsets in [3, ${stride - 4}].`);
            }
            orientation = [o[0] as number, o[1] as number];
        }
        let normalOct: number | undefined;
        if (obj["normalOct"] !== undefined) {
            if (
                body !== undefined ||
                typeof obj["normalOct"] !== "number" ||
                !Number.isInteger(obj["normalOct"]) ||
                obj["normalOct"] < 3 ||
                obj["normalOct"] >= stride
            ) {
                throw new Error(`${kPassName}: bindings[${idx}].normalOct requires per-vertex binding and an integer offset in [3, ${stride - 1}].`);
            }
            normalOct = obj["normalOct"];
        }
        return {
            mesh,
            stride,
            ...(previous !== undefined ? { previous } : {}),
            ...(body !== undefined ? { body } : {}),
            ...(orientation !== undefined ? { orientation } : {}),
            ...(normalOct !== undefined ? { normalOct } : {}),
        };
    });
}

interface LocalMeshBuffers {
    pos: Buffer;
    normal: Buffer;
    vertexCount: number;
}

export class PhysicsMeshWriteback extends RenderPass {
    private mScene: Scene | null = null;
    private p: PhysicsMeshWritebackParams = { ...kDefaults, bindings: [] };
    private cps: ComputePass[] = [];
    private localCache = new Map<number, LocalMeshBuffers>();
    private dummyVec4: Buffer | null = null;

    constructor(device: Device, properties: Properties = new Properties()) {
        super(device);
        this.setProperties(properties);
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.mScene = scene;
        this.localCache.clear();
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const next: PhysicsMeshWritebackParams = {
            enabled: reader.boolean("enabled", this.p.enabled),
            bindings: reader.structured("bindings", this.p.bindings, parseBindings),
            resetMotion: reader.boolean("resetMotion", this.p.resetMotion),
        };
        reader.rejectUnknown();
        this.p = next;
    }

    override getProperties(): Properties {
        return new Properties(structuredClone(this.p) as unknown as Record<string, PropertyValue>);
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const connBuf = compileData.connectedResources?.getField("buffer");
        const bufWidth = connBuf?.type_ === FieldType.RawBuffer ? connBuf.width : 0;
        r.addInput("buffer", "Physics solver raw output buffer (e.g. RigidBodies.bodies, XPBDCloth.vertices, XPBDSoftBody.vertices)")
            .rawBuffer(bufWidth)
            .bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("clock", "Optional FrameClock / HitStopClock / MultiClockShutter state (reads resetMotion on cuts)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inState", "Optional upstream deformation / PhysicsMeshWriteback ordering state")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("deformState", "Deformation ordering token (connect to GBufferRaster/VBufferRT/PathTracer/CascadedShadowMap.deformState)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        const conn = compileData.connectedResources?.getField("buffer");
        if (conn && conn.type_ !== FieldType.RawBuffer) {
            throw new RuntimeError(`${kPassName}: input 'buffer' must be a RawBuffer, got ${FieldType[conn.type_]}.`);
        }
    }

    private ensureDummyVec4(): Buffer {
        if (!this.dummyVec4) {
            this.dummyVec4 = new Buffer(this.device, {
                size: 16,
                structSize: 16,
                bindFlags: ResourceBindFlags.ShaderResource,
                memoryType: MemoryType.DeviceLocal,
                name: `${kPassName}::dummyVec4`,
            });
            this.dummyVec4.setBlob(new Float32Array([0, 0, 0, 0]));
        }
        return this.dummyVec4;
    }

    private ensureLocalBuffers(
        meshIdx: number,
        sourceVertices: readonly { position: { x: number; y: number; z: number }; normal: { x: number; y: number; z: number } }[],
    ): LocalMeshBuffers {
        const cached = this.localCache.get(meshIdx);
        if (cached && cached.vertexCount === sourceVertices.length) return cached;
        const n = sourceVertices.length;
        const posData = new Float32Array(n * 4);
        const normData = new Float32Array(n * 4);
        for (let i = 0; i < n; i++) {
            const v = sourceVertices[i]!;
            posData[4 * i] = v.position.x;
            posData[4 * i + 1] = v.position.y;
            posData[4 * i + 2] = v.position.z;
            normData[4 * i] = v.normal.x;
            normData[4 * i + 1] = v.normal.y;
            normData[4 * i + 2] = v.normal.z;
        }
        const pos = new Buffer(this.device, {
            size: Math.max(posData.byteLength, 16),
            structSize: 16,
            bindFlags: ResourceBindFlags.ShaderResource,
            memoryType: MemoryType.DeviceLocal,
            name: `${kPassName}::localPos_${meshIdx}`,
        });
        pos.setBlob(posData);
        const normal = new Buffer(this.device, {
            size: Math.max(normData.byteLength, 16),
            structSize: 16,
            bindFlags: ResourceBindFlags.ShaderResource,
            memoryType: MemoryType.DeviceLocal,
            name: `${kPassName}::localNorm_${meshIdx}`,
        });
        normal.setBlob(normData);
        const entry: LocalMeshBuffers = { pos, normal, vertexCount: n };
        this.localCache.set(meshIdx, entry);
        return entry;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const stateTex = rd.getTexture("deformState");
        if (stateTex) ctx.clearTexture(stateTex, [1, 1, 1, 1]);
        if (!this.p.enabled || !this.mScene || this.p.bindings.length === 0) return;

        const sourceBuf = rd.getBuffer("buffer");
        if (!sourceBuf) throw new RuntimeError(`${kPassName}: missing required 'buffer' input.`);
        const clock = readFrameClockState(rd, "clock", kPassName);
        const cut = this.p.resetMotion || Boolean(clock?.resetMotion);

        const prep = this.mScene.prepareGpuPhysicsWriteback(this.p.bindings.map((b) => b.mesh));
        const dummy = this.ensureDummyVec4();

        for (let bi = 0; bi < this.p.bindings.length; bi++) {
            const binding = this.p.bindings[bi]!;
            const cp = (this.cps[bi] ??= ComputePass.create(this.device, { path: kShaderFile }));
            const info = prep.meshInfos.get(binding.mesh)!;
            const recordBytes = binding.stride * 4;
            const validSize =
                binding.body === undefined
                    ? sourceBuf.size >= info.vertexCount * recordBytes
                    : sourceBuf.size >= (binding.body + 1) * recordBytes;
            if (!validSize) {
                throw new RuntimeError(
                    `${kPassName}: 'buffer' (${sourceBuf.size} B) is too small for mesh ${binding.mesh} (stride=${binding.stride}, verts=${info.vertexCount}, body=${binding.body ?? "none"}).`,
                );
            }
            const local = binding.body !== undefined ? this.ensureLocalBuffers(binding.mesh, info.sourceVertices) : null;
            const root = cp.getRootVar();
            const cb = root["CB"]!;
            cb["gVertexCount"] = info.vertexCount;
            cb["gVbOffset"] = info.vbOffset;
            cb["gStride"] = binding.stride;
            cb["gPrevOffset"] = binding.previous ?? 0;
            cb["gIsBody"] = binding.body !== undefined ? 1 : 0;
            cb["gBodyIndex"] = binding.body ?? 0;
            cb["gHasOrientation"] = binding.orientation ? 1 : 0;
            cb["gOrientCurOffset"] = binding.orientation ? binding.orientation[0] : 0;
            cb["gOrientPrevOffset"] = binding.orientation ? binding.orientation[1] : 0;
            cb["gHasNormalOct"] = binding.normalOct !== undefined ? 1 : 0;
            cb["gNormalOctOffset"] = binding.normalOct ?? 0;
            cb["gCut"] = cut ? 1 : 0;
            root["gSourceBuf"] = sourceBuf;
            root["gLocalPos"] = local ? local.pos : dummy;
            root["gLocalNormal"] = local ? local.normal : dummy;
            root["gSceneVertices"] = prep.vertices;
            root["gScenePrevVertices"] = prep.prevVertices;
            cp.execute(ctx, info.vertexCount, 1, 1);
        }

        this.mScene.refitGpuPhysicsBvh();
    }
}

registerRenderPass(kPassName, (device, properties) => new PhysicsMeshWriteback(device, properties), {
    desc: "GPU-resident write-back from a physics solver raw buffer into Scene mesh vertices + GPU BVH refit",
});
