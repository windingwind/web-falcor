/**
 * Graph-controlled ObjectEdit node (`ObjectEdit`, A429 / N6).
 *
 * Mirrors Blender Outliner / Object operations and Falcor's `LightEdit` op-list contract:
 * validates and applies persistent instance operations (`transform`, `set_visible`, `remove`,
 * `duplicate`, `add_primitive`) using stable object IDs (`scene:<idx>`, authored node names,
 * `user:<name>`) with synchronized raster draw-list, software-RT BVH, and emissive updates.
 *
 * Cleanly restored at outermost `RenderGraph.execute()` when removed or disabled.
 */
import {
    FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection, ResourceFormat,
    buildPrimitiveMesh, float3, float4x4, matrixFromQuat, matrixFromScaling, matrixFromTranslation,
    mulMat, normalizeQuat, quatFromEulerAngles, quatf, registerRenderPass,
    type CompileData, type Device, type PrimitiveKind, type PropertyValue, type RenderContext,
    type SceneMeshDesc,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "ObjectEdit";
const kDegToRad = Math.PI / 180;
const kTransformModes = ["Additive", "Replace"] as const;
const kPrimitives = ["Box", "Sphere", "Cylinder", "Plane"] as const;

export type ObjectTransformMode = (typeof kTransformModes)[number];

interface TransformFields {
    readonly translation?: readonly [number, number, number];
    readonly rotationEulerDeg?: readonly [number, number, number];
    readonly rotationQuat?: readonly [number, number, number, number];
    readonly scale?: readonly [number, number, number];
}

export type ObjectEditOp =
    | ({ readonly op: "transform"; readonly id: string; readonly mode: ObjectTransformMode } & TransformFields)
    | { readonly op: "set_visible"; readonly id: string; readonly visible: boolean }
    | { readonly op: "remove"; readonly id: string }
    | ({ readonly op: "duplicate"; readonly id: string; readonly sourceId: string; readonly materialIndex?: number } & TransformFields)
    | ({
        readonly op: "add_primitive";
        readonly id: string;
        readonly primitive: PrimitiveKind;
        readonly size: readonly [number, number, number];
        readonly segments: number;
        readonly materialIndex: number;
    } & TransformFields);

interface ObjectEditParams {
    enabled: boolean;
    operations: ObjectEditOp[];
}

function assertFiniteVec(v: unknown, len: number, label: string): number[] {
    if (!Array.isArray(v) || v.length !== len) throw new Error(`${label} must be a ${len}-element array`);
    const out: number[] = [];
    for (let i = 0; i < len; i++) {
        const n = v[i];
        if (typeof n !== "number" || !Number.isFinite(n)) throw new Error(`${label}[${i}] must be a finite number`);
        out.push(n);
    }
    return out;
}

function parseTransformFields(obj: Record<string, unknown>, label: string): TransformFields {
    if ("rotationEulerDeg" in obj && "rotationQuat" in obj) {
        throw new Error(`${label} cannot specify both 'rotationEulerDeg' and 'rotationQuat'`);
    }
    const translation = "translation" in obj
        ? (assertFiniteVec(obj["translation"], 3, `${label}.translation`) as [number, number, number])
        : undefined;
    const rotationEulerDeg = "rotationEulerDeg" in obj
        ? (assertFiniteVec(obj["rotationEulerDeg"], 3, `${label}.rotationEulerDeg`) as [number, number, number])
        : undefined;
    const rotationQuat = "rotationQuat" in obj
        ? (assertFiniteVec(obj["rotationQuat"], 4, `${label}.rotationQuat`) as [number, number, number, number])
        : undefined;
    const scale = "scale" in obj
        ? (assertFiniteVec(obj["scale"], 3, `${label}.scale`) as [number, number, number])
        : undefined;
    return {
        ...(translation !== undefined && { translation }),
        ...(rotationEulerDeg !== undefined && { rotationEulerDeg }),
        ...(rotationQuat !== undefined && { rotationQuat }),
        ...(scale !== undefined && { scale }),
    };
}

function composeTrsMatrix(f: TransformFields): float4x4 {
    const t = f.translation ? new float3(f.translation[0], f.translation[1], f.translation[2]) : new float3(0, 0, 0);
    const s = f.scale ? new float3(f.scale[0], f.scale[1], f.scale[2]) : new float3(1, 1, 1);
    let q = new quatf(0, 0, 0, 1);
    if (f.rotationQuat) {
        q = normalizeQuat(new quatf(f.rotationQuat[0], f.rotationQuat[1], f.rotationQuat[2], f.rotationQuat[3]));
    } else if (f.rotationEulerDeg) {
        q = quatFromEulerAngles(new float3(
            f.rotationEulerDeg[0] * kDegToRad,
            f.rotationEulerDeg[1] * kDegToRad,
            f.rotationEulerDeg[2] * kDegToRad,
        ));
    }
    return mulMat(matrixFromTranslation(t), mulMat(matrixFromQuat(q), matrixFromScaling(s)));
}

function assertUserId(id: unknown, label: string): string {
    if (typeof id !== "string" || !id.startsWith("user:") || id.length <= "user:".length) {
        throw new Error(`${label}.id must be a non-empty 'user:<name>' id, got ${JSON.stringify(id)}`);
    }
    return id;
}

function assertNonEmptyString(v: unknown, label: string): string {
    if (typeof v !== "string" || v.length === 0) throw new Error(`${label} must be a non-empty string`);
    return v;
}

function parseOperations(raw: unknown): ObjectEditOp[] {
    if (!Array.isArray(raw)) throw new Error("operations must be an array");
    return raw.map((item, idx) => {
        const label = `operations[${idx}]`;
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${label} must be an object`);
        }
        const obj = item as Record<string, unknown>;
        const op = obj["op"];
        switch (op) {
            case "transform": {
                const allowed = new Set(["op", "id", "mode", "translation", "rotationEulerDeg", "rotationQuat", "scale"]);
                for (const k of Object.keys(obj)) if (!allowed.has(k)) throw new Error(`${label} has unknown key '${k}'`);
                const id = assertNonEmptyString(obj["id"], `${label}.id`);
                const modeRaw = obj["mode"] ?? "Additive";
                if (modeRaw !== "Additive" && modeRaw !== "Replace") {
                    throw new Error(`${label}.mode must be Additive or Replace, got ${JSON.stringify(modeRaw)}`);
                }
                return { op: "transform", id, mode: modeRaw, ...parseTransformFields(obj, label) };
            }
            case "set_visible": {
                const allowed = new Set(["op", "id", "visible"]);
                for (const k of Object.keys(obj)) if (!allowed.has(k)) throw new Error(`${label} has unknown key '${k}'`);
                const id = assertNonEmptyString(obj["id"], `${label}.id`);
                if (typeof obj["visible"] !== "boolean") throw new Error(`${label}.visible must be a boolean`);
                return { op: "set_visible", id, visible: obj["visible"] };
            }
            case "remove": {
                const allowed = new Set(["op", "id"]);
                for (const k of Object.keys(obj)) if (!allowed.has(k)) throw new Error(`${label} has unknown key '${k}'`);
                const id = assertNonEmptyString(obj["id"], `${label}.id`);
                return { op: "remove", id };
            }
            case "duplicate": {
                const allowed = new Set(["op", "id", "sourceId", "materialIndex", "translation", "rotationEulerDeg", "rotationQuat", "scale"]);
                for (const k of Object.keys(obj)) if (!allowed.has(k)) throw new Error(`${label} has unknown key '${k}'`);
                const id = assertUserId(obj["id"], label);
                const sourceId = assertNonEmptyString(obj["sourceId"], `${label}.sourceId`);
                let materialIndex: number | undefined;
                if ("materialIndex" in obj) {
                    const m = obj["materialIndex"];
                    if (typeof m !== "number" || !Number.isInteger(m) || m < 0) {
                        throw new Error(`${label}.materialIndex must be a non-negative integer`);
                    }
                    materialIndex = m;
                }
                return {
                    op: "duplicate",
                    id,
                    sourceId,
                    ...(materialIndex !== undefined && { materialIndex }),
                    ...parseTransformFields(obj, label),
                };
            }
            case "add_primitive": {
                const allowed = new Set(["op", "id", "primitive", "size", "segments", "materialIndex", "translation", "rotationEulerDeg", "rotationQuat", "scale"]);
                for (const k of Object.keys(obj)) if (!allowed.has(k)) throw new Error(`${label} has unknown key '${k}'`);
                const id = assertUserId(obj["id"], label);
                const prim = obj["primitive"];
                if (typeof prim !== "string" || !(kPrimitives as readonly string[]).includes(prim)) {
                    throw new Error(`${label}.primitive must be one of ${kPrimitives.join(", ")}, got ${JSON.stringify(prim)}`);
                }
                let size: [number, number, number] = [1, 1, 1];
                if ("size" in obj) {
                    const s = obj["size"];
                    if (typeof s === "number" && Number.isFinite(s) && s > 0) size = [s, s, s];
                    else {
                        const v = assertFiniteVec(s, 3, `${label}.size`);
                        if (v[0]! <= 0 || v[1]! <= 0 || v[2]! <= 0) throw new Error(`${label}.size components must be > 0`);
                        size = [v[0]!, v[1]!, v[2]!];
                    }
                }
                const segmentsRaw = obj["segments"] ?? (prim === "Plane" ? 1 : 24);
                if (typeof segmentsRaw !== "number" || !Number.isInteger(segmentsRaw) || segmentsRaw < 1 || segmentsRaw > 128) {
                    throw new Error(`${label}.segments must be an integer in [1, 128]`);
                }
                const matIdxRaw = obj["materialIndex"] ?? 0;
                if (typeof matIdxRaw !== "number" || !Number.isInteger(matIdxRaw) || matIdxRaw < 0) {
                    throw new Error(`${label}.materialIndex must be a non-negative integer`);
                }
                return {
                    op: "add_primitive",
                    id,
                    primitive: prim as PrimitiveKind,
                    size,
                    segments: segmentsRaw,
                    materialIndex: matIdxRaw,
                    ...parseTransformFields(obj, label),
                };
            }
            default:
                throw new Error(`${label}.op must be transform, set_visible, remove, duplicate, or add_primitive; got ${JSON.stringify(op)}`);
        }
    });
}

function serializeOp(op: ObjectEditOp): Record<string, PropertyValue> {
    const tf = (o: TransformFields): Record<string, PropertyValue> => ({
        ...(o.translation !== undefined && { translation: [...o.translation] }),
        ...(o.rotationEulerDeg !== undefined && { rotationEulerDeg: [...o.rotationEulerDeg] }),
        ...(o.rotationQuat !== undefined && { rotationQuat: [...o.rotationQuat] }),
        ...(o.scale !== undefined && { scale: [...o.scale] }),
    });
    switch (op.op) {
        case "transform":
            return { op: op.op, id: op.id, mode: op.mode, ...tf(op) };
        case "set_visible":
            return { op: op.op, id: op.id, visible: op.visible };
        case "remove":
            return { op: op.op, id: op.id };
        case "duplicate":
            return {
                op: op.op,
                id: op.id,
                sourceId: op.sourceId,
                ...(op.materialIndex !== undefined && { materialIndex: op.materialIndex }),
                ...tf(op),
            };
        case "add_primitive":
            return {
                op: op.op,
                id: op.id,
                primitive: op.primitive,
                size: [...op.size],
                segments: op.segments,
                materialIndex: op.materialIndex,
                ...tf(op),
            };
    }
}

export class ObjectEdit extends RenderPass {
    private mParams: ObjectEditParams = {
        enabled: true,
        operations: [],
    };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const operations = reader.structured("operations", cur.operations, parseOperations);
        reader.rejectUnknown();
        this.mParams = { enabled, operations };
    }

    override getProperties(): Properties {
        return new Properties({
            enabled: this.mParams.enabled,
            operations: this.mParams.operations.map(serializeOp) as unknown as PropertyValue,
        });
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inState", "Optional upstream ObjectEdit state for deterministic chaining")
            .format(ResourceFormat.RGBA32Float)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "ObjectEdit ordering token (opCount, enabled, 0, 1)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float);
        return r;
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const scene = this.scene;
        const p = this.mParams;
        const out = data.getTexture("state");

        if (!p.enabled || p.operations.length === 0) {
            scene.restoreOwnedObjectEdits();
            if (out) context.clearTexture(out, [0, p.enabled ? 1 : 0, 0, 1]);
            return;
        }

        const baseMeshes = scene.getTriangleMeshSources();
        const matCount = scene.getMaterialCount();
        const addedMeshes: { readonly id: string; readonly mesh: SceneMeshDesc }[] = [];
        const userIndex = new Map<string, number>();
        const transforms = new Map<number, { readonly matrix: float4x4; readonly mode: ObjectTransformMode }>();
        const hidden = new Set<number>();
        const sigParts: string[] = [];

        const resolveId = (id: string): number[] => {
            if (id.startsWith("user:")) {
                const idx = userIndex.get(id);
                if (idx === undefined) throw new Error(`${kPassName}: unknown user object '${id}'`);
                return [idx];
            }
            return scene.resolveMeshTargetIndices(id, kPassName);
        };

        for (const op of p.operations) {
            switch (op.op) {
                case "add_primitive": {
                    if (userIndex.has(op.id)) throw new Error(`${kPassName}: duplicate user object id '${op.id}'`);
                    if (matCount > 0 && op.materialIndex >= matCount) {
                        throw new Error(`${kPassName}: materialIndex ${op.materialIndex} out of range [0, ${matCount - 1}]`);
                    }
                    const geom = buildPrimitiveMesh(op.primitive, op.size, op.segments);
                    const mesh: SceneMeshDesc = {
                        vertices: geom.vertices,
                        indices: new Uint32Array(geom.indices),
                        materialID: op.materialIndex,
                        transform: composeTrsMatrix(op),
                    };
                    const idx = baseMeshes.length + addedMeshes.length;
                    userIndex.set(op.id, idx);
                    addedMeshes.push({ id: op.id, mesh });
                    sigParts.push(`prim:${op.id}:${op.primitive}:${op.size.join(",")}:${op.segments}:${op.materialIndex}`);
                    break;
                }
                case "duplicate": {
                    if (userIndex.has(op.id)) throw new Error(`${kPassName}: duplicate user object id '${op.id}'`);
                    const srcIndices = resolveId(op.sourceId);
                    if (srcIndices.length !== 1) {
                        throw new Error(`${kPassName}: duplicate sourceId '${op.sourceId}' must resolve to a single mesh instance (resolved ${srcIndices.length})`);
                    }
                    const srcIdx = srcIndices[0]!;
                    const srcMesh = srcIdx < baseMeshes.length
                        ? baseMeshes[srcIdx]!
                        : addedMeshes[srcIdx - baseMeshes.length]!.mesh;
                    const materialID = op.materialIndex ?? srcMesh.materialID;
                    if (matCount > 0 && materialID >= matCount) {
                        throw new Error(`${kPassName}: materialIndex ${materialID} out of range [0, ${matCount - 1}]`);
                    }
                    const baseTransform = srcMesh.transform ?? float4x4.identity();
                    const delta = composeTrsMatrix(op);
                    const mesh: SceneMeshDesc = {
                        vertices: srcMesh.vertices,
                        indices: srcMesh.indices,
                        materialID,
                        transform: mulMat(delta, baseTransform),
                        ...(srcMesh.texCrd1 && { texCrd1: srcMesh.texCrd1 }),
                        ...(srcMesh.instanceMask !== undefined && { instanceMask: srcMesh.instanceMask }),
                    };
                    const idx = baseMeshes.length + addedMeshes.length;
                    userIndex.set(op.id, idx);
                    addedMeshes.push({ id: op.id, mesh });
                    sigParts.push(`dup:${op.id}:${srcIdx}:${materialID}`);
                    break;
                }
                case "transform": {
                    const mat = composeTrsMatrix(op);
                    for (const idx of resolveId(op.id)) {
                        transforms.set(idx, { matrix: mat, mode: op.mode });
                    }
                    break;
                }
                case "set_visible": {
                    for (const idx of resolveId(op.id)) {
                        if (op.visible) hidden.delete(idx);
                        else hidden.add(idx);
                    }
                    break;
                }
                case "remove": {
                    for (const idx of resolveId(op.id)) {
                        hidden.add(idx);
                    }
                    break;
                }
            }
        }

        scene.applyOwnedObjectEdits({
            transforms,
            hidden,
            addedMeshes,
            addedSignature: sigParts.join("|"),
        });

        if (out) context.clearTexture(out, [p.operations.length, 1, 0, 1]);
    }
}

registerRenderPass(kPassName, (device, properties) => new ObjectEdit(device, properties), {
    desc: "Validated runtime scene object operations (transform, set_visible, remove, duplicate, add_primitive) with stable IDs and BVH/raster sync.",
});
