/**
 * Graph-controlled 3D Sculpt brush deformation node (`Sculpt`, A429 / N6).
 *
 * Mirrors Blender Sculpt Mode topology-preserving 3D brushes (`Inflate`, `Grab`, `Flatten`,
 * `Pinch`, `Smooth`) with radial falloff curves, capsule/drag strokes, mirror symmetry, bounded
 * displacement, and smooth area-weighted normal/tangent recomputation.
 *
 * Publishes sculpted world-space vertex poses through `ConsistentDeformationStage`
 * (`Scene.setSculptVertexPoses`) and orders downstream geometry passes via `deformState`,
 * guaranteeing bit-identical geometry across GBufferRaster, CascadedShadowMap, motion vectors,
 * PathTracer BVH, and emissive lights. Restored automatically at outermost `RenderGraph.execute()`.
 */
import {
    FieldFlags, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags,
    ResourceFormat, evaluateSculptMesh, float4x4, readFrameClockState, registerRenderPass,
    type CompileData, type Device, type PropertyValue, type RenderContext,
    type SculptBrushKind, type SculptFalloffKind, type SculptStroke, type SculptSymmetryAxis,
    type StaticVertex, type float3,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "Sculpt";
const kBrushes = ["Inflate", "Grab", "Flatten", "Pinch", "Smooth"] as const;
const kFalloffs = ["Smooth", "Sphere", "Linear", "Sharp"] as const;
const kSymmetries = ["None", "X", "Y", "Z"] as const;

interface SculptParams {
    enabled: boolean;
    target: string;
    recomputeNormals: boolean;
    maxDisplacement: number;
    strengthScale: number;
    strokes: SculptStroke[];
}

function assertFiniteVec3(v: unknown, label: string): [number, number, number] {
    if (!Array.isArray(v) || v.length !== 3) throw new Error(`${label} must be a 3-element array`);
    const out: [number, number, number] = [0, 0, 0];
    for (let i = 0; i < 3; i++) {
        const n = v[i];
        if (typeof n !== "number" || !Number.isFinite(n)) throw new Error(`${label}[${i}] must be a finite number`);
        out[i] = n;
    }
    return out;
}

function parseEnum<T extends string>(v: unknown, allowed: readonly T[], label: string): T {
    if (typeof v !== "string" || !(allowed as readonly string[]).includes(v)) {
        throw new Error(`${label} must be one of ${allowed.join(", ")}, got ${JSON.stringify(v)}`);
    }
    return v as T;
}

function parseStrokes(raw: unknown): SculptStroke[] {
    if (!Array.isArray(raw)) throw new Error("strokes must be an array");
    const allowedKeys = new Set(["brush", "center", "end", "radius", "strength", "falloff", "direction", "symmetry"]);
    return raw.map((item, idx) => {
        const label = `strokes[${idx}]`;
        if (item === null || typeof item !== "object" || Array.isArray(item)) {
            throw new Error(`${label} must be an object`);
        }
        const obj = item as Record<string, unknown>;
        for (const k of Object.keys(obj)) {
            if (!allowedKeys.has(k)) throw new Error(`${label} has unknown key '${k}'`);
        }
        const brush = parseEnum<SculptBrushKind>(obj["brush"], kBrushes, `${label}.brush`);
        const center = assertFiniteVec3(obj["center"], `${label}.center`);
        const end = "end" in obj ? assertFiniteVec3(obj["end"], `${label}.end`) : undefined;
        const radius = obj["radius"];
        if (typeof radius !== "number" || !Number.isFinite(radius) || radius <= 0 || radius > 1e6) {
            throw new Error(`${label}.radius must be a finite number in (0, 1e6]`);
        }
        const strength = obj["strength"];
        if (typeof strength !== "number" || !Number.isFinite(strength) || Math.abs(strength) > 100) {
            throw new Error(`${label}.strength must be a finite number in [-100, 100]`);
        }
        const falloff = "falloff" in obj
            ? parseEnum<SculptFalloffKind>(obj["falloff"], kFalloffs, `${label}.falloff`)
            : "Smooth";
        const direction = "direction" in obj ? assertFiniteVec3(obj["direction"], `${label}.direction`) : undefined;
        if (brush === "Grab" && !direction && !end) {
            throw new Error(`${label}: Grab brush requires 'direction' or 'end'`);
        }
        const symmetry = "symmetry" in obj
            ? parseEnum<SculptSymmetryAxis>(obj["symmetry"], kSymmetries, `${label}.symmetry`)
            : "None";
        return {
            brush,
            center,
            ...(end !== undefined && { end }),
            radius,
            strength,
            falloff,
            ...(direction !== undefined && { direction }),
            symmetry,
        };
    });
}

export class SculptNode extends RenderPass {
    private mParams: SculptParams = {
        enabled: true,
        target: "All",
        recomputeNormals: true,
        maxDisplacement: 10.0,
        strengthScale: 1.0,
        strokes: [],
    };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const target = reader.structured("target", cur.target, (v) => {
            if (typeof v !== "string" || v.length === 0) throw new Error("target must be a non-empty string");
            return v;
        });
        const recomputeNormals = reader.boolean("recomputeNormals", cur.recomputeNormals);
        const maxDisplacement = reader.number("maxDisplacement", cur.maxDisplacement, 0, 1e6);
        const strengthScale = reader.number("strengthScale", cur.strengthScale, -100, 100);
        const strokes = reader.structured("strokes", cur.strokes, parseStrokes);
        reader.rejectUnknown();
        this.mParams = { enabled, target, recomputeNormals, maxDisplacement, strengthScale, strokes };
    }

    override getProperties(): Properties {
        return new Properties({
            enabled: this.mParams.enabled,
            target: this.mParams.target,
            recomputeNormals: this.mParams.recomputeNormals,
            maxDisplacement: this.mParams.maxDisplacement,
            strengthScale: this.mParams.strengthScale,
            strokes: this.mParams.strokes.map((s) => ({
                brush: s.brush,
                center: [...s.center],
                ...(s.end !== undefined && { end: [...s.end] }),
                radius: s.radius,
                strength: s.strength,
                falloff: s.falloff ?? "Smooth",
                ...(s.direction !== undefined && { direction: [...s.direction] }),
                symmetry: s.symmetry ?? "None",
            })) as unknown as PropertyValue,
        });
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("clock", "Optional FrameClock input (provides timestamp for animation/motion ordering)")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("inDeformState", "Optional upstream WorldBend / Sculpt / ObjectEdit ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("deformState", "Sculpt deformation ordering token (wire to GBufferRaster/PathTracer/CascadedShadowMap)")
            .format(ResourceFormat.RGBA8Unorm)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .texture2D(1, 1);
        return r;
    }

    override execute(_context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const p = this.mParams;
        if (!p.enabled || p.strokes.length === 0) return;

        const scene = this.scene;
        const clock = readFrameClockState(data, "clock", kPassName);
        const t = clock ? clock.sourceTime : 0;

        const scaledStrokes: SculptStroke[] = p.strengthScale === 1
            ? p.strokes
            : p.strokes.map((s) => ({ ...s, strength: s.strength * p.strengthScale }));

        const targets = scene.resolveMeshTargetIndices(p.target, kPassName);
        const meshes = scene.getActiveTriangleMeshes();
        const poses = new Map<number, { current: StaticVertex[]; previous: { position: float3 }[] }>();

        for (const meshIdx of targets) {
            const mesh = meshes[meshIdx];
            if (!mesh) continue;
            const worldMat = mesh.transform ?? float4x4.identity();
            const sculpted = evaluateSculptMesh(mesh.vertices, mesh.indices, worldMat, {
                strokes: scaledStrokes,
                recomputeNormals: p.recomputeNormals,
                maxDisplacement: p.maxDisplacement,
            });
            if (sculpted) {
                poses.set(meshIdx, {
                    current: sculpted,
                    previous: sculpted.map((v) => ({ position: v.position })),
                });
            }
        }

        if (poses.size > 0) {
            scene.markDeformationEditApplied(t);
            scene.setSculptVertexPoses(poses);
            scene.animate(t);
            scene.animate(t);
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new SculptNode(device, properties), {
    desc: "3D Sculpt brush deformation node (Inflate/Grab/Flatten/Pinch/Smooth) publishing poses via ConsistentDeformationStage.",
});
