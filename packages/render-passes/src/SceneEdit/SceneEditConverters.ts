/**
 * Converters from frozen v1 `ir.materials` / `ir.lighting` side arrays to D146 `MaterialEdit` / `LightEdit`
 * render-graph node chains (A223 Condition 4). One target/op per node, chained via `inState -> state`.
 */
import type { LightEditType } from "./LightEdit.js";

export interface ConvertedNodeSpec {
    readonly id: string;
    readonly type: "MaterialEdit" | "LightEdit";
    readonly properties: Record<string, unknown>;
}

export interface ConvertedChain {
    readonly nodes: readonly ConvertedNodeSpec[];
    readonly edges: readonly [string, string][];
    readonly tailPort?: string;
}

export interface LegacyMaterialEditOp {
    readonly index: number;
    readonly baseColor?: readonly [number, number, number, number] | readonly [number, number, number];
    readonly metallic?: number;
    readonly roughness?: number;
}

export interface LegacyLightingOp {
    readonly op: "add_light" | "set_light" | "remove_light" | "enable_light";
    readonly light_id?: string;
    readonly enabled?: boolean;
    readonly light?: Record<string, unknown>;
    readonly patch?: Record<string, unknown>;
}

const kTypeMap: Record<string, LightEditType> = {
    point: "Point",
    spot: "Spot",
    directional: "Directional",
    sun: "Sun",
    rectangle: "Rectangle",
    disc: "Disc",
    sphere: "Sphere",
    emissive: "Emissive",
    environment: "Environment",
};

/** Maps a legacy `ir.materials` array into a chained sequence of `MaterialEdit` render-graph nodes. */
export function convertMaterialEditsToNodes(
    edits: readonly LegacyMaterialEditOp[],
    prefix = "MaterialEdit",
): ConvertedChain {
    const nodes: ConvertedNodeSpec[] = [];
    const edges: [string, string][] = [];
    for (let i = 0; i < edits.length; i++) {
        const e = edits[i]!;
        const id = `${prefix}${i}`;
        const props: Record<string, unknown> = {
            targetMode: "Index",
            materialIndex: e.index,
            preserveTextures: true,
        };
        if (e.baseColor !== undefined) props["baseColor"] = [...e.baseColor];
        if (e.metallic !== undefined) props["metallic"] = e.metallic;
        if (e.roughness !== undefined) props["roughness"] = e.roughness;
        nodes.push({ id, type: "MaterialEdit", properties: props });
        if (i > 0) edges.push([`${nodes[i - 1]!.id}.state`, `${id}.inState`]);
    }
    return {
        nodes,
        edges,
        ...(nodes.length > 0 && { tailPort: `${nodes[nodes.length - 1]!.id}.state` }),
    };
}

function copyLightFields(src: Record<string, unknown>, dst: Record<string, unknown>): void {
    if (typeof src["type"] === "string") {
        const mapped = kTypeMap[src["type"].toLowerCase()];
        if (!mapped) throw new Error(`convertLightingOpsToNodes: unknown light type '${src["type"]}'`);
        dst["lightType"] = mapped;
    }
    if (src["enabled"] !== undefined) dst["active"] = src["enabled"];
    const directKeys = [
        "name", "intensity", "color", "colorTemperatureK", "castShadow", "position", "direction",
        "up", "size", "radius", "innerConeDeg", "outerConeDeg", "angularDiameterDeg", "rotationDeg", "groundColor",
    ];
    for (const k of directKeys) {
        if (src[k] !== undefined) dst[k] = Array.isArray(src[k]) ? [...src[k]] : src[k];
    }
    if (src["range"] !== undefined) {
        dst["range"] = src["range"] === null ? 0 : src["range"];
    }
}

/** Maps a legacy `ir.lighting` array into a chained sequence of `LightEdit` render-graph nodes. */
export function convertLightingOpsToNodes(
    ops: readonly LegacyLightingOp[],
    prefix = "LightEdit",
): ConvertedChain {
    const nodes: ConvertedNodeSpec[] = [];
    const edges: [string, string][] = [];
    for (let i = 0; i < ops.length; i++) {
        const op = ops[i]!;
        const id = `${prefix}${i}`;
        const props: Record<string, unknown> = {};
        if (op.op === "add_light") {
            const light = op.light ?? {};
            props["action"] = "Add";
            props["lightId"] = String(light["id"] ?? "");
            copyLightFields(light, props);
        } else if (op.op === "set_light") {
            props["action"] = "Set";
            props["lightId"] = String(op.light_id ?? "");
            copyLightFields(op.patch ?? {}, props);
        } else if (op.op === "remove_light") {
            props["action"] = "Remove";
            props["lightId"] = String(op.light_id ?? "");
        } else if (op.op === "enable_light") {
            props["action"] = "Enable";
            props["lightId"] = String(op.light_id ?? "");
            props["active"] = Boolean(op.enabled);
        } else {
            throw new Error(`convertLightingOpsToNodes: unknown op '${String((op as { op?: unknown }).op)}'`);
        }
        nodes.push({ id, type: "LightEdit", properties: props });
        if (i > 0) edges.push([`${nodes[i - 1]!.id}.state`, `${id}.inState`]);
    }
    return {
        nodes,
        edges,
        ...(nodes.length > 0 && { tailPort: `${nodes[nodes.length - 1]!.id}.state` }),
    };
}
