/**
 * D146 unified item project schema (`v2r-project/1`).
 *
 * One self-contained project directory per item, identical across all tiers:
 *   project.json  — manifest (scene, dims, outputs, editableScope mechanism)
 *   scene/        — read-only scene script (.pyscene / .scene.js) + assets
 *   refs/         — read-only reference images (never same-scene renders; governed by ITEM_RULES.md)
 *   graph.ts      — visible TypeScript render graph exporting `buildGraph(ctx) -> RenderGraph`
 *   passes/       — optional custom RenderPass modules (<Name>.ts + <Name>.cs.slang) wired into graph.ts
 *   artifacts/    — per-run outputs (r00/, r01/, ...): rendered PNGs, inspect previews, run.json
 *
 * Scopes are pure mechanisms (`params_only`, `graph`, `graph_and_passes`); which scope a difficulty
 * tier uses is configured per item in `project.json` on the item side (never hard-coded here).
 */
import type { Device, RenderGraph, Scene } from "@web-falcor/falcor";

export const kProjectSchemaVersion = "v2r-project/1" as const;

export type EditableScopeMode = "params_only" | "graph" | "graph_and_passes";

export const kEditableScopeModes: readonly EditableScopeMode[] = [
    "params_only",
    "graph",
    "graph_and_passes",
];

export interface EditableScopePolicy {
    readonly mode: EditableScopeMode;
    /** Optional allowlist of pass IDs whose parameters may be edited (used with `params_only`). */
    readonly editablePassIds?: readonly string[];
    /** Optional allowlist of specific `PassId.param` entries that may be edited (used with `params_only`). */
    readonly editableParams?: readonly string[];
    /** Optional allowlist of node types permitted in `graph.ts` (explicitly listing a camera/geometry node opts it in). */
    readonly allowedNodeTypes?: readonly string[];
    /** Optional explicit denylist of node types (omitted => default-denied camera/geometry nodes minus `allowedNodeTypes`). */
    readonly deniedNodeTypes?: readonly string[];
    /** Optional allowlist of filenames under `passes/` (e.g. `["MyPass.ts", "MyPass.cs.slang"]`). */
    readonly allowedPassFiles?: readonly string[];
    /** Optional budget on numeric literals in editable files (anti-pixel-copying guard). */
    readonly maxEmbeddedNumbers?: number;
}

export interface ProjectManifest {
    readonly schema: typeof kProjectSchemaVersion;
    readonly id: string;
    readonly scene: string;
    readonly width: number;
    readonly height: number;
    readonly frameRate: number;
    readonly frames: readonly number[];
    readonly outputs: readonly string[];
    readonly refs: readonly string[];
    readonly editableScope: EditableScopePolicy;
    readonly description?: string;
}

/** Runtime context passed to `graph.ts`'s `buildGraph(ctx)` export. */
export interface ProjectGraphContext {
    readonly device: Device;
    readonly scene: Scene;
    readonly width: number;
    readonly height: number;
    readonly frameIndex: number;
    readonly frameRate: number;
}

export type ProjectGraphBuilder = (ctx: ProjectGraphContext) => RenderGraph;

const kManifestKeys = new Set([
    "schema",
    "id",
    "scene",
    "width",
    "height",
    "frameRate",
    "frames",
    "outputs",
    "refs",
    "editableScope",
    "description",
]);

const kScopeKeys = new Set([
    "mode",
    "editablePassIds",
    "editableParams",
    "allowedNodeTypes",
    "deniedNodeTypes",
    "allowedPassFiles",
    "maxEmbeddedNumbers",
]);

const kPortPattern = /^[A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]*$/;

function assertPlainObject(val: unknown, label: string): Record<string, unknown> {
    if (typeof val !== "object" || val === null || Array.isArray(val)) {
        throw new Error(`project.json: ${label} must be a JSON object`);
    }
    return val as Record<string, unknown>;
}

function rejectUnknownKeys(obj: Record<string, unknown>, allowed: ReadonlySet<string>, label: string): void {
    const unknown = Object.keys(obj).filter((k) => !allowed.has(k));
    if (unknown.length > 0) {
        throw new Error(`project.json: unknown key(s) in ${label}: ${unknown.join(", ")}`);
    }
}

function assertSafeRelativePath(val: unknown, label: string, requiredPrefix?: string): string {
    if (typeof val !== "string" || val.trim().length === 0) {
        throw new Error(`project.json: ${label} must be a non-empty relative path`);
    }
    const normalized = val.replace(/\\/g, "/");
    if (normalized.startsWith("/") || /^[A-Za-z]:/.test(normalized)) {
        throw new Error(`project.json: ${label} must be a relative path, got '${val}'`);
    }
    const segments = normalized.split("/");
    if (segments.some((s) => s === ".." || s === "." || s === "")) {
        throw new Error(`project.json: ${label} contains disallowed path segment: '${val}'`);
    }
    if (requiredPrefix && !normalized.startsWith(requiredPrefix)) {
        throw new Error(`project.json: ${label} must live under '${requiredPrefix}', got '${val}'`);
    }
    return normalized;
}

function assertPositiveInt(val: unknown, label: string, min = 1, max = 16384): number {
    if (typeof val !== "number" || !Number.isInteger(val) || val < min || val > max) {
        throw new Error(`project.json: ${label} must be an integer in [${min}, ${max}], got ${JSON.stringify(val)}`);
    }
    return val;
}

function assertPositiveNumber(val: unknown, label: string, min = 1e-3, max = 1000): number {
    if (typeof val !== "number" || !Number.isFinite(val) || val < min || val > max) {
        throw new Error(`project.json: ${label} must be a finite number in [${min}, ${max}], got ${JSON.stringify(val)}`);
    }
    return val;
}

export function parseEditableScope(raw: unknown): EditableScopePolicy {
    const obj = assertPlainObject(raw, "editableScope");
    rejectUnknownKeys(obj, kScopeKeys, "editableScope");

    const mode = obj["mode"];
    if (typeof mode !== "string" || !(kEditableScopeModes as readonly string[]).includes(mode)) {
        throw new Error(
            `project.json: editableScope.mode must be one of ${kEditableScopeModes.join(", ")}, got ${JSON.stringify(mode)}`,
        );
    }

    let editablePassIds: string[] | undefined;
    if (obj["editablePassIds"] !== undefined) {
        if (!Array.isArray(obj["editablePassIds"]) || obj["editablePassIds"].some((x) => typeof x !== "string" || !x.trim())) {
            throw new Error("project.json: editableScope.editablePassIds must be an array of non-empty strings");
        }
        editablePassIds = [...(obj["editablePassIds"] as string[])];
    }

    let editableParams: string[] | undefined;
    if (obj["editableParams"] !== undefined) {
        if (!Array.isArray(obj["editableParams"])) {
            throw new Error("project.json: editableScope.editableParams must be an array of 'PassId.param' strings");
        }
        editableParams = (obj["editableParams"] as unknown[]).map((p, i) => {
            if (typeof p !== "string" || !kPortPattern.test(p)) {
                throw new Error(`project.json: editableScope.editableParams[${i}] must be 'PassId.param', got ${JSON.stringify(p)}`);
            }
            return p;
        });
    }

    let allowedNodeTypes: string[] | undefined;
    if (obj["allowedNodeTypes"] !== undefined) {
        if (!Array.isArray(obj["allowedNodeTypes"]) || obj["allowedNodeTypes"].some((x) => typeof x !== "string" || !x.trim())) {
            throw new Error("project.json: editableScope.allowedNodeTypes must be an array of non-empty strings");
        }
        allowedNodeTypes = [...(obj["allowedNodeTypes"] as string[])];
    }

    let deniedNodeTypes: string[] | undefined;
    if (obj["deniedNodeTypes"] !== undefined) {
        if (!Array.isArray(obj["deniedNodeTypes"]) || obj["deniedNodeTypes"].some((x) => typeof x !== "string" || !x.trim())) {
            throw new Error("project.json: editableScope.deniedNodeTypes must be an array of non-empty strings");
        }
        deniedNodeTypes = [...(obj["deniedNodeTypes"] as string[])];
    }

    let allowedPassFiles: string[] | undefined;
    if (obj["allowedPassFiles"] !== undefined) {
        if (!Array.isArray(obj["allowedPassFiles"])) {
            throw new Error("project.json: editableScope.allowedPassFiles must be an array of filenames");
        }
        allowedPassFiles = (obj["allowedPassFiles"] as unknown[]).map((f, i) => {
            const safe = assertSafeRelativePath(f, `editableScope.allowedPassFiles[${i}]`);
            if (safe.includes("/")) {
                throw new Error(`project.json: editableScope.allowedPassFiles[${i}] must be a filename under passes/, got '${safe}'`);
            }
            return safe;
        });
    }

    let maxEmbeddedNumbers: number | undefined;
    if (obj["maxEmbeddedNumbers"] !== undefined) {
        maxEmbeddedNumbers = assertPositiveInt(obj["maxEmbeddedNumbers"], "editableScope.maxEmbeddedNumbers", 1, 100000);
    }

    return {
        mode: mode as EditableScopeMode,
        ...(editablePassIds !== undefined ? { editablePassIds } : {}),
        ...(editableParams !== undefined ? { editableParams } : {}),
        ...(allowedNodeTypes !== undefined ? { allowedNodeTypes } : {}),
        ...(deniedNodeTypes !== undefined ? { deniedNodeTypes } : {}),
        ...(allowedPassFiles !== undefined ? { allowedPassFiles } : {}),
        ...(maxEmbeddedNumbers !== undefined ? { maxEmbeddedNumbers } : {}),
    };
}

export function parseProjectManifest(raw: unknown): ProjectManifest {
    const obj = assertPlainObject(raw, "manifest");
    rejectUnknownKeys(obj, kManifestKeys, "manifest");

    if (obj["schema"] !== kProjectSchemaVersion) {
        throw new Error(`project.json: schema must be '${kProjectSchemaVersion}', got ${JSON.stringify(obj["schema"])}`);
    }

    const id = obj["id"];
    if (typeof id !== "string" || !/^[A-Za-z0-9._-]{1,128}$/.test(id)) {
        throw new Error(`project.json: id must match /^[A-Za-z0-9._-]{1,128}$/, got ${JSON.stringify(id)}`);
    }

    const scene = assertSafeRelativePath(obj["scene"], "scene", "scene/");
    const width = assertPositiveInt(obj["width"], "width", 1, 8192);
    const height = assertPositiveInt(obj["height"], "height", 1, 8192);
    const frameRate = obj["frameRate"] === undefined ? 24 : assertPositiveNumber(obj["frameRate"], "frameRate", 1e-3, 1000);

    let frames: number[] = [0];
    if (obj["frames"] !== undefined) {
        if (!Array.isArray(obj["frames"]) || obj["frames"].length === 0) {
            throw new Error("project.json: frames must be a non-empty array of non-negative integers");
        }
        frames = (obj["frames"] as unknown[]).map((f, i) => assertPositiveInt(f, `frames[${i}]`, 0, 1_000_000));
    }

    if (!Array.isArray(obj["outputs"]) || obj["outputs"].length === 0) {
        throw new Error("project.json: outputs must be a non-empty array of 'PassId.port' strings");
    }
    const outputs = (obj["outputs"] as unknown[]).map((o, i) => {
        if (typeof o !== "string" || !kPortPattern.test(o)) {
            throw new Error(`project.json: outputs[${i}] must be 'PassId.port', got ${JSON.stringify(o)}`);
        }
        return o;
    });

    let refs: string[] = [];
    if (obj["refs"] !== undefined) {
        if (!Array.isArray(obj["refs"])) {
            throw new Error("project.json: refs must be an array of relative paths under 'refs/'");
        }
        refs = (obj["refs"] as unknown[]).map((r, i) => assertSafeRelativePath(r, `refs[${i}]`, "refs/"));
    }

    const editableScope = parseEditableScope(obj["editableScope"]);

    let description: string | undefined;
    if (obj["description"] !== undefined) {
        if (typeof obj["description"] !== "string") {
            throw new Error("project.json: description must be a string");
        }
        description = obj["description"];
    }

    return {
        schema: kProjectSchemaVersion,
        id,
        scene,
        width,
        height,
        frameRate,
        frames,
        outputs,
        refs,
        editableScope,
        ...(description !== undefined ? { description } : {}),
    };
}
