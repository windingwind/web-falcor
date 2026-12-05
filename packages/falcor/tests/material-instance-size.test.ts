/**
 * A211 guard: every material instance fits the any-value slot IMaterialInstance reserves for it
 * (FALCOR_MATERIAL_INSTANCE_SIZE, set in Scene.getSceneDefines). A larger instance does not produce a Slang diagnostic:
 * the WGSL backend silently emits no entry point for the programs that dispatch over material instances (path tracers,
 * VBufferRT), which happened in A211 phase 2 (StandardMaterialInstance grew from 252 B to 280 B).
 *
 * The size is the any-value packing of the struct's fields (4-byte units: every scalar and vector component takes
 * 4 bytes; nested structs are packed field by field), computed from the shader sources: the WebFalcor overrides first,
 * then upstream Falcor. A struct or type the parser cannot resolve fails the test instead of being skipped.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = path.dirname(fileURLToPath(import.meta.url));
const kOverrides = path.resolve(here, "../shaders/WebFalcor/Overrides");
const kWebFalcor = path.resolve(here, "../shaders/WebFalcor");
const kUpstream = path.resolve(here, "../../../Falcor/Source/Falcor");
const kScene = path.resolve(here, "../src/Scene/Scene.ts");

/** Material instance types and the files that define them (relative to a shader root). */
const kInstances: [string, string][] = [
    ["StandardMaterialInstance", "Rendering/Materials/StandardMaterialInstance.slang"],
];

const kScalarBytes: Record<string, number> = { float: 4, uint: 4, int: 4, bool: 4, float16_t: 4, half: 4, uint16_t: 4 };

function listSlang(root: string): string[] {
    if (!fs.existsSync(root)) return [];
    const out: string[] = [];
    for (const e of fs.readdirSync(root, { withFileTypes: true })) {
        const p = path.join(root, e.name);
        if (e.isDirectory()) out.push(...listSlang(p));
        else if (/\.slangh?$/.test(e.name)) out.push(p);
    }
    return out;
}

/** Struct bodies and base lists by name; override and WebFalcor files win over upstream ones. */
interface StructDecl { body: string; bases: string[] }
function structIndex(): Map<string, StructDecl> {
    const index = new Map<string, StructDecl>();
    for (const root of [kOverrides, kWebFalcor, kUpstream]) {
        for (const file of listSlang(root)) {
            const src = fs.readFileSync(file, "utf8");
            const re = /\bstruct\s+(\w+)\s*(?::([^{]*))?\{/g;
            for (let m; (m = re.exec(src)); ) {
                if (index.has(m[1]!)) continue;
                let depth = 1, i = re.lastIndex;
                for (; i < src.length && depth > 0; i++) depth += src[i] === "{" ? 1 : src[i] === "}" ? -1 : 0;
                const bases = (m[2] ?? "").split(",").map((b) => b.trim()).filter(Boolean);
                index.set(m[1]!, { body: src.slice(re.lastIndex, i - 1), bases });
            }
        }
    }
    return index;
}

/** Top-level data fields of a struct body: (type, name, array count). Methods, statics and nested blocks are skipped. */
function fields(body: string): { type: string; name: string; count: number }[] {
    let flat = "", depth = 0;
    for (const ch of body.replace(/\/\/[^\n]*/g, "").replace(/\/\*[\s\S]*?\*\//g, "")) {
        if (ch === "{") depth++;
        else if (ch === "}") { depth--; if (depth === 0) flat += ";"; continue; }
        if (depth === 0) flat += ch;
    }
    const out: { type: string; name: string; count: number }[] = [];
    for (let stmt of flat.split(";")) {
        stmt = stmt.replace(/\[[^\]]*\]\s*(?=[A-Za-z_])/g, "").trim(); // attributes such as [no_diff]
        if (!stmt || stmt.includes("(") || /^(static|typealias|typedef|__init|__subscript|property|public static|internal static)\b/.test(stmt)) continue;
        const m = /^(?:(?:public|internal|private|no_diff)\s+)*([\w:]+(?:<[^>]*>)?)\s+(\w+)\s*(?:\[(\w+)\])?\s*(?:=.*)?$/s.exec(stmt);
        if (!m) continue;
        out.push({ type: m[1]!, name: m[2]!, count: m[3] ? Number(m[3]) : 1 });
    }
    return out;
}

function sizeOf(type: string, index: Map<string, StructDecl>, trail: string[]): number {
    const vec = /^(float|uint|int|bool|float16_t|half)([1-4])?(?:x([1-4]))?$/.exec(type);
    if (vec) return kScalarBytes[vec[1]!]! * Number(vec[2] ?? 1) * Number(vec[3] ?? 1);
    const decl = index.get(type);
    if (decl === undefined) throw new Error(`material-instance-size: cannot resolve type '${type}' (in ${trail.join(" > ")})`);
    // Struct bases (not interfaces, which hold no data) contribute their fields first.
    const inherited = decl.bases.filter((b) => index.has(b)).reduce((n, b) => n + sizeOf(b, index, [...trail, `${type}:${b}`]), 0);
    return inherited + fields(decl.body).reduce((n, f) => {
        if (!Number.isFinite(f.count)) throw new Error(`material-instance-size: array size '${f.name}' in ${type} is not a literal`);
        return n + f.count * sizeOf(f.type, index, [...trail, `${type}.${f.name}`]);
    }, 0);
}

describe("material instance any-value size (A211 guard)", () => {
    const limit = Number(/FALCOR_MATERIAL_INSTANCE_SIZE:\s*(\d+)/.exec(fs.readFileSync(kScene, "utf8"))?.[1]);
    const index = structIndex();

    it("reads the slot size from the scene defines", () => {
        expect(limit).toBeGreaterThan(0);
    });

    it("packs the upstream building blocks as Slang does", () => {
        // ShadingFrame: T, B, N. StandardBSDFData: 14 + 4 floats + 2 bools (calibrates the packing rule; A211 bisect:
        // a 252 B StandardMaterialInstance compiled, a 280 B one emitted nothing).
        expect(sizeOf("ShadingFrame", index, ["ShadingFrame"])).toBe(36);
        expect(sizeOf("StandardBSDFData", index, ["StandardBSDFData"])).toBe(80);
    });

    for (const [type, file] of kInstances) {
        it(`${type} fits FALCOR_MATERIAL_INSTANCE_SIZE`, () => {
            expect(fs.existsSync(path.join(kOverrides, file)) || fs.existsSync(path.join(kUpstream, file))).toBe(true);
            const bytes = sizeOf(type, index, [type]);
            console.log(`# ${type}: ${bytes} B of ${limit} B`);
            if (bytes > limit) throw new Error(`${type} packs to ${bytes} B, over FALCOR_MATERIAL_INSTANCE_SIZE ${limit} B: the WGSL backend would silently emit no entry point for material-dispatching programs`);
            expect(bytes).toBeLessThanOrEqual(limit);
        });
    }
});
