import { existsSync, lstatSync, readFileSync, readdirSync, statSync } from "node:fs";
import { basename, resolve } from "node:path";

export const skillNames = [
    "lighting-shadows", "path-tracing", "tone-exposure", "style-recipes",
    "temporal", "ports-wiring", "slang-binding",
];

const codeGuidance = new Map([
    ["SCENE_LOAD_ERROR", ["Check project.json's scene path and that the scene loads with all its assets.", ["lighting-shadows"]]],
    ["PASS_IMPORT_ERROR", ["Check the pass import path and registration against skill template.", ["slang-binding"]]],
    ["GRAPH_IMPORT_ERROR", ["Export buildGraph(ctx) from graph.ts and check its imports.", ["ports-wiring"]]],
    ["GRAPH_BUILD_ERROR", ["Check the exact required ports and property names with card.", ["ports-wiring"]]],
    ["UNKNOWN_PROPERTY", ["Use the property names and types shown by card.", []]],
    ["SHADER_COMPILE_ERROR", ["Fix the first Slang error and check the TypeScript/Slang binding names and types.", ["slang-binding"]]],
    ["WEBGPU_VALIDATION_ERROR", ["Check the reported binding, resource format and usage against the pass reflection.", ["slang-binding", "ports-wiring"]]],
    ["READBACK_ERROR", ["Use inspect to find a texture output you can capture.", ["ports-wiring"]]],
    ["EXECUTION_ERROR", ["Read the first execution error and inspect the failing pass's upstream outputs.", []]],
    ["DRIVER_HTTP_ERROR", ["Check the driver URL and the driver process's log.", []]],
]);

export function readLibraryPass(root, type) {
    type = type.trim();
    const path = `library/sources/${type}.ts`;
    const abs = resolve(root, path);
    if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(type)
        || !existsSync(resolve(root, `library/cards/${type}.txt`))
        || !existsSync(abs) || !lstatSync(abs).isFile()) {
        return { ok: false, type, error: "No library source for this pass. Check library/INDEX.md for available types." };
    }
    return { ok: true, type, path, content: readFileSync(abs, "utf8") };
}

function shaderLocation(text, sourcePaths) {
    const paths = sourcePaths.filter((p) => /^passes\/[^/]+\.slang$/.test(p));
    const matches = text.matchAll(/([^\s("'<>]+\.slang)(?:\((\d+)(?:,\s*(\d+))?\)|:(\d+)(?::(\d+))?)(?=[:\s]|$)/gi);
    for (const [, reported, parenLine, parenColumn, colonLine, colonColumn] of matches) {
        const name = reported.replaceAll("\\", "/");
        const matching = paths.filter((p) => {
            const file = basename(p);
            // Custom pass templates use a virtual Plugins/ path for raw shader imports.
            return name === p || name.endsWith(`/${p}`) || name === file
                || (name.startsWith("Plugins/") && basename(name) === file);
        });
        if (matching.length !== 1) continue;
        const line = Number(parenLine ?? colonLine);
        const column = parenColumn ?? colonColumn;
        return { file: matching[0], line, ...(column ? { column: Number(column) } : {}) };
    }
}

export function addFixHints(errors, sourcePaths) {
    return errors.map((error) => {
        const hint = codeGuidance.get(error.code)?.[0];
        const location = error.code === "SHADER_COMPILE_ERROR" ? shaderLocation(error.text, sourcePaths) : undefined;
        return { ...error, ...(hint ? { hint } : {}), ...location };
    });
}

export function attachSkills(root, errors, currentRound) {
    const dir = resolve(root, "artifacts");
    const runs = existsSync(dir) ? readdirSync(dir, { withFileTypes: true })
        .filter((entry) => entry.isDirectory() && /^(?:r|preview_)\d+$/.test(entry.name) && entry.name !== currentRound)
        .map(({ name }) => resolve(dir, name, "run.json"))
        .filter(existsSync).map((file) => ({ file, time: statSync(file).mtimeMs }))
        .sort((a, b) => b.time - a.time).slice(0, 2) : [];
    const recent = runs.map(({ file }) => {
        try {
            return JSON.parse(readFileSync(file, "utf8"));
        } catch {
            return {};
        }
    });
    const used = new Set(recent.flatMap((run) => (run.skills ?? []).map(({ name }) => name)));
    const candidates = new Set(errors.flatMap(({ code }) => codeGuidance.get(code)?.[1] ?? []));
    return [...candidates].filter((name) => !used.has(name) && existsSync(resolve(root, `library/skills/${name}.md`)))
        .slice(0, 2).map((name) => ({
            name, content: readFileSync(resolve(root, `library/skills/${name}.md`), "utf8"),
        }));
}
