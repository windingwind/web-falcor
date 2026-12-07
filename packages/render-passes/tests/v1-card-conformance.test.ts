/**
 * A221 conformance against the FROZEN benchmark-v1 agent contract (tests/fixtures/v1-agent-contract, see its README).
 * The pass cards and pass catalogs are the contract between the agents and the render passes: every value they advertise
 * (examples, defaults, both range endpoints, a mid value, every enum choice, bools both ways, vec endpoints, object examples,
 * and for `int` params a fractional value because bind_parameters supplies floats) must be ACCEPTED by createPass() and setProperties().
 * Only property handling is under test (stub device; GPU factories replaced by inert fakes as in property-contract-b2-device/b8).
 * Cards naming a pass that is not registered are listed in kUnregisteredCards with the reason; nothing is skipped silently.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it, vi } from "vitest";
import { readReplayGraph, readReplayPassProperties } from "../../../v2r/replay-recipe-reader.js";
import { buildGraph } from "../../../v2r/physics-geometry.js";

vi.mock("@web-falcor/falcor", async (importOriginal) => {
    const original = await importOriginal<typeof import("@web-falcor/falcor")>();
    return {
        ...original,
        FullScreenPass: { create: () => ({}) },
        Texture: class {
            setSubresourceBlob(): void {}
        },
        SampleGenerator: { create: () => ({ getDefines: () => ({}) }) },
        PixelDebug: class {
            enabled = false;
        },
    };
});

const { ComputePass, Properties, RenderPassReflection, createPass, getRegisteredRenderPasses } = await import("@web-falcor/falcor");
type Device = import("@web-falcor/falcor").Device;
type PropertyValue = import("@web-falcor/falcor").PropertyValue;
const {
    kCascadeDataField,
    kCsmShadowMapConsumers,
    kV1CsmCascadeDataMigrationId,
    kV1RecipeVersion,
    migrateV1Graph,
} = await import("../src/index.js");

const kStubDevice = { createSampler: () => ({}) } as unknown as Device;
const fixtures = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "fixtures/v1-agent-contract");
const readJson = (name: string): any => JSON.parse(fs.readFileSync(path.join(fixtures, name), "utf8"));

// At module level (not beforeAll) so that the reachability probe below, which runs at collection time, sees the fake.
vi.spyOn(ComputePass, "create").mockImplementation(() => ({}) as InstanceType<typeof ComputePass>);
afterAll(() => vi.restoreAllMocks());

const registered = new Set(getRegisteredRenderPasses());

/**
 * Cards/catalog types that are not registered web-falcor passes: they belong to the v2r "research plugin" layer (frozen RPI library
 * passes under their RPI names, NPR/post-FX helpers, aliases such as Blur/Bloom, the host-image driver V2RInput), which lives outside
 * packages/render-passes. Each card's `layer` is asserted to be "research plugin". 38 cards, 39 catalog types (V2RInput is catalog-only).
 */
const kResearchPluginReason = "layer 'research plugin': implemented by the v2r research plugin, not registered in web-falcor render-passes";
const kUnregisteredCardNames = [
    "Blend", "Bloom", "Blur", "ChromaticAberration", "Dither", "Dof", "Exposure", "Fog", "Grain",
    "Palette", "Pixelate", "RPIAovs", "RPIAutoExposure", "RPIBoilingLines",
    "RPIGrainT", "RPIMotionBlur", "RPITaa", "RPITrails", "Sharpen", "TonemapAces", "TonemapFilmic", "TonemapReinhard", "Toon",
    "Vignette", "TemporalDisocc",
];
const kUnregisteredCards = new Map<string, string>(kUnregisteredCardNames.map((name) => [name, kResearchPluginReason]));
const kUnregisteredCatalog = new Map<string, string>([...kUnregisteredCardNames, "V2RInput"].map((name) => [name, kResearchPluginReason]));
/** Registered passes whose constructor cannot run on the stub even with the fakes: unreachable by CPU, needs the GPU suites. */
const kNeedsRealDevice = new Map<string, string>([["SDFEditor", "constructor creates GPU buffers directly (device.createBuffer); catalog only, no card"]]);

interface Case {
    readonly param: string;
    readonly label: string;
    readonly props: Record<string, PropertyValue>;
}

const fmt = (value: unknown): string => JSON.stringify(value) ?? String(value);
const isNum = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** Values to try for one param, from its card or catalog description. */
function valuesFor(type: string, defaultValue: unknown, range: unknown, choices: unknown, exampleValue: unknown): [string, unknown][] {
    const out: [string, unknown][] = [];
    const add = (label: string, value: unknown) => {
        if (value !== undefined) out.push([label, value]);
    };
    const literalDefault = typeof defaultValue === "string" && defaultValue.startsWith("(") ? undefined : defaultValue;
    add("default", literalDefault);
    add("example", exampleValue);
    // Every card int gets a fractional case, ranged or not: bind_parameters supplies floats for int params (A232 rule, see kStrictIntegerIds).
    if (type === "int" && isNum(literalDefault)) add("default+0.4 (float for int)", literalDefault + 0.4);
    if (type === "bool") {
        add("true", true);
        add("false", false);
    } else if (type === "float" || type === "int") {
        if (Array.isArray(range) && range.length === 2 && isNum(range[0]) && isNum(range[1])) {
            const [lo, hi] = range as [number, number];
            add("range.lo", lo);
            add("range.hi", hi);
            add("range.mid", type === "int" ? Math.round((lo + hi) / 2) : (lo + hi) / 2);
            if (type === "int") {
                // bind_parameters supplies floats for int params; 13.0 === 13 in JS, so a fractional value is the real test.
                if (lo + 0.4 <= hi) add("range.lo+0.4 (float for int)", lo + 0.4);
                if (hi - 0.4 >= lo) add("range.hi-0.4 (float for int)", hi - 0.4);
                if (lo + 0.6 <= hi) add("range.lo+0.6 (float for int)", lo + 0.6);
            }
        }
    } else if (type === "vec") {
        if (Array.isArray(range) && range.length === 2 && isNum(range[0]) && isNum(range[1]) && Array.isArray(literalDefault)) {
            add("vec.lo", literalDefault.map(() => range[0]));
            add("vec.hi", literalDefault.map(() => range[1]));
        }
    } else if (type === "enum" || type === "enum/string") {
        const list = Array.isArray(choices) ? choices : Array.isArray(range) ? range : [];
        for (const choice of list) add(`choice ${fmt(choice)}`, choice);
    }
    // Deduplicate identical values (keep first label).
    const seen = new Set<string>();
    return out.filter(([, value]) => {
        const key = fmt(value);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
    });
}

/**
 * Cards/catalog entries whose pass type was RENAMED after the v1 freeze, so the frozen entry no longer describes the registered pass.
 * The frozen `MaskBlend` card/catalog (mask, threshold, softness) describes the RPI mask blend; since A197 (0c33de50) that is the plugin pass
 * `RPIMaskBlend` and the core `MaskBlend` is the native {mode, feather, invert} pass. A235 (harness pin a405268d, uni-review PASS) migrated the
 * generator, cards and recipes to `RPIMaskBlend`; core MaskBlend must keep REJECTING the legacy keys (asserted below), so these entries are
 * skipped explicitly here and not silently: the card case counts still include them.
 */
const kSupersededCards = new Map<string, string>([["MaskBlend", "frozen card describes RPIMaskBlend (A197/A235); core MaskBlend is the native {mode, feather, invert} pass"]]);

/**
 * A232 rule for card `int` params (the card contract, not whether a range happens to be given): count- and budget-like ints ROUND a fractional
 * value (PropertyReader.roundedInteger), identifier-like ints (an index or an enum code, where 3.6 would silently pick another object) stay STRICT.
 * This pinned list is the closed set of strict ones ("Pass.param"); every other card int must accept a fractional value, and the strict ones must reject it.
 */
const kStrictIntegerIds = new Set(["CascadedShadowMap.lightIndex", "PathTracer.sampleGenerator"]);

/**
 * Card range defects: the card advertises a value the native engine does not support, so the registered pass rightly rejects it.
 * PathTracer.samplesPerPixel: card range.hi 64 exceeds native kMaxSamplesPerPixel 16 (Falcor Params.slang:73; PathTracer.cpp validateOptions clamps
 * fixed and variable mode alike), and 64 spp at 1080p needs 2-13 GB per sample buffer. The card generator needs the fix (cards are read-only here).
 * The excluded case labels are only those above the native limit; the card's other samplesPerPixel cases still run.
 */
const kCardDefects = new Map<string, { labels: Set<string>; reason: string }>([
    ["PathTracer.samplesPerPixel", { labels: new Set(["range.hi", "range.hi-0.4 (float for int)", "range.mid"]), reason: "card range.hi 64 exceeds native kMaxSamplesPerPixel 16 (Params.slang:73, validateOptions)" }],
]);

/** Logs every failing case as one `FAILCASE pass | param | value | error` line, then asserts there is none. */
function expectNoFailures(failures: string[]): void {
    for (const line of failures) console.log(`FAILCASE ${line}`);
    expect(failures).toEqual([]);
}

const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, type, new Properties(props));

/** Run a case through the constructor and through setProperties on a default pass; return failure strings. */
function run(type: string, testCase: Case): string[] {
    const props = readReplayPassProperties(type, testCase.props, "v1");
    const defect = kCardDefects.get(`${type}.${testCase.param}`);
    if (defect?.labels.has(testCase.label)) return [];
    if (kStrictIntegerIds.has(`${type}.${testCase.param}`) && testCase.label.includes("(float for int)")) {
        const accepted: string[] = [];
        try { make(type, props); accepted.push("createPass"); } catch { /* strict: expected */ }
        try { make(type).setProperties(new Properties(props)); accepted.push("setProperties"); } catch { /* strict: expected */ }
        return accepted.length ? [`${type} | ${testCase.param} | ${testCase.label}=${fmt(testCase.props[testCase.param])} | strict id accepted a fractional value via ${accepted.join("+")}`] : [];
    }
    const errors: Record<string, string> = {};
    try {
        make(type, props);
    } catch (error) {
        errors.createPass = (error as Error).message;
    }
    try {
        make(type).setProperties(new Properties(props));
    } catch (error) {
        errors.setProperties = (error as Error).message;
    }
    const where = Object.keys(errors).join("+");
    if (!where) return [];
    const messages = [...new Set(Object.values(errors))].join(" // ");
    return [`${type} | ${testCase.param} | ${testCase.label}=${fmt(testCase.props[testCase.param])} | ${where}: ${messages}`];
}

/** Registered types whose default construction fails on the stub (computed; must equal kNeedsRealDevice). */
const unreachable = new Map<string, string>();
for (const type of [...registered].sort()) {
    try {
        make(type);
    } catch (error) {
        unreachable.set(type, (error as Error).message);
    }
}

const cardsFile = readJson("pass_cards.json");
const cards: any[] = cardsFile.cards;

function cardCases(card: any): Case[] {
    const cases: Case[] = [];
    const example = card.example?.passes?.[0]?.params ?? {};
    for (const param of card.params) {
        for (const [label, value] of valuesFor(param.type, param.default, param.range, param.choices, example[param.name])) {
            cases.push({ param: param.name, label, props: { [param.name]: value as PropertyValue } });
        }
    }
    return cases;
}

describe("v1 pass cards: enumeration", () => {
    it("the snapshot has the expected number of cards and params (it cannot silently shrink)", () => {
        expect(cardsFile.schema).toBe("v2r-pass-cards/0");
        expect(cards.length).toBe(64);
        expect(cards.reduce((n, card) => n + card.params.length, 0)).toBe(326);
        expect(new Set(cards.map((card) => card.name)).size).toBe(cards.length);
    });

    it("every card is either a registered pass or explicitly allow-listed as unregistered", () => {
        const unregistered = cards.map((card) => card.name as string).filter((name) => !registered.has(name));
        expect(unregistered.sort()).toEqual([...kUnregisteredCards.keys()].sort());
        expect(kUnregisteredCards.size).toBe(25);
        for (const card of cards) if (kUnregisteredCards.has(card.name)) expect(card.layer, card.name).toBe("research plugin");
    });

    it("registered cards that cannot be constructed on the stub are explicitly listed (unreachable by CPU)", () => {
        const names = cards.map((card) => card.name as string).filter((name) => unreachable.has(name));
        expect(names.sort()).toEqual([...kNeedsRealDevice.keys()].filter((name) => cards.some((card) => card.name === name)).sort());
        expect([...unreachable.keys()].sort()).toEqual([...kNeedsRealDevice.keys()].sort());
        const catalogNames = catalog.map((entry) => entry.type as string).filter((name) => unreachable.has(name));
        expect(catalogNames.sort()).toEqual([...kNeedsRealDevice.keys()].filter((name) => catalogNames.includes(name)).sort());
    });
});

describe("v1 pass cards: examples, defaults, ranges, choices are accepted", () => {
    for (const card of cards) {
        if (!registered.has(card.name) || unreachable.has(card.name) || kSupersededCards.has(card.name)) continue;
        it(`${card.name}: example params construct`, () => {
            const params = readReplayPassProperties(card.name, card.example.passes[0].params ?? {}, "v1");
            expect(card.example.passes[0].type).toBe(card.name);
            const failures: string[] = [];
            for (const attempt of ["createPass", "setProperties"] as const) {
                try {
                    if (attempt === "createPass") make(card.name, params);
                    else make(card.name).setProperties(new Properties(params));
                } catch (error) {
                    failures.push(`${card.name} | <example> | ${fmt(params)} | ${attempt}: ${(error as Error).message}`);
                }
            }
            expectNoFailures(failures);
        });
        it(`${card.name}: every advertised param value is accepted`, () => {
            const cases = cardCases(card);
            const failures = cases.flatMap((testCase) => run(card.name, testCase));
            expectNoFailures(failures);
        });
    }

    it("logs A227 migration only for a v1 PathTracer recipe and keeps the original descriptor", () => {
        const frozen = Object.freeze({ colorFormat: "LogLuvHDR", samplesPerPixel: 4 });
        const log = vi.spyOn(console, "info").mockImplementation(() => {});
        try {
            const graph = buildGraph(kStubDevice, {
                recipeVersion: "v1", passes: [{ id: "legacy", type: "PathTracer", params: frozen }], edges: [], outputs: [],
            }, "v1 replay", 16, 16);
            expect(graph.getPass("legacy")!.getProperties().toJSON()).toMatchObject({ colorFormat: "RGBA32F", samplesPerPixel: 4 });
            expect(frozen).toEqual({ colorFormat: "LogLuvHDR", samplesPerPixel: 4 });
            expect(readReplayPassProperties("OtherPass", frozen, "v1")).toBe(frozen);
            expect(readReplayPassProperties("PathTracer", frozen, undefined)).toBe(frozen);
            expect(() => make("PathTracer", frozen)).toThrow(/colorFormat.*RGBA32F/);
            expect(() => make("PathTracer").setProperties(new Properties(frozen))).toThrow(/colorFormat.*RGBA32F/);
            expect(() => readReplayPassProperties("PathTracer", frozen, "v9")).toThrow(/Unsupported replay recipe version/);
            const current = { colorFormat: "RGBA32F" };
            expect(readReplayPassProperties("PathTracer", current, "v1")).toBe(current);
            expect(log).toHaveBeenCalledTimes(1);
            expect(log).toHaveBeenCalledWith('A227 v1-pathtracer-rgba32f: pass "legacy" maps LogLuvHDR to RGBA32F.');
        } finally {
            log.mockRestore();
        }
    });

    it("superseded cards: the frozen MaskBlend card is the RPI contract and the core pass keeps rejecting its keys", () => {
        expect([...kSupersededCards.keys()]).toEqual(["MaskBlend"]);
        const card = cards.find((c) => c.name === "MaskBlend");
        expect(card.params.map((param: any) => param.name).sort()).toEqual(["mask", "softness", "threshold"]);
        for (const key of ["mask", "threshold", "softness"]) expect(() => make("MaskBlend", { [key]: key === "mask" ? "luma" : 0.5 }), key).toThrow(new RegExp(`unknown property '${key}'`));
        expect(() => make("MaskBlend", { mode: "Mix", feather: 0, invert: false })).not.toThrow();
    });

    it("the number of enumerated value cases cannot silently shrink", () => {
        const total = cards.filter((card) => registered.has(card.name) && !unreachable.has(card.name)).reduce((n, card) => n + cardCases(card).length, 0);
        expect(total).toBe(EXPECTED_CARD_CASES);
    });
});

const EXPECTED_CARD_CASES = 720;

/* ------------------------------------------------------------------ catalogs */

const kCatalogFiles = ["pass_catalog.harness.json", "pass_catalog.gen-data.json", "pass_catalog.score-data.json"];
const catalog: any[] = readJson(kCatalogFiles[0]!);

function catalogCases(entry: any): Case[] {
    const cases: Case[] = [];
    for (const [name, defaultValue] of Object.entries<any>(entry.params)) {
        let info = entry.ranges?.[name];
        let type: string;
        let range: unknown;
        let choices: unknown;
        if (info?.choices) {
            type = "enum";
            choices = info.choices;
        } else if (info && "lo" in info) {
            type = info.kind === "int" ? "int" : "float";
            range = [info.lo, info.hi];
        } else if (info?.range) {
            // Frozen-data quirk: CascadedShadowMap.cascadeCount has range ['1', '4'] (numeric strings); read them as numbers.
            if (info.range.every((v: unknown) => typeof v === "string" && /^-?\d+(\.\d+)?$/.test(v))) info = { ...info, range: info.range.map(Number) };
            type = info.range.every((v: unknown) => typeof v === "string") ? "enum" : Number.isInteger(defaultValue) && Number.isInteger(info.range[0]) && Number.isInteger(info.range[1]) ? "int" : "float";
            range = info.range;
            if (type === "enum") choices = info.range;
        } else if (typeof defaultValue === "boolean") type = "bool";
        else if (Array.isArray(defaultValue)) type = "vec";
        else if (typeof defaultValue === "object") type = "object";
        else type = typeof defaultValue === "string" ? "enum/string" : "float";
        if (typeof defaultValue === "boolean") type = "bool";
        if (Array.isArray(defaultValue) && type !== "vec") type = "vec";
        for (const [label, value] of valuesFor(type, defaultValue, range, choices, undefined)) {
            cases.push({ param: name, label, props: { [name]: value as PropertyValue } });
        }
    }
    return cases;
}

describe("v1 pass catalogs: enumeration and acceptance", () => {
    it("the three catalog copies are identical (so one run covers all) and have the expected size", () => {
        for (const file of kCatalogFiles) expect(readJson(file), file).toEqual(catalog);
        expect(catalog.length).toBe(82);
        expect(catalog.reduce((n, entry) => n + Object.keys(entry.params).length, 0)).toBe(EXPECTED_CATALOG_PARAMS);
        expect(catalog.every((entry) => entry.error === null)).toBe(true);
    });

    it("every catalog type is either a registered pass or explicitly allow-listed as unregistered", () => {
        const unregistered = catalog.map((entry) => entry.type as string).filter((name) => !registered.has(name));
        expect(unregistered.sort()).toEqual([...kUnregisteredCatalog.keys()].sort());
        expect(kUnregisteredCatalog.size).toBe(26);
        for (const entry of catalog) if (kUnregisteredCatalog.has(entry.type)) expect(entry.layer, entry.type).toBe("research plugin");
    });

    for (const entry of catalog) {
        if (!registered.has(entry.type) || unreachable.has(entry.type) || kSupersededCards.has(entry.type)) continue;
        it(`${entry.type}: catalog defaults, range endpoints and choices are accepted`, () => {
            const failures: string[] = [];
            const defaults = readReplayPassProperties(entry.type, entry.params, "v1");
            for (const attempt of ["createPass", "setProperties"] as const) {
                try {
                    if (attempt === "createPass") make(entry.type, defaults);
                    else make(entry.type).setProperties(new Properties(defaults));
                } catch (error) {
                    failures.push(`${entry.type} | <all catalog defaults> | ${fmt(entry.params)} | ${attempt}: ${(error as Error).message}`);
                }
            }
            failures.push(...catalogCases(entry).flatMap((testCase) => run(entry.type, testCase)));
            expectNoFailures(failures);
        });
    }

    it("the number of enumerated catalog value cases cannot silently shrink", () => {
        const total = catalog.filter((e) => registered.has(e.type) && !unreachable.has(e.type)).reduce((n, e) => n + catalogCases(e).length, 0);
        expect(total).toBe(EXPECTED_CATALOG_CASES);
    });
});

const EXPECTED_CATALOG_PARAMS = 393;
const EXPECTED_CATALOG_CASES = 762;

describe("v1 graph-reader CSM edge migration (A345)", () => {
    function compileWithConnectedEdges(
        pass: ReturnType<typeof make>,
        passId: string,
        edges: readonly (string | { readonly src: string; readonly dst: string })[],
        sourceReflections: Record<string, InstanceType<typeof RenderPassReflection>>,
    ): void {
        const connectedResources = new RenderPassReflection();
        for (const edge of edges) {
            const parts = typeof edge === "string" ? edge.split(/\s*(?:->|→)\s*/) : [edge.src, edge.dst];
            const [lhs, rhs] = parts;
            if (!lhs || !rhs) continue;
            const [srcNode, srcPort] = lhs.trim().split(".");
            const [dstNode, dstPort] = rhs.trim().split(".");
            if (dstNode !== passId || !srcNode || !srcPort || !dstPort) continue;
            const srcField = sourceReflections[srcNode]?.getField(srcPort);
            if (!srcField) continue;
            const field = connectedResources.addInput(dstPort, srcField.desc_);
            field.type_ = srcField.type_;
            field.width = srcField.width;
            field.height = srcField.height;
            field.format_ = srcField.format_;
        }
        pass.compile({} as never, { defaultTexDims: [64, 64], connectedResources });
    }

    it("migrates the frozen v1 DeferredLighting card example through buildGraph and readReplayGraph", () => {
        const card = cards.find((c) => c.name === "DeferredLighting");
        expect(card).toBeDefined();
        expect(card.example.passes[0].params.shadowMode).toBe("ShadowMap");
        expect(card.example.edges).toContain("CSM.shadowMap -> P.shadowMap");
        expect(card.example.edges.some((e: string) => e.includes(kCascadeDataField))).toBe(false);

        const compileData = { defaultTexDims: [64, 64] as [number, number] };
        const sources = {
            GBuffer: make("GBufferRaster").reflect(compileData),
            CSM: make("CascadedShadowMap").reflect(compileData),
        };
        // The frozen example still carries `brdf: "Material"` (removed in A211 phase 4): the engine rejects it, the v1 reader drops it.
        expect(card.example.passes[0].params.brdf).toBe("Material");
        expect(() => make("DeferredLighting", card.example.passes[0].params)).toThrow(/removed property 'brdf'/);
        const pass = make("DeferredLighting", readReplayPassProperties("DeferredLighting", card.example.passes[0].params, "v1"));

        const fullSpec = {
            passes: [
                { id: "GBuffer", type: "GBufferRaster" },
                { id: "CSM", type: "CascadedShadowMap" },
                { id: "P", type: "DeferredLighting", params: card.example.passes[0].params },
            ],
            edges: [...card.example.edges],
            outputs: [...card.example.outputs],
        };

        // Unversioned copy: strict pass-through (zero logs), compile() fails naming cascadeData.
        const unvLog = vi.spyOn(console, "info").mockImplementation(() => {});
        try {
            const unv = readReplayGraph(fullSpec);
            expect(unv).toBe(fullSpec);
            expect(unvLog).not.toHaveBeenCalled();
            expect(() => compileWithConnectedEdges(pass, "P", unv.edges, sources)).toThrow(/cascadeData/);
        } finally {
            unvLog.mockRestore();
        }

        // Versioned v1 copy: real buildGraph + readReplayGraph emits the named logs (A211 brdf drop, A345 edge) and compiles.
        const v1Spec = { recipeVersion: kV1RecipeVersion as "v1", ...fullSpec, edges: [...fullSpec.edges] };
        const origEdges = [...v1Spec.edges];
        const infoLog = vi.spyOn(console, "info").mockImplementation(() => {});
        try {
            const built = buildGraph(kStubDevice, v1Spec, "v1-csm-card", 64, 64);
            expect(built.getPass("P")).toBeDefined();
            expect(infoLog).toHaveBeenCalledTimes(2);
            expect(infoLog).toHaveBeenCalledWith('A211 v1-brdf-removed: pass "P" drops brdf "Material" (the unified material BSDF is the only model).');
            expect(infoLog).toHaveBeenCalledWith(`A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "P"`);
            expect(v1Spec.edges).toEqual(origEdges);
            expect(card.example.edges.some((e: string) => e.includes(kCascadeDataField))).toBe(false);

            const migrated = readReplayGraph(v1Spec, { log: () => {} });
            expect(migrated.edges).toContain("CSM.cascadeData -> P.cascadeData");
            expect(() => compileWithConnectedEdges(pass, "P", migrated.edges, sources)).not.toThrow();

            // Already wired cascadeData edge is not duplicated.
            infoLog.mockClear();
            const again = readReplayGraph(migrated);
            expect(again.edges).toEqual(migrated.edges);
            expect(infoLog).not.toHaveBeenCalled();

            // Unicode arrow `→` (accepted by buildGraph) is also recognized by the v1 reader.
            const arrowSpec = {
                ...v1Spec,
                edges: v1Spec.edges.map((e) => e.replace("->", "→")),
            };
            const arrowMigrated = readReplayGraph(arrowSpec, { log: () => {} });
            expect(arrowMigrated.edges).toContain("CSM.cascadeData -> P.cascadeData");
        } finally {
            infoLog.mockRestore();
        }
    });

    it("composes A227 pass-param and A345 CSM-edge migrations in one v1 reader and rejects unsupported versions", () => {
        const ptParams = Object.freeze({ colorFormat: "LogLuvHDR", samplesPerPixel: 2 });
        const dlParams = Object.freeze({ shadowMode: "ShadowMap" });
        const combined = {
            recipeVersion: "v1" as const,
            passes: [
                { id: "GB", type: "GBufferRaster" },
                { id: "CSM", type: "CascadedShadowMap" },
                { id: "PT", type: "PathTracer", params: ptParams },
                { id: "DL", type: "DeferredLighting", params: dlParams },
            ],
            edges: ["GB.vbuffer -> DL.vbuffer", "GB.viewW -> DL.viewW", "CSM.shadowMap -> DL.shadowMap"],
            outputs: ["PT.color", "DL.color"],
        };
        const origEdges = [...combined.edges];
        const infoLog = vi.spyOn(console, "info").mockImplementation(() => {});
        try {
            const migrated = readReplayGraph(combined);
            expect(migrated.passes.find((p) => p.id === "PT")!.params).toMatchObject({ colorFormat: "RGBA32F", samplesPerPixel: 2 });
            expect(migrated.edges).toContain("CSM.cascadeData -> DL.cascadeData");
            expect(ptParams).toEqual({ colorFormat: "LogLuvHDR", samplesPerPixel: 2 });
            expect(combined.edges).toEqual(origEdges);
            expect(infoLog).toHaveBeenCalledTimes(2);
            expect(infoLog).toHaveBeenNthCalledWith(1, 'A227 v1-pathtracer-rgba32f: pass "PT" maps LogLuvHDR to RGBA32F.');
            expect(infoLog).toHaveBeenNthCalledWith(2, `A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "DL"`);
        } finally {
            infoLog.mockRestore();
        }

        // Unsupported recipeVersion throws in both readReplayGraph and migrateV1Graph.
        const badVersion = { ...combined, recipeVersion: "v9" };
        expect(() => readReplayGraph(badVersion)).toThrow(/Unsupported replay recipe version/);
        expect(() => migrateV1Graph(badVersion)).toThrow(/Unsupported replay recipe version/);
    });

    it("FroxelFog visMode ShadowMap throws a named error without cascadeData and compiles after v1 migration", () => {
        const compileData = { defaultTexDims: [64, 64] as [number, number] };
        const sources = {
            GB: make("GBufferRaster").reflect(compileData),
            CSM: make("CascadedShadowMap").reflect(compileData),
            L: make("DeferredLighting").reflect(compileData),
        };
        const v1FogGraph = {
            recipeVersion: kV1RecipeVersion as "v1",
            passes: [
                { id: "GB", type: "GBufferRaster" },
                { id: "CSM", type: "CascadedShadowMap" },
                { id: "L", type: "DeferredLighting", params: { shadowMode: "ShadowMap" } },
                { id: "F", type: "FroxelFog", params: { visMode: "ShadowMap" } },
            ],
            edges: [
                "GB.vbuffer -> L.vbuffer",
                "GB.viewW -> L.viewW",
                "CSM.shadowMap -> L.shadowMap",
                "L.color -> F.color",
                "GB.posW -> F.posW",
                "CSM.shadowMap -> F.shadowMap",
            ],
        };
        const fog = make("FroxelFog", { visMode: "ShadowMap" });
        expect(() => compileWithConnectedEdges(fog, "F", v1FogGraph.edges, sources)).toThrow(/FroxelFog.*cascadeData/);

        const logLines: string[] = [];
        const migrated = migrateV1Graph(v1FogGraph, { log: (msg) => logLines.push(msg) });
        expect(migrated.applied.map((a) => a.addedEdge)).toEqual([
            "CSM.cascadeData -> L.cascadeData",
            "CSM.cascadeData -> F.cascadeData",
        ]);
        expect(logLines).toEqual([
            `A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "L"`,
            `A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "F"`,
        ]);
        expect(() => compileWithConnectedEdges(fog, "F", migrated.graph.edges, sources)).not.toThrow();
    });

    it("kCsmShadowMapConsumers matches every registered pass declaring both shadowMap and cascadeData inputs (N5)", () => {
        const compileData = { defaultTexDims: [64, 64] as [number, number] };
        const reflectDevice = {
            createSampler: () => ({}),
            gpuDevice: {
                limits: {
                    maxBufferSize: 256 * 1024 * 1024,
                    maxStorageBufferBindingSize: 128 * 1024 * 1024,
                    maxTextureDimension2D: 8192,
                },
            },
        } as unknown as Device;
        const reflectedConsumers: string[] = [];
        for (const type of [...registered].sort()) {
            if (unreachable.has(type)) continue;
            const refl = createPass(reflectDevice, type, new Properties()).reflect(compileData);
            const sm = refl.getField("shadowMap");
            const cd = refl.getField(kCascadeDataField);
            if (sm?.isInput() && cd?.isInput()) reflectedConsumers.push(type);
        }
        expect(reflectedConsumers).toEqual([...kCsmShadowMapConsumers].sort());
    });
});
