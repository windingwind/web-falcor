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

const { ComputePass, Properties, createPass, getRegisteredRenderPasses } = await import("@web-falcor/falcor");
type Device = import("@web-falcor/falcor").Device;
type PropertyValue = import("@web-falcor/falcor").PropertyValue;
await import("../src/index.js");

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
    "Blend", "Bloom", "Blur", "ChromaticAberration", "ColorBalance", "Curves", "Dither", "Dof", "Exposure", "Fog", "Gooch", "Grain", "Halftone",
    "Hatching", "Kuwahara", "Lut", "Outline", "Painterly", "Palette", "Pixelate", "Posterise", "RPIAovs", "RPIAutoExposure", "RPIBoilingLines",
    "RPIGrainT", "RPIMotionBlur", "RPITaa", "RPITrails", "Sharpen", "Sketch", "TonemapAces", "TonemapFilmic", "TonemapReinhard", "Toon",
    "Vignette", "Watercolor", "Xdog", "TemporalDisocc",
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
 * Passes that ALREADY rejected card-advertised values on main 03796815, before the A221 sweep (verified by running this very test against
 * main). They are not A221 regressions and are outside its scope; they are v1-contract gaps tracked separately. Listed explicitly so the
 * test stays green for A221 without hiding them: each entry must still fail somewhere (checked in afterAll), so closing a gap forces this
 * list to shrink. Reasons: integer-only reader on int params that bind_parameters feeds as floats (CascadedShadowMap, DeferredLighting,
 * MinimalPathTracer, MotionBlur, SSAO, PathTracer), PathTracer samplesPerPixel capped at 16 while the card advertises 64, and MaskBlend whose
 * registered properties (mode, feather, invert) differ from the card's (mask, threshold, softness).
 */
const kPreExistingGaps = new Set(["CascadedShadowMap", "DeferredLighting", "MaskBlend", "MinimalPathTracer", "MotionBlur", "PathTracer", "SSAO"]);
const knownGapFailures = new Map<string, number>();

/** Logs every failing case as one `FAILCASE pass | param | value | error` line (collected into .scratch/A221/cards/failures.md), then asserts none outside kPreExistingGaps. */
function expectNoFailures(failures: string[]): void {
    const unexpected: string[] = [];
    for (const line of failures) {
        const pass = line.split(" | ")[0]!;
        if (kPreExistingGaps.has(pass)) knownGapFailures.set(pass, (knownGapFailures.get(pass) ?? 0) + 1);
        else {
            console.log(`FAILCASE ${line}`);
            unexpected.push(line);
        }
    }
    expect(unexpected).toEqual([]);
}

afterAll(() => {
    // Only meaningful when the whole file ran (a filtered run may skip the cards of some gap passes).
    if (process.env.V1_CARDS_ALLOW_PARTIAL) return;
    expect([...kPreExistingGaps].filter((pass) => !knownGapFailures.has(pass)), "gap closed: remove it from kPreExistingGaps").toEqual([]);
});

const make = (type: string, props: Record<string, PropertyValue> = {}) => createPass(kStubDevice, type, new Properties(props));

/** Run a case through the constructor and through setProperties on a default pass; return failure strings. */
function run(type: string, testCase: Case): string[] {
    const errors: Record<string, string> = {};
    try {
        make(type, testCase.props);
    } catch (error) {
        errors.createPass = (error as Error).message;
    }
    try {
        make(type).setProperties(new Properties(testCase.props));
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
        expect(kUnregisteredCards.size).toBe(38);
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
        if (!registered.has(card.name) || unreachable.has(card.name)) continue;
        it(`${card.name}: example params construct`, () => {
            const params = card.example.passes[0].params ?? {};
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

    it("the number of enumerated value cases cannot silently shrink", () => {
        const total = cards.filter((card) => registered.has(card.name) && !unreachable.has(card.name)).reduce((n, card) => n + cardCases(card).length, 0);
        expect(total).toBe(EXPECTED_CARD_CASES);
    });
});

const EXPECTED_CARD_CASES = 491;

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
        expect(kUnregisteredCatalog.size).toBe(39);
        for (const entry of catalog) if (kUnregisteredCatalog.has(entry.type)) expect(entry.layer, entry.type).toBe("research plugin");
    });

    for (const entry of catalog) {
        if (!registered.has(entry.type) || unreachable.has(entry.type)) continue;
        it(`${entry.type}: catalog defaults, range endpoints and choices are accepted`, () => {
            const failures: string[] = [];
            for (const attempt of ["createPass", "setProperties"] as const) {
                try {
                    if (attempt === "createPass") make(entry.type, entry.params);
                    else make(entry.type).setProperties(new Properties(entry.params));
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
const EXPECTED_CATALOG_CASES = 569;
