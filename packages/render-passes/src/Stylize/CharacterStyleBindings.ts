/**
 * CharacterStyleBindings: per-material style parameters of stylised characters, shared by the character passes.
 *
 * Anime renderers treat parts of a character differently: hair gets a shifted strand highlight, the face gets an
 * art-directed shadow shape, outlines are thinner on the face than on the clothes, and eyes often get no outline at
 * all. The VRM MToon material and the Guilty Gear Xrd pipeline (GDC 2015) keep such values per material. This file is
 * the scene-independent record of those bindings:
 *  - material bindings select materials by index, exact name or name substring and give them a part (body, face, hair,
 *    eye), an outline width scale and colour, a hair strand axis and highlight shift, and optionally a head;
 *  - head bindings name the animation node whose world matrix carries a head and the head's local frame (origin,
 *    forward and up), plus an optional face shadow map path; consumers evaluate the frame with the scene's node poses.
 * `resolve(scene)` turns the bindings into one GPU record per scene material (CharacterStyle.slang mirrors the layout);
 * materials no binding selects keep the default record (part None, width 1, black outline, no head). Later bindings
 * override earlier ones, so a broad substring binding can be refined by an exact one. A selector that matches no
 * material is an error, so a misspelt material name cannot be ignored silently.
 *
 * Nothing here changes skinning, materials or the scene; the bindings are plain data. Structure loosely follows the
 * per-material MToon parameters of three-vrm (MIT); no code was taken from it.
 */

import { ResourceBindFlags, type Buffer, type Device, type PropertyValue, type Scene } from "@web-falcor/falcor";

/** Character part a material belongs to. Values mirror kCharacterPart* in CharacterStyle.slang. */
export enum CharacterPart {
    /** Not part of a character, or a material no binding selects. */
    None = 0,
    /** Skin, clothes and accessories below the head. */
    Body = 1,
    /** Facial skin: receives the art-directed face shadow. */
    Face = 2,
    /** Hair cards or hair meshes: receive the strand highlight. */
    Hair = 3,
    /** Eyes, brows and lashes: usually drawn without outline or face shadow. */
    Eye = 4,
}

/** Mesh direction that runs along the hair strands. Values mirror kHairStrandAxis* in CharacterStyle.slang. */
export enum HairStrandAxis {
    /** The tangent (the +U direction of the texture coordinates) follows the strand. */
    Tangent = 0,
    /** The bitangent (the +V direction) follows the strand, as on most hair cards painted top to bottom. */
    Bitangent = 1,
}

/** How a material binding's `material` selector is matched against scene materials. */
export enum MaterialMatch {
    /** `material` is a material index. */
    Index = 0,
    /** `material` equals the material name. */
    Name = 1,
    /** `material` occurs in the material name, ignoring case (e.g. "hair" for "N00_000_Hair_00_HAIR"). */
    NameContains = 2,
}

/** Style values of one material; every field has a default, see kDefaultMaterialStyle. */
export interface CharacterMaterialStyle {
    readonly part: CharacterPart;
    /** Multiplier of the outline width; 0 removes the outline (eyes), 1 is the pass's base width. */
    readonly outlineWidth: number;
    /** Linear outline colour. */
    readonly outlineColor: readonly [number, number, number];
    readonly hairStrandAxis: HairStrandAxis;
    /** Shift of the strand highlight along the normal, in [-1, 1]; moves the highlight band up or down the strand. */
    readonly hairShift: number;
    /** Index into the head bindings, or -1 for none. */
    readonly head: number;
}

/** One material binding: a selector and the style it assigns. */
export interface CharacterMaterialBinding {
    readonly match: MaterialMatch;
    /** A material index for MaterialMatch.Index, otherwise a name or name fragment. */
    readonly material: number | string;
    readonly style: CharacterMaterialStyle;
}

/** A character head: the animation node that carries it and its frame in that node's local space. */
export interface CharacterHeadBinding {
    /** Source scene-graph node index (as for Scene.getAnimationNodePose), e.g. the head joint. */
    readonly node: number;
    /** Head centre in node-local coordinates. */
    readonly origin: readonly [number, number, number];
    /** Unit direction the face looks along, node-local. */
    readonly forward: readonly [number, number, number];
    /** Unit direction from chin to crown, node-local; orthogonal to forward. */
    readonly up: readonly [number, number, number];
    /** Optional path of a face shadow map (a head-space threshold map); loaded by the passes that use it. */
    readonly faceShadowMap: string;
}

/** Values of materials no binding selects. */
export const kDefaultMaterialStyle: CharacterMaterialStyle = {
    part: CharacterPart.None,
    outlineWidth: 1,
    outlineColor: [0, 0, 0],
    hairStrandAxis: HairStrandAxis.Tangent,
    hairShift: 0,
    head: -1,
};

// Outlines wider than 8x the base width read as a halo rather than a line; MToon caps its width parameter similarly.
const kMaximumOutlineWidth = 8;
// The strand shift is in units of the normal added to the strand direction; beyond 1 the highlight leaves the strand.
const kMaximumHairShift = 1;
// Linear colours above 64 only appear as deliberate emissive lines; the cap rejects typos such as 255-based colours.
const kMaximumOutlineColor = 64;
// Head frames are unit vectors; this tolerance accepts float32 round-off from exported rigs.
const kUnitTolerance = 1e-3;
const kOrthogonalTolerance = 1e-3;
// Mirrors kNoHead in CharacterStyle.slang (the record stores the head index as uint).
const kNoHead = 0xffffffff;
/** Bytes of one GPU record: uint part, float outlineWidth, uint strandAxis, float hairShift, float3 colour, uint head. */
export const kCharacterStyleRecordBytes = 32;
const kRecordWords = kCharacterStyleRecordBytes / 4;

/** Per-material GPU records, ready for a structured buffer (one record per scene material). */
export interface ResolvedCharacterStyles {
    readonly materialCount: number;
    /** kRecordWords 32-bit words per material, laid out as CharacterMaterialStyle in CharacterStyle.slang. */
    readonly records: Uint32Array;
    /** The resolved style per material index, for CPU consumers and tests. */
    readonly styles: readonly CharacterMaterialStyle[];
    /** Per material index: true when at least one binding selects the material (its style may still equal the defaults). */
    readonly bound: readonly boolean[];
}

/** Immutable set of material and head bindings; see the file comment. */
export class CharacterStyleBindings {
    /** No bindings: every material keeps the default record. */
    static readonly kEmpty = new CharacterStyleBindings([], []);

    private constructor(
        private readonly mMaterials: readonly CharacterMaterialBinding[],
        private readonly mHeads: readonly CharacterHeadBinding[],
    ) {}

    /** Validates the bindings and builds the set; throws an Error naming the first invalid entry. */
    static create(materials: readonly CharacterMaterialBinding[], heads: readonly CharacterHeadBinding[] = []): CharacterStyleBindings {
        materials.forEach((binding, index) => validateMaterialBinding(binding, index, heads.length));
        heads.forEach((head, index) => validateHead(head, index));
        return new CharacterStyleBindings(
            materials.map((binding) => ({ ...binding, style: { ...binding.style } })),
            heads.map((head) => ({ ...head })),
        );
    }

    /**
     * Parses the property form used by graph scripts:
     * `{ materials: [{ material: "Hair", match: "NameContains", part: "Hair", outlineWidth: 0.5, ... }],
     *    heads: [{ node: 12, origin: [0, 0.1, 0], forward: [0, 0, 1], up: [0, 1, 0], faceShadowMap: "face.png" }] }`.
     * Omitted style fields take their defaults; `match` defaults to Index for numbers and Name for strings.
     */
    static fromValue(value: unknown): CharacterStyleBindings {
        const root = asRecord(value, "the bindings");
        rejectUnknownKeys(root, ["materials", "heads"], "the bindings");
        const materials = asList(root["materials"] ?? [], "materials").map((entry, index) => parseMaterialBinding(entry, index));
        const heads = asList(root["heads"] ?? [], "heads").map((entry, index) => parseHead(entry, index));
        return CharacterStyleBindings.create(materials, heads);
    }

    /** The property form accepted by fromValue. */
    toValue(): { [key: string]: PropertyValue } {
        return {
            materials: this.mMaterials.map((binding) => ({
                material: binding.material,
                match: MaterialMatch[binding.match],
                part: CharacterPart[binding.style.part],
                outlineWidth: binding.style.outlineWidth,
                outlineColor: [...binding.style.outlineColor],
                hairStrandAxis: HairStrandAxis[binding.style.hairStrandAxis],
                hairShift: binding.style.hairShift,
                head: binding.style.head,
            })),
            heads: this.mHeads.map((head) => ({
                node: head.node,
                origin: [...head.origin],
                forward: [...head.forward],
                up: [...head.up],
                faceShadowMap: head.faceShadowMap,
            })),
        };
    }

    get materialBindings(): readonly CharacterMaterialBinding[] {
        return this.mMaterials;
    }

    get headBindings(): readonly CharacterHeadBinding[] {
        return this.mHeads;
    }

    get isEmpty(): boolean {
        return this.mMaterials.length === 0 && this.mHeads.length === 0;
    }

    /** One record per material of `scene`; throws when a selector matches no material. */
    resolve(scene: Scene): ResolvedCharacterStyles {
        const names = scene.materials.map((material) => material.name ?? "");
        return this.resolveNames(names);
    }

    /** As resolve(), for a list of material names indexed by material id (scene-free, used by tests and tools). */
    resolveNames(materialNames: readonly string[]): ResolvedCharacterStyles {
        const styles: CharacterMaterialStyle[] = materialNames.map(() => kDefaultMaterialStyle);
        const bound: boolean[] = materialNames.map(() => false);
        for (const binding of this.mMaterials) {
            const selected = selectMaterials(binding, materialNames);
            if (selected.length === 0) {
                throw new Error(
                    `CharacterStyleBindings: ${MaterialMatch[binding.match]} selector ${JSON.stringify(binding.material)} matches no material`,
                );
            }
            for (const index of selected) {
                styles[index] = binding.style;
                bound[index] = true;
            }
        }
        return { materialCount: materialNames.length, records: packRecords(styles), styles, bound };
    }
}

/**
 * GPU copy of resolved bindings for one pass: re-resolves and re-uploads only when the bindings, the scene or its
 * material count change, so passes can call update() every frame.
 */
export class CharacterStyleBuffer {
    private mBuffer: Buffer | null = null;
    private mResolved: ResolvedCharacterStyles | null = null;
    private mBindings: CharacterStyleBindings | null = null;
    private mScene: Scene | null = null;

    constructor(private readonly mDevice: Device) {}

    /** The records of `bindings` resolved against `scene`; throws when a selector matches no material. */
    update(scene: Scene, bindings: CharacterStyleBindings): { readonly buffer: Buffer; readonly styleCount: number } {
        const stale =
            !this.mBuffer ||
            !this.mResolved ||
            this.mBindings !== bindings ||
            this.mScene !== scene ||
            this.mResolved.materialCount !== scene.materials.length;
        if (stale) {
            const resolved = bindings.resolve(scene);
            this.mBuffer = this.mDevice.createStructuredBuffer(
                kCharacterStyleRecordBytes,
                resolved.records.length / kRecordWords,
                ResourceBindFlags.ShaderResource,
                resolved.records,
            );
            this.mResolved = resolved;
            this.mBindings = bindings;
            this.mScene = scene;
        }
        return { buffer: this.mBuffer!, styleCount: this.mResolved!.materialCount };
    }

    /** The last resolved styles, or null before the first update. */
    get resolved(): ResolvedCharacterStyles | null {
        return this.mResolved;
    }
}

/** Material indices a binding selects. */
function selectMaterials(binding: CharacterMaterialBinding, materialNames: readonly string[]): number[] {
    return materialsMatching(binding.match, binding.material, materialNames);
}

/**
 * Indices of the materials a selector picks out of `materialNames` (indexed by material id), with the matching rules of
 * the character bindings; shared by other per-material bindings so every pass selects materials the same way.
 */
export function materialsMatching(match: MaterialMatch, material: number | string, materialNames: readonly string[]): number[] {
    const selected: number[] = [];
    materialNames.forEach((name, index) => {
        let matches = false;
        switch (match) {
            case MaterialMatch.Index:
                matches = index === material;
                break;
            case MaterialMatch.Name:
                matches = name === material;
                break;
            case MaterialMatch.NameContains:
                matches = name.toLowerCase().includes(String(material).toLowerCase());
                break;
        }
        if (matches) selected.push(index);
    });
    return selected;
}

/** Packs styles into the CharacterMaterialStyle layout of CharacterStyle.slang. */
function packRecords(styles: readonly CharacterMaterialStyle[]): Uint32Array {
    // At least one record, so the structured buffer is never empty on scenes without materials.
    const records = new Uint32Array(Math.max(1, styles.length) * kRecordWords);
    const floats = new Float32Array(records.buffer);
    styles.forEach((style, index) => {
        const base = index * kRecordWords;
        records[base + 0] = style.part;
        floats[base + 1] = style.outlineWidth;
        records[base + 2] = style.hairStrandAxis;
        floats[base + 3] = style.hairShift;
        floats[base + 4] = style.outlineColor[0];
        floats[base + 5] = style.outlineColor[1];
        floats[base + 6] = style.outlineColor[2];
        records[base + 7] = style.head < 0 ? kNoHead : style.head;
    });
    return records;
}

function validateMaterialBinding(binding: CharacterMaterialBinding, index: number, headCount: number): void {
    const where = `material binding ${index}`;
    if (binding.match === MaterialMatch.Index) {
        if (typeof binding.material !== "number" || !Number.isSafeInteger(binding.material) || binding.material < 0) {
            throw new Error(`CharacterStyleBindings: ${where} needs a non-negative integer material index`);
        }
    } else if (typeof binding.material !== "string" || binding.material.length === 0) {
        throw new Error(`CharacterStyleBindings: ${where} needs a non-empty material name`);
    }
    const style = binding.style;
    if (!(style.part in CharacterPart)) throw new Error(`CharacterStyleBindings: ${where} has an unknown part`);
    if (!(style.hairStrandAxis in HairStrandAxis)) throw new Error(`CharacterStyleBindings: ${where} has an unknown hair strand axis`);
    requireInRange(style.outlineWidth, 0, kMaximumOutlineWidth, `${where} outlineWidth`);
    requireInRange(style.hairShift, -kMaximumHairShift, kMaximumHairShift, `${where} hairShift`);
    if (style.outlineColor.length !== 3) throw new Error(`CharacterStyleBindings: ${where} outlineColor needs three components`);
    style.outlineColor.forEach((component) => requireInRange(component, 0, kMaximumOutlineColor, `${where} outlineColor`));
    if (!Number.isSafeInteger(style.head) || style.head < -1 || style.head >= headCount) {
        throw new Error(`CharacterStyleBindings: ${where} head must be -1 or a head binding index below ${headCount}`);
    }
}

function validateHead(head: CharacterHeadBinding, index: number): void {
    const where = `head binding ${index}`;
    if (!Number.isSafeInteger(head.node) || head.node < 0)
        throw new Error(`CharacterStyleBindings: ${where} needs a non-negative node index`);
    for (const [name, vector] of [
        ["origin", head.origin],
        ["forward", head.forward],
        ["up", head.up],
    ] as const) {
        if (vector.length !== 3 || !vector.every(Number.isFinite))
            throw new Error(`CharacterStyleBindings: ${where} ${name} needs three finite numbers`);
    }
    if (Math.abs(length3(head.forward) - 1) > kUnitTolerance || Math.abs(length3(head.up) - 1) > kUnitTolerance) {
        throw new Error(`CharacterStyleBindings: ${where} forward and up must be unit vectors`);
    }
    if (Math.abs(dot3(head.forward, head.up)) > kOrthogonalTolerance) {
        throw new Error(`CharacterStyleBindings: ${where} forward and up must be orthogonal`);
    }
}

function requireInRange(value: number, minimum: number, maximum: number, what: string): void {
    if (!Number.isFinite(value) || value < minimum || value > maximum) {
        throw new Error(`CharacterStyleBindings: ${what} must be a finite number in [${minimum}, ${maximum}], got ${value}`);
    }
}

function parseMaterialBinding(entry: unknown, index: number): CharacterMaterialBinding {
    const where = `materials[${index}]`;
    const record = asRecord(entry, where);
    rejectUnknownKeys(record, ["material", "match", "part", "outlineWidth", "outlineColor", "hairStrandAxis", "hairShift", "head"], where);
    const material = record["material"];
    if (typeof material !== "number" && typeof material !== "string") throw new Error(`${where}.material must be a material index or name`);
    const defaultMatch = typeof material === "number" ? MaterialMatch.Index : MaterialMatch.Name;
    return {
        match: parseEnum(record["match"], MaterialMatch, defaultMatch, `${where}.match`),
        material,
        style: {
            part: parseEnum(record["part"], CharacterPart, kDefaultMaterialStyle.part, `${where}.part`),
            outlineWidth: parseNumber(record["outlineWidth"], kDefaultMaterialStyle.outlineWidth, `${where}.outlineWidth`),
            outlineColor: parseVector3(record["outlineColor"], kDefaultMaterialStyle.outlineColor, `${where}.outlineColor`),
            hairStrandAxis: parseEnum(
                record["hairStrandAxis"],
                HairStrandAxis,
                kDefaultMaterialStyle.hairStrandAxis,
                `${where}.hairStrandAxis`,
            ),
            hairShift: parseNumber(record["hairShift"], kDefaultMaterialStyle.hairShift, `${where}.hairShift`),
            head: parseNumber(record["head"], kDefaultMaterialStyle.head, `${where}.head`),
        },
    };
}

function parseHead(entry: unknown, index: number): CharacterHeadBinding {
    const where = `heads[${index}]`;
    const record = asRecord(entry, where);
    rejectUnknownKeys(record, ["node", "origin", "forward", "up", "faceShadowMap"], where);
    const faceShadowMap = record["faceShadowMap"] ?? "";
    if (typeof faceShadowMap !== "string") throw new Error(`${where}.faceShadowMap must be a path string`);
    if (record["node"] === undefined) throw new Error(`${where}.node is required`);
    return {
        node: parseNumber(record["node"], 0, `${where}.node`),
        origin: parseVector3(record["origin"], [0, 0, 0], `${where}.origin`),
        forward: parseVector3(record["forward"], [0, 0, 1], `${where}.forward`),
        up: parseVector3(record["up"], [0, 1, 0], `${where}.up`),
        faceShadowMap,
    };
}

function parseEnum<Value extends number>(
    value: unknown,
    names: Readonly<Record<string, Value | string>>,
    fallback: Value,
    what: string,
): Value {
    if (value === undefined) return fallback;
    const resolved = typeof value === "string" && Object.hasOwn(names, value) ? names[value] : undefined;
    if (typeof resolved !== "number") {
        const accepted = Object.keys(names).filter((key) => Number.isNaN(Number(key)));
        throw new Error(`${what} must be one of ${accepted.join(", ")}, got ${JSON.stringify(value)}`);
    }
    return resolved;
}

function parseNumber(value: unknown, fallback: number, what: string): number {
    if (value === undefined) return fallback;
    if (typeof value !== "number" || !Number.isFinite(value))
        throw new Error(`${what} must be a finite number, got ${JSON.stringify(value)}`);
    return value;
}

function parseVector3(value: unknown, fallback: readonly [number, number, number], what: string): [number, number, number] {
    if (value === undefined) return [fallback[0], fallback[1], fallback[2]];
    if (
        !Array.isArray(value) ||
        value.length !== 3 ||
        !value.every((component) => typeof component === "number" && Number.isFinite(component))
    ) {
        throw new Error(`${what} must be three finite numbers, got ${JSON.stringify(value)}`);
    }
    return [value[0] as number, value[1] as number, value[2] as number];
}

function asRecord(value: unknown, what: string): Record<string, unknown> {
    if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error(`${what} must be an object`);
    return value as Record<string, unknown>;
}

function asList(value: unknown, what: string): unknown[] {
    if (!Array.isArray(value)) throw new Error(`${what} must be a list`);
    return value;
}

function rejectUnknownKeys(record: Record<string, unknown>, known: readonly string[], what: string): void {
    for (const key of Object.keys(record)) {
        if (!known.includes(key)) throw new Error(`${what} has unknown key '${key}' (known: ${known.join(", ")})`);
    }
}

function length3(vector: readonly number[]): number {
    return Math.hypot(vector[0]!, vector[1]!, vector[2]!);
}

function dot3(a: readonly number[], b: readonly number[]): number {
    return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}
