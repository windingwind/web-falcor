/**
 * SubsurfaceProfiles: which materials scatter light under the surface in SubsurfaceScattering, and how far.
 *
 * Each profile binding selects materials exactly as CharacterStyleBindings does (by index, exact name or name fragment,
 * MaterialMatch), so the skin materials of an imported character are chosen by name, e.g. `{ material: "skin",
 * match: "NameContains" }`. A binding gives the selected materials a Burley scatter distance per colour channel and a
 * strength. Later bindings override earlier ones, so a broad fragment can be refined by an exact name; materials no
 * binding selects do not scatter. A selector that matches no material is an error when the profiles are resolved, so a
 * misspelt name fails loudly instead of leaving the character unchanged.
 *
 * `SubsurfaceProfileBuffers` turns the profiles into the three GPU tables the shaders read (SubsurfaceScattering.slang
 * mirrors their layout): a profile index per material, a header per profile, and the separable kernel taps.
 */

import { ResourceBindFlags, type Buffer, type Device, type PropertyValue, type Scene } from "@web-falcor/falcor";
import { MaterialMatch, materialsMatching } from "../Stylize/CharacterStyleBindings.js";
import { buildSeparableKernel, type SeparableKernel, type RgbVector } from "./BurleyProfile.js";

/** One binding: a material selector and the scattering it assigns. */
export interface SubsurfaceProfileBinding {
    readonly match: MaterialMatch;
    /** A material index for MaterialMatch.Index, otherwise a name or name fragment. */
    readonly material: number | string;
    /** Burley scatter distance d per colour channel, in scene units (BurleyProfile.ts). */
    readonly scatterDistance: Readonly<RgbVector>;
    /** Blend between the unscattered (0) and the fully scattered (1) diffuse light. */
    readonly strength: number;
}

/**
 * Default scatter distance for metre-scaled characters seen at gallery distances (a few metres).
 * Channel ratios: measured skin. Jensen et al. ("A Practical Model for Subsurface Light Transport", SIGGRAPH 2001)
 * give skin1 sigma_s' = (0.74, 0.88, 1.01) /mm and sigma_a = (0.032, 0.17, 0.48) /mm; the diffuse mean free paths
 * 1 / sqrt(3 sigma_a (sigma_a + sigma_s')) are (3.67, 1.37, 0.68) mm, i.e. red : green : blue = 1 : 0.37 : 0.19.
 * Magnitude: art-directed. The physically matching Burley d in red is about 1 mm (the diffuse mean free path divided
 * by Christensen and Burley's scaling of about 3.5), which shifts a character's light by well under a pixel at a few
 * metres. 1 cm in red (a kernel reach of 16 cm, the size of a head) makes the softened terminator read there; the
 * pass conserves energy, so a larger distance blurs but never brightens. Lower it for face close-ups.
 */
export const kDefaultScatterDistance: Readonly<RgbVector> = [0.01, 0.0037, 0.0019];
// At d = 1 the kernel reaches 16 scene units (kKernelExtent); anything larger is a screen blur, not translucency, and a
// value that large is almost always a unit mistake (centimetres in a metre-scaled scene).
const kMaximumScatterDistance = 1;

/** Mirrors kNoProfile in SubsurfaceScattering.slang: the material does not scatter. */
const kNoProfile = 0xffffffff;
/** Bytes of one profile header: float strength, float radius, uint firstTap, uint tapCount. */
const kProfileHeaderBytes = 16;
/** Bytes of one tap: float3 channel weights and the float world offset. */
const kTapBytes = 16;

/** The profiles resolved against a scene's materials. */
export interface ResolvedSubsurfaceProfiles {
    readonly materialCount: number;
    /** Per material index: the binding that applies to it, or -1 when the material does not scatter. */
    readonly profileOfMaterial: readonly number[];
}

/** Immutable list of profile bindings; see the file comment. */
export class SubsurfaceProfiles {
    /** No bindings: nothing scatters. */
    static readonly kEmpty = new SubsurfaceProfiles([]);

    private constructor(private readonly mBindings: readonly SubsurfaceProfileBinding[]) {}

    /** Validates the bindings and builds the list; throws an Error naming the first invalid entry. */
    static create(bindings: readonly SubsurfaceProfileBinding[]): SubsurfaceProfiles {
        bindings.forEach((binding, index) => validateBinding(binding, index));
        return new SubsurfaceProfiles(bindings.map((binding) => ({ ...binding, scatterDistance: [...binding.scatterDistance] })));
    }

    /**
     * Parses the property form used by graph scripts:
     * `[{ material: "skin", match: "NameContains", scatterDistance: [0.01, 0.0037, 0.0019], strength: 1 }, ...]`.
     * `match` defaults to Index for numbers and Name for strings; scatterDistance and strength have defaults.
     */
    static fromValue(value: unknown): SubsurfaceProfiles {
        if (!Array.isArray(value)) throw new Error("the profiles must be a list");
        return SubsurfaceProfiles.create(value.map((entry, index) => parseBinding(entry, index)));
    }

    /** The property form accepted by fromValue. */
    toValue(): PropertyValue[] {
        return this.mBindings.map((binding) => ({
            material: binding.material,
            match: MaterialMatch[binding.match]!,
            scatterDistance: [...binding.scatterDistance],
            strength: binding.strength,
        }));
    }

    get bindings(): readonly SubsurfaceProfileBinding[] {
        return this.mBindings;
    }

    /** The binding of every material of `scene`; throws when a selector matches no material. */
    resolve(scene: Scene): ResolvedSubsurfaceProfiles {
        return this.resolveNames(scene.materials.map((material) => material.name ?? ""));
    }

    /** As resolve(), for a list of material names indexed by material id (scene-free, used by tests and tools). */
    resolveNames(materialNames: readonly string[]): ResolvedSubsurfaceProfiles {
        const profileOfMaterial = materialNames.map(() => -1);
        this.mBindings.forEach((binding, profile) => {
            const selected = materialsMatching(binding.match, binding.material, materialNames);
            if (selected.length === 0) {
                throw new Error(
                    `SubsurfaceProfiles: ${MaterialMatch[binding.match]} selector ${JSON.stringify(binding.material)} matches no material`,
                );
            }
            for (const material of selected) profileOfMaterial[material] = profile;
        });
        return { materialCount: materialNames.length, profileOfMaterial };
    }
}

/** The GPU tables of one frame's profiles. */
export interface SubsurfaceProfileTables {
    /** One uint per material: its profile index, or kNoProfile. */
    readonly materialProfiles: Buffer;
    /** One header per profile. */
    readonly profiles: Buffer;
    /** sampleCount taps per profile. */
    readonly taps: Buffer;
    readonly materialCount: number;
}

/**
 * GPU copy of resolved profiles for one pass: rebuilds the kernels and re-uploads only when the profiles, the sample
 * count, the scene or its material count change, so the pass can call update() every frame.
 */
export class SubsurfaceProfileBuffers {
    private mTables: SubsurfaceProfileTables | null = null;
    private mKernels: readonly SeparableKernel[] = [];
    private mProfiles: SubsurfaceProfiles | null = null;
    private mSampleCount = 0;
    private mScene: Scene | null = null;

    constructor(private readonly mDevice: Device) {}

    /** The tables of `profiles` resolved against `scene`; throws when a selector matches no material. */
    update(scene: Scene, profiles: SubsurfaceProfiles, sampleCount: number): SubsurfaceProfileTables {
        const stale =
            !this.mTables ||
            this.mProfiles !== profiles ||
            this.mSampleCount !== sampleCount ||
            this.mScene !== scene ||
            this.mTables.materialCount !== scene.materials.length;
        if (stale) {
            const resolved = profiles.resolve(scene);
            const kernels = profiles.bindings.map((binding) => buildSeparableKernel(binding.scatterDistance, sampleCount));
            this.mTables = {
                materialProfiles: this.upload(4, packMaterialProfiles(resolved)),
                profiles: this.upload(kProfileHeaderBytes, packProfileHeaders(profiles.bindings, kernels, sampleCount)),
                taps: this.upload(kTapBytes, packTaps(kernels)),
                materialCount: resolved.materialCount,
            };
            this.mKernels = kernels;
            this.mProfiles = profiles;
            this.mSampleCount = sampleCount;
            this.mScene = scene;
        }
        return this.mTables!;
    }

    /** The kernel of every profile from the last update (CPU copy, for tools and tests). */
    get kernels(): readonly SeparableKernel[] {
        return this.mKernels;
    }

    private upload(elementBytes: number, data: Uint32Array): Buffer {
        const elementCount = data.byteLength / elementBytes;
        return this.mDevice.createStructuredBuffer(elementBytes, elementCount, ResourceBindFlags.ShaderResource, data);
    }
}

// Every table holds at least one element, so no structured buffer is empty on scenes without materials or profiles.
function packMaterialProfiles(resolved: ResolvedSubsurfaceProfiles): Uint32Array {
    const words = new Uint32Array(Math.max(1, resolved.materialCount)).fill(kNoProfile);
    resolved.profileOfMaterial.forEach((profile, material) => (words[material] = profile < 0 ? kNoProfile : profile));
    return words;
}

function packProfileHeaders(
    bindings: readonly SubsurfaceProfileBinding[],
    kernels: readonly SeparableKernel[],
    sampleCount: number,
): Uint32Array {
    const words = new Uint32Array(Math.max(1, bindings.length) * (kProfileHeaderBytes / 4));
    const floats = new Float32Array(words.buffer);
    bindings.forEach((binding, profile) => {
        const base = profile * (kProfileHeaderBytes / 4);
        floats[base + 0] = binding.strength;
        floats[base + 1] = kernels[profile]!.radius;
        words[base + 2] = profile * sampleCount;
        words[base + 3] = sampleCount;
    });
    return words;
}

function packTaps(kernels: readonly SeparableKernel[]): Uint32Array {
    const tapCount = kernels.reduce((total, kernel) => total + kernel.offsets.length, 0);
    const floats = new Float32Array(Math.max(1, tapCount) * (kTapBytes / 4));
    let tap = 0;
    for (const kernel of kernels) {
        kernel.offsets.forEach((offset, index) => {
            floats.set([...kernel.weights[index]!, offset], tap * 4);
            tap++;
        });
    }
    return new Uint32Array(floats.buffer);
}

function validateBinding(binding: SubsurfaceProfileBinding, index: number): void {
    const where = `profile ${index}`;
    if (binding.match === MaterialMatch.Index) {
        if (typeof binding.material !== "number" || !Number.isSafeInteger(binding.material) || binding.material < 0) {
            throw new Error(`SubsurfaceProfiles: ${where} needs a non-negative integer material index`);
        }
    } else if (typeof binding.material !== "string" || binding.material.length === 0) {
        throw new Error(`SubsurfaceProfiles: ${where} needs a non-empty material name`);
    }
    const distances = binding.scatterDistance;
    const validDistances =
        distances.length === 3 &&
        distances.every((distance) => Number.isFinite(distance) && distance >= 0 && distance <= kMaximumScatterDistance);
    if (!validDistances) {
        throw new Error(
            `SubsurfaceProfiles: ${where} scatterDistance must be three numbers in [0, ${kMaximumScatterDistance}], got ${JSON.stringify(distances)}`,
        );
    }
    if (!Number.isFinite(binding.strength) || binding.strength < 0 || binding.strength > 1) {
        throw new Error(`SubsurfaceProfiles: ${where} strength must be a finite number in [0, 1], got ${binding.strength}`);
    }
}

function parseBinding(entry: unknown, index: number): SubsurfaceProfileBinding {
    const where = `profiles[${index}]`;
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) throw new Error(`${where} must be an object`);
    const record = entry as Record<string, unknown>;
    const known = ["material", "match", "scatterDistance", "strength"];
    for (const key of Object.keys(record)) {
        if (!known.includes(key)) throw new Error(`${where} has unknown key '${key}' (known: ${known.join(", ")})`);
    }
    const material = record["material"];
    if (typeof material !== "number" && typeof material !== "string") throw new Error(`${where}.material must be a material index or name`);
    return {
        match: parseMatch(record["match"], typeof material === "number" ? MaterialMatch.Index : MaterialMatch.Name, `${where}.match`),
        material,
        scatterDistance: parseVector3(record["scatterDistance"], kDefaultScatterDistance, `${where}.scatterDistance`),
        strength: parseNumber(record["strength"], 1, `${where}.strength`),
    };
}

function parseMatch(value: unknown, fallback: MaterialMatch, what: string): MaterialMatch {
    if (value === undefined) return fallback;
    const resolved =
        typeof value === "string" && Object.hasOwn(MaterialMatch, value) ? MaterialMatch[value as keyof typeof MaterialMatch] : undefined;
    if (typeof resolved !== "number") throw new Error(`${what} must be one of Index, Name, NameContains, got ${JSON.stringify(value)}`);
    return resolved;
}

function parseNumber(value: unknown, fallback: number, what: string): number {
    if (value === undefined) return fallback;
    if (typeof value !== "number" || !Number.isFinite(value))
        throw new Error(`${what} must be a finite number, got ${JSON.stringify(value)}`);
    return value;
}

function parseVector3(value: unknown, fallback: Readonly<RgbVector>, what: string): RgbVector {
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
