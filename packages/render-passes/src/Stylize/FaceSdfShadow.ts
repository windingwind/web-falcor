/**
 * FaceSdfShadow: the art-directed face shadow of anime characters, from a head-space threshold map selected by the light
 * direction (the face shadow of Guilty Gear Xrd, Dragon Ball FighterZ, Guilty Gear Strive and Genshin-style characters).
 *
 * Faces are not shaded by their normals. Each frame the pass evaluates every head binding of CharacterStyleBindings
 * with the scene's animation node pose (Scene.getAnimationNodePose), expresses the key light in the head frame, and
 * turns its horizontal angle into a threshold t (FaceShadowMap.ts holds the conventions and the CPU mirror). A face
 * pixel samples the head's threshold map at its head-planar coordinates (posW projected onto the head's side and up
 * axes) or at its texture coordinates, mirrored when the light comes from the character's right, and is shadowed when
 * the map value does not exceed t. The shadow therefore keeps its painted shape and follows the head as it turns.
 *
 * Threshold maps: a head's `faceShadowMap` path (loaded by initAsync, i.e. RenderGraph.init(), threshold in the red
 * channel, read as linear data), or a texture handed over with setFaceShadowMapTexture under that path; heads without
 * a path use the built-in procedural map (generateFaceShadowMap). One full-screen dispatch per map in use.
 *
 * Pose tracking: while the bindings have heads, the pass turns on the scene's pose tracking (setScene and every
 * execute; it never turns it off, since other consumers may rely on it). A head without an evaluated pose (tracking was
 * just enabled and Scene.animate has not run since, or the scene has no animation graph) is left unshadowed for that
 * frame and listed in `unposedHeads`; frame loops call Scene.animate before executing the graph, so their first frame
 * is posed. A head node outside an existing animation graph is a binding error and throws.
 *
 * Inputs : color, style (CharacterStyleMask), posW (GBufferRaster; w = 0 without geometry), texC (optional; needed by
 *          the TextureCoordinates mapping)
 * Outputs: dst (color times the shadow tint on shadowed face pixels, all other pixels bit-identical),
 *          faceShadow (optional; r = coverage, 1 = shadow, g = map value, b = light threshold, a = 1 on face pixels)
 * Stateless apart from the threshold map textures and the per-frame head table.
 */

import {
    AssetResolver,
    ComputePass,
    LightType,
    Logger,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    createTextureFromFile,
    registerRenderPass,
    type Buffer,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
    type float4x4,
} from "@web-falcor/falcor";
import { CharacterStyleBindings, type CharacterHeadBinding } from "./CharacterStyleBindings.js";
import {
    faceShadowThreshold,
    generateFaceShadowMap,
    headFrameProjection,
    worldDirectionToLocal,
    type FaceShadowMap,
    type HeadFrameProjection,
    type HeadLightThreshold,
    type Vec3,
} from "./FaceShadowMap.js";
import { addColorOutput, addTexInput, dummyTexture } from "./StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "FaceSdfShadow";
const kShaderFile = "RenderPasses/Stylize/FaceSdfShadow.cs.slang";

/** Bytes of one head record; mirrors FaceShadowHead in FaceSdfShadow.cs.slang. */
const kHeadRecordBytes = 48;
const kHeadRecordWords = kHeadRecordBytes / 4;
// Map slot of the procedural map; loaded maps take the following slots in the order of the head bindings.
const kProceduralMapSlot = 0;
// Anti-aliasing band in threshold units; a quarter of the range already smears the boundary over a quarter turn.
const kMaximumSoftness = 0.25;
// Face sizes are node-local; 1e-3 to 100 covers rigs in metres, centimetres and scaled-down exports.
const kMinimumFaceSize = 1e-3;
const kMaximumFaceSize = 100;
// Elevation is measured from the head's horizontal plane, so 90 deg (a vertical light) is the largest fade start.
const kMaximumElevationDegrees = 90;

/** How a face pixel finds its point on the threshold map. Values mirror kMapping* in FaceSdfShadow.cs.slang. */
export enum FaceShadowMapping {
    /** posW projected onto the head's side and up axes, faceSize node-local units per map edge; works on any mesh. */
    HeadPlanar = 0,
    /** The mesh texture coordinates (texC input), for maps painted in the face texture's UV layout. */
    TextureCoordinates = 1,
}

/** Where the light direction comes from. */
export enum FaceShadowLight {
    /** The scene's first active directional or distant light; without one the faces stay unshadowed. */
    SceneKeyLight = 0,
    /** `lightDirection`, a world-space direction towards the light. */
    Explicit = 1,
}

/** The pass settings; see the property table in docs/face-sdf-shadow.md. */
export interface FaceSdfShadowSettings {
    readonly strength: number;
    readonly shadowColor: Vec3;
    readonly softness: number;
    readonly mapping: FaceShadowMapping;
    readonly faceSize: number;
    readonly light: FaceShadowLight;
    readonly lightDirection: Vec3;
    readonly elevationFadeStart: number;
}

/** Defaults: a warm, slightly rose multiply as in most anime face shadows, a 2 % anti-aliasing band, a 25 cm face. */
export const kDefaultFaceSdfShadowSettings: FaceSdfShadowSettings = {
    strength: 1,
    shadowColor: [0.75, 0.6, 0.6],
    softness: 0.02,
    mapping: FaceShadowMapping.HeadPlanar,
    // An adult or anime head is about 0.22-0.25 m tall (VRM rigs are in metres); the map square covers the face.
    faceSize: 0.25,
    light: FaceShadowLight.SceneKeyLight,
    lightDirection: [0, 0, 1],
    // Up to 60 deg the azimuth is well defined and a high key light still paints the side shadow.
    elevationFadeStart: 60,
};

/** One head's state for the current frame (CPU side of FaceShadowHead). */
export interface FaceShadowHeadFrame {
    /** Null when the head's node had no evaluated pose. */
    readonly projection: HeadFrameProjection | null;
    readonly light: HeadLightThreshold;
    readonly mapSlot: number;
    /** False when the head has no pose or the scene has no key light: its face pixels pass through unshadowed. */
    readonly active: boolean;
}

/** Art-directed anime face shadow from a head-space threshold map; see the file comment. */
export class FaceSdfShadow extends RenderPass {
    private mBindings: CharacterStyleBindings = CharacterStyleBindings.kEmpty;
    private mSettings: FaceSdfShadowSettings = kDefaultFaceSdfShadowSettings;

    private mPass: ComputePass | null = null;
    private mHeadBuffer: Buffer | null = null;
    private mProceduralMap: Texture | null = null;
    /** Threshold map textures by binding path (loaded by initAsync or provided by setFaceShadowMapTexture). */
    private readonly mLoadedMaps = new Map<string, Texture>();
    private mUnposedHeads: readonly number[] = [];
    private mHeadFrames: readonly FaceShadowHeadFrame[] = [];
    /** Scene for which the missing animation graph was reported, so the warning appears once. */
    private mWarnedScene: Scene | null = null;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying any of it; an invalid value throws and keeps the previous state. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const current = this.mSettings;
        const bindings = reader.structured("bindings", this.mBindings, (value) => CharacterStyleBindings.fromValue(value));
        const settings: FaceSdfShadowSettings = {
            strength: reader.number("strength", current.strength, 0, 1),
            shadowColor: reader.structured("shadowColor", current.shadowColor, parseShadowColor),
            softness: reader.number("softness", current.softness, 0, kMaximumSoftness),
            mapping: reader.enumeration("faceMapping", current.mapping, FaceShadowMapping),
            faceSize: reader.number("faceSize", current.faceSize, kMinimumFaceSize, kMaximumFaceSize),
            light: reader.enumeration("light", current.light, FaceShadowLight),
            lightDirection: reader.structured("lightDirection", current.lightDirection, parseDirection),
            elevationFadeStart: reader.number("elevationFadeStart", current.elevationFadeStart, 0, kMaximumElevationDegrees),
        };
        reader.rejectUnknown();
        this.mBindings = bindings;
        this.mSettings = settings;
        this.enablePoseTracking();
    }

    /** Every property, enums by name; feeding it back to setProperties is a no-op. */
    override getProperties(): Properties {
        const settings = this.mSettings;
        return new Properties({
            bindings: this.mBindings.toValue(),
            strength: settings.strength,
            shadowColor: [...settings.shadowColor],
            softness: settings.softness,
            faceMapping: FaceShadowMapping[settings.mapping]!,
            faceSize: settings.faceSize,
            light: FaceShadowLight[settings.light]!,
            lightDirection: [...settings.lightDirection],
            elevationFadeStart: settings.elevationFadeStart,
        });
    }

    get bindings(): CharacterStyleBindings {
        return this.mBindings;
    }

    get settings(): FaceSdfShadowSettings {
        return this.mSettings;
    }

    /** Head indices left unshadowed in the last execute because no node pose was available. */
    get unposedHeads(): readonly number[] {
        return this.mUnposedHeads;
    }

    /** Per head, the projection, light threshold and map slot of the last execute (for tools and tests). */
    get headFrames(): readonly FaceShadowHeadFrame[] {
        return this.mHeadFrames;
    }

    /**
     * Uses `texture` (threshold in r, linear) for every head whose faceShadowMap is `path`, instead of loading the file;
     * e.g. a map generated at run time. The pass does not take ownership.
     */
    setFaceShadowMapTexture(path: string, texture: Texture): void {
        if (path.length === 0) throw new Error(`${kPassName}: a face shadow map needs a non-empty path`);
        this.mLoadedMaps.set(path, texture);
    }

    override setScene(scene: Scene | null): void {
        super.setScene(scene);
        this.enablePoseTracking();
    }

    /** Loads the faceShadowMap files of the head bindings that are not loaded or provided yet. */
    override async initAsync(): Promise<void> {
        for (const head of this.mBindings.headBindings) {
            const path = head.faceShadowMap;
            if (path.length === 0 || this.mLoadedMaps.has(path)) continue;
            const url = await AssetResolver.getDefaultResolver().resolvePath(path);
            if (!url) throw new RuntimeError(`${kPassName}: can't find face shadow map '${path}'`);
            const texture = await createTextureFromFile(this.device, url, false, false);
            if (!texture) throw new RuntimeError(`${kPassName}: failed to load face shadow map '${path}'`);
            this.mLoadedMaps.set(path, texture);
        }
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        addTexInput(reflection, "color", "Color to shade");
        addTexInput(reflection, "style", "CharacterStyleMask style output (part, head index + 1)");
        addTexInput(reflection, "posW", "World position (GBufferRaster posW; w = 0 without geometry)");
        addTexInput(reflection, "texC", "Texture coordinates (GBufferRaster texC), for the TextureCoordinates mapping", true);
        addColorOutput(reflection, "dst", "Color with the face shadow", width, height);
        addColorOutput(
            reflection,
            "faceShadow",
            "Face shadow coverage (r), map value (g), light threshold (b), face (a)",
            width,
            height,
            true,
        );
        return reflection;
    }

    override execute(context: RenderContext, renderData: RenderData): void {
        const color = renderData.getTexture("color");
        const style = renderData.getTexture("style");
        const position = renderData.getTexture("posW");
        const destination = renderData.getTexture("dst");
        if (!color || !style || !position || !destination) return;
        const textureCoordinates = renderData.getTexture("texC");
        validateInputSizes(destination, [color, style, position, ...(textureCoordinates ? [textureCoordinates] : [])]);
        if (this.mSettings.mapping === FaceShadowMapping.TextureCoordinates && !textureCoordinates) {
            throw new RuntimeError(`${kPassName}: the TextureCoordinates mapping needs the texC input`);
        }

        const maps = this.mapsBySlot();
        this.enablePoseTracking();
        const frames = this.evaluateHeads(maps.slotOfPath);
        this.mHeadFrames = frames;
        this.mUnposedHeads = frames.flatMap((frame, index) => (frame.projection ? [] : [index]));
        const heads = this.uploadHeads(frames);
        const usedSlots = new Set([kProceduralMapSlot, ...frames.map((frame) => frame.mapSlot)]);

        this.mPass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.mPass.getRootVar();
        const constants = root["CB"];
        constants["gFrameDim"] = [destination.width, destination.height];
        constants["gHeadCount"] = frames.length;
        constants["gMapping"] = this.mSettings.mapping;
        constants["gSoftness"] = this.mSettings.softness;
        constants["gStrength"] = this.mSettings.strength;
        constants["gShadowColor"] = [...this.mSettings.shadowColor];
        root["gColor"] = color;
        root["gStyle"] = style;
        root["gPosW"] = position;
        root["gTexC"] = textureCoordinates ?? dummyTexture(this.device, `${kPassName}:texC`);
        root["gHeads"] = heads;
        root["gDst"] = destination;
        root["gFaceShadow"] = renderData.getTexture("faceShadow") ?? dummyTexture(this.device, `${kPassName}:faceShadow`);
        maps.textures.forEach((texture, slot) => {
            if (!usedSlots.has(slot)) return;
            constants["gMapSlot"] = slot;
            root["gThresholdMap"] = texture;
            this.mPass!.execute(context, destination.width, destination.height);
        });
    }

    /** Map textures by slot (0 = procedural) and the slot of every loaded path; throws for a path that is not loaded. */
    private mapsBySlot(): { readonly textures: readonly Texture[]; readonly slotOfPath: ReadonlyMap<string, number> } {
        this.mProceduralMap ??= createMapTexture(this.device, generateFaceShadowMap());
        const textures: Texture[] = [this.mProceduralMap];
        const slotOfPath = new Map<string, number>();
        for (const head of this.mBindings.headBindings) {
            const path = head.faceShadowMap;
            if (path.length === 0 || slotOfPath.has(path)) continue;
            const texture = this.mLoadedMaps.get(path);
            if (!texture) {
                throw new RuntimeError(
                    `${kPassName}: face shadow map '${path}' is not loaded; await RenderGraph.init() after changing the bindings, ` +
                        "or provide it with setFaceShadowMapTexture",
                );
            }
            slotOfPath.set(path, textures.length);
            textures.push(texture);
        }
        return { textures, slotOfPath };
    }

    /** The projection and light threshold of every head binding for this frame. */
    private evaluateHeads(slotOfPath: ReadonlyMap<string, number>): FaceShadowHeadFrame[] {
        const heads = this.mBindings.headBindings;
        if (heads.length === 0) return [];
        const scene = this.scene;
        if (!scene) throw new RuntimeError(`${kPassName}: head bindings need a scene`);
        const lightWorld = this.lightDirection(scene);
        return heads.map((head, index) => {
            const mapSlot = head.faceShadowMap.length > 0 ? slotOfPath.get(head.faceShadowMap)! : kProceduralMapSlot;
            const world = this.headNodeWorld(scene, head, index);
            if (!world) return { projection: null, light: kNoShadow, mapSlot, active: false };
            const projection = headFrameProjection(head, world, this.mSettings.faceSize);
            if (!lightWorld) return { projection, light: kNoShadow, mapSlot, active: false };
            const lightLocal = worldDirectionToLocal(world, lightWorld);
            const light = faceShadowThreshold(lightLocal, projection.axes, this.mSettings.elevationFadeStart);
            return { projection, light, mapSlot, active: true };
        });
    }

    /** The world matrix of a head's node this frame, or null when the scene has not evaluated a pose. */
    private headNodeWorld(scene: Scene, head: CharacterHeadBinding, index: number): float4x4 | null {
        const nodeCount = scene.getAnimationNodeCount();
        if (nodeCount === 0) {
            if (this.mWarnedScene !== scene) {
                Logger.warning(`${kPassName}: the scene has no animation graph, so head nodes have no pose; faces stay unshadowed`);
                this.mWarnedScene = scene;
            }
            return null;
        }
        if (head.node >= nodeCount) {
            throw new RuntimeError(
                `${kPassName}: head binding ${index} names node ${head.node}, but the scene's animation graph has ${nodeCount} nodes`,
            );
        }
        return scene.getAnimationNodePose(head.node)?.world ?? null;
    }

    /** World direction towards the light, or null when the scene has no key light. */
    private lightDirection(scene: Scene): Vec3 | null {
        if (this.mSettings.light === FaceShadowLight.Explicit) return this.mSettings.lightDirection;
        const key = scene.activeLights.find(
            (light) => (light.type === LightType.Directional || light.type === LightType.Distant) && light.dirW,
        );
        return key?.dirW ? [-key.dirW.x, -key.dirW.y, -key.dirW.z] : null;
    }

    /** Writes the head records (layout FaceShadowHead) into a buffer that grows with the head count. */
    private uploadHeads(frames: readonly FaceShadowHeadFrame[]): Buffer {
        const records = packHeadRecords(frames);
        const count = records.length / kHeadRecordWords;
        if (!this.mHeadBuffer || this.mHeadBuffer.elementCount < count) {
            this.mHeadBuffer = this.device.createStructuredBuffer(kHeadRecordBytes, count, ResourceBindFlags.ShaderResource, records);
        } else {
            this.mHeadBuffer.setBlob(records);
        }
        return this.mHeadBuffer;
    }

    private enablePoseTracking(): void {
        if (this.scene && this.mBindings.headBindings.length > 0) this.scene.setAnimationPoseTracking(true);
    }
}

/** Light state of an inactive head (no pose or no key light). */
const kNoShadow: HeadLightThreshold = { threshold: 0, mirrored: false };

/** Packs head frames into the FaceShadowHead layout; at least one record, so the buffer is never empty. */
function packHeadRecords(frames: readonly FaceShadowHeadFrame[]): Uint32Array {
    const records = new Uint32Array(Math.max(frames.length, 1) * kHeadRecordWords);
    const floats = new Float32Array(records.buffer);
    frames.forEach((frame, index) => {
        const base = index * kHeadRecordWords;
        if (frame.projection) {
            floats.set(frame.projection.uRow, base);
            floats.set(frame.projection.vRow, base + 4);
        }
        floats[base + 8] = frame.light.threshold;
        records[base + 9] = frame.light.mirrored ? 1 : 0;
        records[base + 10] = frame.mapSlot;
        records[base + 11] = frame.active ? 1 : 0;
    });
    return records;
}

/** An R32Float texture holding a threshold map. */
function createMapTexture(device: Device, map: FaceShadowMap): Texture {
    return device.createTexture2D(map.width, map.height, ResourceFormat.R32Float, 1, 1, map.data, ResourceBindFlags.ShaderResource);
}

function parseShadowColor(value: unknown): Vec3 {
    const valid =
        Array.isArray(value) && value.length === 3 && value.every((c) => typeof c === "number" && Number.isFinite(c) && c >= 0 && c <= 1);
    if (!valid) throw new Error(`must be three numbers in [0, 1] (a linear multiplier), got ${JSON.stringify(value)}`);
    return [value[0], value[1], value[2]];
}

function parseDirection(value: unknown): Vec3 {
    const valid = Array.isArray(value) && value.length === 3 && value.every((c) => typeof c === "number" && Number.isFinite(c));
    if (!valid || Math.hypot(value[0], value[1], value[2]) === 0) {
        throw new Error(`must be three finite numbers of non-zero length (towards the light), got ${JSON.stringify(value)}`);
    }
    return [value[0], value[1], value[2]];
}

/** Every input must match the output size: the kernel addresses all of them by the same pixel. */
function validateInputSizes(destination: Texture, inputs: readonly Texture[]): void {
    for (const input of inputs) {
        if (input.width !== destination.width || input.height !== destination.height) {
            throw new Error(
                `${kPassName}: an input is ${input.width}x${input.height} but the output is ${destination.width}x${destination.height}`,
            );
        }
    }
}

registerRenderPass(kPassName, (device, properties) => new FaceSdfShadow(device, properties), {
    desc: "Art-directed anime face shadow from a head-space threshold map selected by the light direction, mirrored left/right",
});
