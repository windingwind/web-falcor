/**
 * V2R unified driver, browser side (integration INT, 2026-11-13). Served by driver.mjs from the web-falcor checkout (v2r/).
 * One driver for single-shot graphs and frame sequences (merged from driver/app.ts + driver_temporal/app.ts; all old calls keep
 * their signatures):
 *   init / loadScene / setCamera / setInputs / clearInputs / loadPass / passes / programCache / run(IR)   (spike API)
 *   beginSeq / stepSeq / endSeq / cameraCut / setFps / adapterReport                                       (sequence API)
 *   catalog()   registered pass types with default params and typed I/O fields from reflect() (pass catalog source)
 * stepSeq frame hooks (stack/3.1, all opt-in, so stack/3 items replay unchanged): `frameIndex` (frame clock of datamosh,
 * impact frames, speed lines), `shake` (event camera shake on the item camera) and `shutter` (multi-clock shutter
 * sub-samples, box-accumulated); see frame-controls.ts, item-camera.ts and shutter-frames.ts.
 * Stack/4 deformation hook (opt-in): `deformation` on a stepSeq frame or a run() still installs the WorldBend /
 * ConsistentDeformationStage fold of that sample's explicit time and previous time before the scene is posed; samples
 * without it render without a stage. See deformation-hook.ts.
 * run() takes the typed graph IR (graph.json, see ir/) and returns images, per-pass GPU ms, timings and errors.
 */
import {
    Buffer, Device, Profiler, initProgramSystem, GltfImporter, EnvMap, RenderGraph, createPass, float3,
    RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, registerRenderPass, Properties,
    loadPluginLibrary, getRegisteredRenderPasses, PluginManager, FieldVisibility, FieldType,
    initScripting, runSceneScript, runSceneModule, runPbrtScene, runMitsubaScene,
    type Scene, type CompileData, type RenderContext, type RenderData,
} from "@web-falcor/falcor";
import { WorldParticlePhysics } from "@web-falcor/render-passes";
import {
    applyAnimationPolicy, attachLightAnimationNode, countAnimatedLights, getLightAnimationMode, parseFrameIndex, parseLightAnimationMode, poseScene, restoreLighting,
    sampleFrame, sampleStillPhysics, snapshotLighting,
} from "./frame-controls.js";
import { applyItemCamera, applyPerspectiveFovY, applyShakenItemCamera, createCameraShake, type ItemCamera, type ItemCameraShake } from "./item-camera.js";
import { applyHeldOutView, parseHeldOutView } from "./project/held-out-view.js";
import { effectiveWarmup, parseAccumulate, parseSequence, sequenceSteps } from "./project/render-protocol.mjs";
import { executeAccumulated, runSequence } from "./project/render-run.js";
import { renderShutterSubSamples, type ItemShutterRequest } from "./shutter-frames.js";
import { clearItemDeformation, installItemDeformation, type ItemDeformation } from "./deformation-hook.js";

import { buildGraph, checkPhysicsGraph, PhysicsGeometry, scheduleAction, type GraphSpec, type PhysicsCheck, type PhysicsGeometrySpec } from "./physics-geometry.js";
import { readReplayGraph } from "./replay-recipe-reader.js";

import { setItemAreaLights, type ItemAreaLight } from "./area-light-controls.js";

import {
    MaterialInputError, MaterialProgramError, applyMaterialPlan, listItemMaterials, listMaterialProgram, resolveMaterialProgram, listObjectMaterials, materialNames, resetMaterials, setMaterial,
    setMaterialList, type ItemMaterialEdit, type MaterialFactors, type MaterialTarget,
} from "./material-controls.js";
import { LightingInputError, type EvaluatedLighting } from "./scene-light-program.js";
import {
    installSceneLighting, loadEnvironmentPresets, missingEnvironmentPresets, rememberSceneLighting, resolveSceneLighting, type LightingScope,
} from "./scene-light-rig.js";

type Cam = ItemCamera;
/** One stepSeq frame. frameIndex, presentationTime, shake and shutter are the stack/3.1 hooks. */
type SeqFrame = {
    camera?: Cam; aspect?: number; bind?: Record<string, string>; cut?: boolean; time?: number; readback?: string[]; state?: string[];
    /** Presentation frame index for passes with a frameIndex property; absent keeps their graph value (stack/3). */
    frameIndex?: number;
    /** Absolute solver step; absent samples physics at the scene time. */
    physicsStep?: number;
    physicsReadback?: string[];
    /** Presentation time of the shake events; defaults to the frame's scene time. */
    presentationTime?: number;
    /** Event camera shake layered on this frame's camera (needs `camera`). */
    shake?: ItemCameraShake;
    /** Render the frame as shutter sub-samples (needs frameIndex; cameras and times come from the request). */
    shutter?: ItemShutterRequest;
    /** Stack/4: the scene deformation of this frame (explicit time and previous time); absent renders without a stage. */
    deformation?: ItemDeformation;
};
type SceneLoadOptions = { lightAnimation?: string };
type IR = GraphSpec & { lighting?: unknown; materials?: unknown };

let device: Device;
let profiler: Profiler;
let scene: Scene | null = null;
/** The graph a beginSeq call built and the frame counter of its stepSeq calls. */
type Sequence = { g: RenderGraph; physics?: PhysicsGeometry; lighting?: LightingScope; o: { width: number; height: number; withScene?: boolean }; marked: Set<string>; t: number };
let seq: Sequence | null = null;
let physicsBusy = false;
const inputs = new Map<string, { w: number; h: number; data: Float32Array; ver: number }>();
const alias = new Map<string, string>();   // V2RInput key -> stored input key (per-frame binding)
let inputVer = 0;
type TClock = { epoch: number; fps: number; cut(): number };
const tclock = (): TClock => ((globalThis as unknown as { __v2rTemporalClock?: TClock }).__v2rTemporalClock ??= { epoch: 0, fps: 24, cut() { return ++this.epoch; } });
const logs: string[] = [];
for (const k of ["log", "warn", "error"] as const) {
    const orig = console[k].bind(console);
    console[k] = (...a: unknown[]) => { logs.push(`[${k}] ${a.map(String).join(" ")}`.slice(0, 2000)); orig(...a); };
}

/** Source pass: uploads a host-provided RGBA32F image (same inputs for torch-vs-Slang comparisons). */
class V2RInput extends RenderPass {
    private key: string;
    private uploaded = "";
    constructor(dev: Device, props: Properties) { super(dev); this.key = props.get("key", ""); }
    override getProperties(): Properties { return new Properties({ key: this.key }); }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addOutput("dst", "host image").texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess);
        return r;
    }
    override execute(_ctx: RenderContext, rd: RenderData): void {
        const k = alias.get(this.key) ?? this.key;
        const dst = rd.getTexture("dst"); const img = inputs.get(k);
        if (!dst || !img) return;
        const tag = `${k}:${img.ver}:${dst.width}`;
        if (this.uploaded === tag) return;
        dst.setSubresourceBlob(0, 0, img.data); this.uploaded = tag;
    }
}
registerRenderPass("V2RInput", (d, p) => new V2RInput(d, p), { desc: "host image source (V2R)" });

const b64 = (u8: Uint8Array) => { let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const parseEdge = (e: string | { src: string; dst: string }) => typeof e === "string" ? e.split(/\s*(?:->|→)\s*/) as [string, string] : [e.src, e.dst] as [string, string];

/** One stepSeq frame as shutter sub-samples (stack/3.1): checks the request against the frame, renders, encodes. */
async function renderShutterFrame(
    sequence: Sequence, f: SeqFrame, request: ItemShutterRequest, frameIndex: number | undefined, aspect: number,
): Promise<Record<string, unknown>> {
    if (frameIndex === undefined) throw new Error("A shutter frame needs frameIndex: it addresses the shutter's presentation frame.");
    if (f.camera || f.time !== undefined) {
        throw new Error("A shutter frame takes its cameras and scene times from shutter.cameras and shutter.sourceTimes, not camera/time.");
    }
    if (!scene) throw new Error("A shutter frame needs a loaded scene.");
    const rendered = await renderShutterSubSamples({
        renderContext: device.renderContext, graph: sequence.g, scene, withScene: sequence.o.withScene !== false,
        request, frameIndex, aspect, cut: f.cut === true, readbacks: f.readback ?? [],
        shake: f.shake ? createCameraShake(f.shake) : undefined,
        refreshLighting: sequence.lighting?.refreshAnimatedLights,
        prepareGeometry: sequence.physics ? (time, cut) => sequence.physics!.sample(time, undefined, cut) : undefined,
    });
    await new Promise((r) => setTimeout(r, 30));
    const images: Record<string, unknown> = {};
    for (const name of f.readback ?? []) {
        const image = rendered.images.get(name);
        images[name] = image ? { w: image.width, h: image.height, format: image.format, b64: b64(new Uint8Array(image.data.buffer)) } : null;
    }
    return { images, frameMs: rendered.frameMs, posed: rendered.posed, shutter: rendered.shutter };
}

/**
 * Stack/4 deformation hook for one sample: installs the request's stage (recording the evaluated times and angles in
 * `res.deformation`), or removes a stage an earlier hooked sample left, before the scene is posed.
 */
function applyFrameDeformation(res: Record<string, unknown>, request: ItemDeformation | undefined, frameTime: number, withScene: boolean): void {
    if (!request) { clearItemDeformation(scene); return; }
    if (!scene || !withScene) throw new Error("A deformed sample needs a loaded scene bound to the graph.");
    res.deformation = installItemDeformation(scene, request, frameTime);
}

/** Reads texture outputs and opt-in raw graph buffers after the graph has run. */
async function readGraphOutputs(graph: RenderGraph, names: readonly string[]): Promise<Record<string, unknown>> {
    const outputs: Record<string, unknown> = {};
    for (const name of names) {
        const resource = graph.getOutputResource(name);
        if (resource instanceof Buffer) {
            const bytes = await device.renderContext.readBuffer(resource);
            outputs[name] = { format: "raw", byteLength: bytes.byteLength, b64: b64(bytes) };
            continue;
        }
        const texture = graph.getOutput(name);
        if (!texture) {
            outputs[name] = null;
            continue;
        }
        const bytes = await device.renderContext.readTextureSubresource(texture);
        outputs[name] = { w: texture.width, h: texture.height, format: texture.gpuFormat, b64: b64(bytes) };
    }
    return outputs;
}

function lightingError(error: unknown): { ok: false; errors: string[] } {
    if (!(error instanceof LightingInputError) && !(error instanceof MaterialProgramError)) throw error;
    return { ok: false, errors: [error.message] };
}

/** The material plan of a render: item edits plus ir.materials (validated before anything is written). */
function renderMaterials(ir: IR, withScene: boolean): Map<number, ItemMaterialEdit> | undefined {
    if (!scene || !withScene) {
        if (ir.materials === undefined || (Array.isArray(ir.materials) && !ir.materials.length)) return undefined;
        throw new MaterialProgramError("materials: edits need a loaded scene");
    }
    return resolveMaterialProgram(scene, ir.materials);
}

function renderLighting(ir: IR, withScene: boolean, isolateExisting: boolean): EvaluatedLighting | undefined {
    const edits = ir.lighting;
    if (edits === undefined && !isolateExisting) return undefined;
    if (!withScene || !scene) {
        if (edits === undefined || (Array.isArray(edits) && !edits.length)) return undefined;
        throw new LightingInputError("lighting: edits need a loaded scene");
    }
    return resolveSceneLighting(scene, edits);
}

type SeqOptions = { width: number; height: number; withScene?: boolean; fps?: number; physics?: PhysicsGeometrySpec };
type SeqStart = { ok: false; errors: string[] } | { ok: true; buildMs: number; epoch: number };

type StillOptions = { width: number; height: number; frames?: number; warmup?: number; readback?: string[]; withScene?: boolean; time?: number; deformation?: ItemDeformation; physicsStep?: number };

/** Independent still: the scene is posed at `time` (default 0, the load-time pose), so a preceding sequence never leaks its last pose. */
async function renderStill(ir: IR, o: StillOptions, graphName: string) {
    if (physicsBusy) throw new Error("Physics is executing.");
    let lightingPlan: EvaluatedLighting | undefined;
    let materialPlan: Map<number, ItemMaterialEdit> | undefined;
    try {
        lightingPlan = renderLighting(ir, o.withScene !== false, !!seq?.lighting);
        materialPlan = renderMaterials(ir, o.withScene !== false);
    } catch (error) {
        return lightingError(error);
    }
    const presets = lightingPlan ? missingEnvironmentPresets(device, lightingPlan) : [];
    if (presets.length) await loadEnvironmentPresets(device, presets);
    let lighting: LightingScope | undefined;
    logs.length = 0;
    const res: Record<string, unknown> = { ok: false };
    const ctx = device.renderContext;
    let errs: string[] = [];
    device.gpuDevice.pushErrorScope("validation");
    try {
        const t0 = performance.now();
        const g = new RenderGraph(device, graphName);
        if (scene) {
            scene.setVertexPoses([]);
            if (!seq?.lighting) restoreLighting(scene);
            if (lightingPlan) lighting = installSceneLighting(scene, lightingPlan);
            if (materialPlan) applyMaterialPlan(scene, materialPlan);
        }
        applyFrameDeformation(res, o.deformation, o.time ?? 0, o.withScene !== false);
        if (scene && o.withScene !== false) res.posed = poseScene(scene, o.time ?? 0, true);
        lighting?.refreshAnimatedLights();
        g.onResize(o.width, o.height);
        const graphSpec = readReplayGraph(ir);
        for (const p of graphSpec.passes) g.addPass(createPass(device, p.type, p.params ?? {}), p.id);
        for (const group of graphSpec.tileGroups ?? []) g.addTileGroup(group);
        for (const e of graphSpec.edges) { const [a, b] = parseEdge(e); g.addEdge(a, b); }
        if (scene && o.withScene !== false) attachLightAnimationNode(g, scene, o.time ?? 0);
        const outs = [...new Set([...graphSpec.outputs, ...(o.readback ?? [])])];
        for (const n of outs) g.markOutput(n);
        if (scene && o.withScene !== false) g.setScene(scene);
        sampleStillPhysics(g, o.time, o.physicsStep);
        res.buildMs = performance.now() - t0;
        const t1 = performance.now();
        g.execute(ctx); await ctx.submitAndWait();
        res.firstFrameMs = performance.now() - t1; // includes Slang->WGSL compile + pipeline creation (+ BVH build)
        for (let i = 0; i < (o.warmup ?? 3); i++) { g.execute(ctx); ctx.submit(); }
        await ctx.submitAndWait();
        const n = o.frames ?? 30;
        const t2 = performance.now();
        for (let i = 0; i < n; i++) { g.execute(ctx); ctx.submit(); }
        await ctx.submitAndWait();
        const wall = performance.now() - t2;
        res.frames = n; res.msPerFrame = wall / n; res.fps = (1000 * n) / wall;
        await new Promise((r) => setTimeout(r, 100)); // profiler timestamps commit asynchronously
        res.gpuPassMs = Object.fromEntries(profiler.getStats());
        res.images = await readGraphOutputs(g, o.readback ?? []);
        res.ok = true;
    } catch (e) {
        errs.push(String((e as Error)?.stack ?? e).slice(0, 60000));
    }
    lighting?.restore();
    // A still's deformation belongs to that still only.
    clearItemDeformation(scene);
    const ve = await device.gpuDevice.popErrorScope();
    if (ve) errs.push(`WebGPU validation: ${ve.message.slice(0, 2000)}`);
    res.errors = errs; res.logs = [...logs];
    return res;
}

const V2R = {
    async init() {
        if (physicsBusy) throw new Error("Physics is executing.");
        if (seq?.physics || seq?.lighting) V2R.endSeq();
        const t0 = performance.now();
        device = await Device.create();
        profiler = new Profiler(device);
        if (profiler.available) device.enableProfiler(profiler);
        await initProgramSystem(device);
        return { ms: performance.now() - t0, timestamp: profiler.available, adapter: (device as unknown as { adapterInfo?: unknown }).adapterInfo ?? null };
    },
    async loadScene(url: string, sky: number[] | null, options: SceneLoadOptions = {}) {
        if (seq?.physics || seq?.lighting) V2R.endSeq();
        const lightAnimation = parseLightAnimationMode(options.lightAnimation);
        const t0 = performance.now();
        const response = await fetch(url);
        if (!response.ok) throw new Error(`loadScene: failed to fetch '${url}' (${response.status})`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        scene = await GltfImporter.importFromBytes(device, bytes, url);
        if (sky) scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0]!, sky[1]!, sky[2]!, 1]) } as never));
        applyAnimationPolicy(scene, lightAnimation);
        snapshotLighting(scene);
        rememberSceneLighting(scene);
        return { ms: performance.now() - t0, instances: scene.getGeometryInstanceCount() };
    },
    /** Resolve the proposed program without changing a render or its scene. */
    listLights(options?: { lighting?: unknown }) {
        try {
            if (options !== undefined && (!options || typeof options !== "object" || Array.isArray(options))) {
                throw new LightingInputError("listLights: expected an options object");
            }
            return { lights: resolveSceneLighting(scene, options?.lighting).lights };
        } catch (error) {
            return lightingError(error);
        }
    },
    /** Resolve a material program (ir.materials) without changing a render or its scene. */
    listMaterialEdits(options?: { materials?: unknown }) {
        try {
            if (!scene) throw new MaterialProgramError("materials: load a scene first");
            if (options !== undefined && (!options || typeof options !== "object" || Array.isArray(options))) {
                throw new MaterialProgramError("listMaterialEdits: expected an options object");
            }
            return { materials: listMaterialProgram(scene, options?.materials) };
        } catch (error) {
            return lightingError(error);
        }
    },
    /** Set a fixed item-authored rectangle rig between sequences. */
    setAreaLights(specs: readonly ItemAreaLight[]) {
        if (!scene || seq) throw new Error("Load a scene and end any active sequence before editing area lights.");
        const names = setItemAreaLights(scene, specs);
        snapshotLighting(scene);
        return names;
    },
    /** Report session-local material indices and their current factors. */
    listMaterials() {
        if (!scene) throw new Error("Load a scene before listing materials.");
        return listItemMaterials(scene);
    },
    /** Replace the item material edits between sequences. */
    setMaterials(edits: readonly ItemMaterialEdit[]) {
        if (!scene || seq) throw new Error("Load a scene and end any active sequence before editing materials.");
        return setMaterialList(scene, edits);
    },
    /** Named glTF objects with their materials, current factors and whether a material is shared with other objects. */
    listObjectMaterials() {
        if (!scene) throw new Error("Load a scene before listing materials.");
        return listObjectMaterials(scene);
    },
    /** Edit one material by object name and/or material name or index, on top of the current edits.
     *  Input errors return one closed code (plus the object's material names for ambiguous_material). */
    setMaterial(target: MaterialTarget, factors: MaterialFactors) {
        if (!scene || seq) throw new Error("Load a scene and end any active sequence before editing materials.");
        try {
            return { ok: true as const, ...setMaterial(scene, target, factors) };
        } catch (error) {
            if (!(error instanceof MaterialInputError)) throw error;
            return { ok: false as const, code: error.code, ...(error.materials ? { materials: error.materials } : {}) };
        }
    },
    /** Restore every imported material factor. */
    resetMaterials() {
        if (!scene || seq) throw new Error("Load a scene and end any active sequence before editing materials.");
        resetMaterials(scene);
        return true;
    },
    setCamera(c: Cam, aspect: number) {
        // Mitsuba fov is horizontal (fov_axis x); Falcor focal length is w.r.t. the vertical frame height.
        applyItemCamera(scene!.camera, c, aspect);
    },
    setInputs(map: Record<string, { w: number; h: number; b64: string }>) {
        for (const [k, v] of Object.entries(map)) { const u = unb64(v.b64); inputs.set(k, { w: v.w, h: v.h, data: new Float32Array(u.buffer), ver: ++inputVer }); }
        return [...inputs.keys()];
    },
    async loadPass(url: string) {
        const t0 = performance.now();
        const r = await loadPluginLibrary(url);
        return { ms: performance.now() - t0, ...r };
    },
    passes() { return getRegisteredRenderPasses(); },
    /** Pass catalog from code: every registered pass type, its registration desc, default properties (getProperties of a
     *  default-constructed instance) and reflect() fields at 512x512 without connected inputs. Passes that need a scene to
     *  construct or reflect report the error instead. */
    catalog(types?: string[]) {
        const infos = new Map(PluginManager.instance().getInfos<{ desc?: string }>(RenderPass));
        const vis = (v: number) => [(v & FieldVisibility.Input) && "in", (v & FieldVisibility.Output) && "out", (v & FieldVisibility.Internal) && "internal"].filter(Boolean).join("+");
        const out: Record<string, unknown>[] = [];
        for (const t of types ?? getRegisteredRenderPasses()) {
            const rec: Record<string, unknown> = { type: t, desc: infos.get(t)?.desc ?? "" };
            try {
                const p = createPass(device, t, {});
                try { rec.params = p.getProperties().toJSON(); } catch (e) { rec.paramsError = String(e).slice(0, 300); }
                try {
                    const r = p.reflect({ defaultTexDims: [512, 512] });
                    rec.fields = r.fields.map((f) => ({ name: f.name_, desc: f.desc_, io: vis(f.visibility_), type: FieldType[f.type_],
                        format: ResourceFormat[f.format_], optional: f.isOptional(), persistent: f.isPersistent(), w: f.width, h: f.height }));
                } catch (e) { rec.reflectError = String(e).slice(0, 300); }
            } catch (e) { rec.createError = String(e).slice(0, 300); }
            out.push(rec);
        }
        return out;
    },
    /** WebGPU adapter/device report (feature check on a new GPU type, e.g. Turing). */
    /** SCN spike only (not in the pinned driver): load any scene format the way Mogwai does (pyscene runs, pbrt/Mitsuba
     *  parse, other extensions go through the importers via sceneBuilder.importScene); glb/gltf keep the pinned path.
     *  keepCamera: the file's camera stays (aspect set); env/sky from the file unless `sky` is given. */
    async loadSceneAny(url: string, sky: number[] | null, aspect = 1, route: string | null = null, options: SceneLoadOptions = {}) {
        if (seq?.physics || seq?.lighting) V2R.endSeq();
        const lightAnimation = parseLightAnimationMode(options.lightAnimation);
        const t0 = performance.now();
        const lower = url.toLowerCase(); const base = url.slice(0, url.lastIndexOf("/"));
        if (/\.(gltf|glb)$/.test(lower) && route !== "importer") scene = await GltfImporter.importFromUrl(device, url);
        else if (lower.endsWith(".scene.js")) scene = await runSceneModule(device, url, { baseUrl: base, path: url });
        else {
            if (!(globalThis as unknown as { __scnPy?: boolean }).__scnPy) { await initScripting("/node_modules/pyodide"); (globalThis as unknown as { __scnPy?: boolean }).__scnPy = true; }
            const src = async () => (await fetch(url)).text();
            if (lower.endsWith(".pyscene")) scene = await runSceneScript(device, await src(), base, { path: url });
            else if (lower.endsWith(".pbrt")) scene = await runPbrtScene(device, await src(), base, {});
            else if (lower.endsWith(".xml")) scene = await runMitsubaScene(device, await src(), base);
            else scene = await runSceneScript(device, `sceneBuilder.importScene(${JSON.stringify(url.slice(base.length + 1))})`, base);
        }
        if (sky) scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0]!, sky[1]!, sky[2]!, 1]) } as never));
        scene.camera.setAspectRatio(aspect);
        applyAnimationPolicy(scene, lightAnimation);
        snapshotLighting(scene);
        rememberSceneLighting(scene);
        return { ms: performance.now() - t0, ...V2R.sceneInfo() };
    },
    /** SCN spike: bounds, file camera pose, light/env counts and the scene statistics. */
    sceneInfo() {
        const s = scene!; const b = s.bounds; const c = s.camera; const v = (x: { x: number; y: number; z: number }) => [x.x, x.y, x.z];
        const st = s.getSceneStats() as unknown as Record<string, number>;
        const keep = ["meshCount", "meshInstanceCount", "uniqueTriangleCount", "instancedTriangleCount", "materialCount", "textureCount",
            "textureMemoryInBytes", "geometryMemoryInBytes", "indexMemoryInBytes", "vertexMemoryInBytes", "envMapMemoryInBytes", "emissiveMemoryInBytes", "totalLightCount"];
        return { instances: s.getGeometryInstanceCount(), bounds: { min: v(b.minPoint), max: v(b.maxPoint) },
            camera: { origin: v(c.getPosition()), target: v(c.getTarget()), up: v(c.getUpVector()), focalLength: c.getFocalLength(), frameHeight: c.getFrameHeight() },
            lights: s.getLightCount(), animatedLights: countAnimatedLights(s), lightAnimation: getLightAnimationMode(s), env: !!s.getEnvMap(), cameras: s.getCameras().length, viewpoints: s.getViewpointCount(), stats: Object.fromEntries(keep.map((k) => [k, st[k]])), importNotes: { ...s.importNotes }, materialNames: materialNames(s) };
    },
    /** SCN spike: camera with a vertical fov in degrees (no Mitsuba x-fov conversion), keeps the scene's lens. */
    setCameraY(c: Cam, aspect: number) {
        const cam = scene!.camera;
        cam.setPosition(new float3(c.origin[0]!, c.origin[1]!, c.origin[2]!));
        cam.setTarget(new float3(c.target[0]!, c.target[1]!, c.target[2]!));
        const up = c.up ?? [0, 1, 0]; cam.setUpVector(new float3(up[0]!, up[1]!, up[2]!));
        cam.setAspectRatio(aspect);
        applyPerspectiveFovY(cam, (c.fov * Math.PI) / 180);
        return true;
    },
    adapterReport() {
        const gd = device.gpuDevice as unknown as { features: Set<string>; limits: Record<string, number>; adapterInfo?: Record<string, string> };
        const ai = gd.adapterInfo ?? {};
        const L = gd.limits;
        return { adapterInfo: { vendor: ai.vendor, architecture: ai.architecture, device: ai.device, description: ai.description },
            features: [...gd.features].sort(),
            limits: Object.fromEntries(["maxStorageBufferBindingSize", "maxBufferSize", "maxComputeWorkgroupStorageSize", "maxComputeInvocationsPerWorkgroup",
                "maxStorageTexturesPerShaderStage", "maxSampledTexturesPerShaderStage", "maxTextureDimension2D", "maxBindGroups"].map((k) => [k, L[k]])) };
    },
    clearInputs(prefix = "") { for (const k of [...inputs.keys()]) if (k.startsWith(prefix)) inputs.delete(k); alias.clear(); return inputs.size; },
    /** Temporal clip clock shared with the temporal plugins (plugins_temporal/TemporalHistory.ts). */
    setFps(fps: number) { tclock().fps = fps; return tclock().fps; },
    cameraCut() { return tclock().cut(); },
    /** Builds the graph once; later stepSeq calls execute it frame by frame. */
    beginSeq(ir: IR, o: SeqOptions): SeqStart | Promise<SeqStart> {
        if (physicsBusy) throw new Error("Physics is executing.");
        let lightingPlan: EvaluatedLighting | undefined;
        let materialPlan: Map<number, ItemMaterialEdit> | undefined;
        try {
            lightingPlan = renderLighting(ir, o.withScene !== false, false);
            materialPlan = renderMaterials(ir, o.withScene !== false);
        } catch (error) {
            return lightingError(error);
        }
        // Programs without a preset HDRI stay synchronous; a preset is loaded once per device, then the call repeats.
        const presets = lightingPlan ? missingEnvironmentPresets(device, lightingPlan) : [];
        if (presets.length) return loadEnvironmentPresets(device, presets).then(() => V2R.beginSeq(ir, o));
        logs.length = 0;
        if (o.fps) tclock().fps = o.fps;
        if (seq?.physics || seq?.lighting) V2R.endSeq();
        else seq = null;
        const t0 = performance.now();
        const g = buildGraph(device, ir, "V2R-seq", o.width, o.height);
        if (scene && o.withScene !== false) attachLightAnimationNode(g, scene, 0);
        if (o.physics && (!scene || o.withScene === false)) throw new Error("Physics geometry needs a loaded scene.");
        const physics = o.physics ? new PhysicsGeometry(device, o.physics, scene!, g) : undefined;
        clearItemDeformation(scene);
        let lighting: LightingScope | undefined;
        if (scene) {
            scene.setVertexPoses([]);
            restoreLighting(scene);
            if (lightingPlan) lighting = installSceneLighting(scene, lightingPlan);
            if (materialPlan) applyMaterialPlan(scene, materialPlan);
            try {
                if (o.withScene !== false) g.setScene(scene);
            } catch (error) {
                lighting?.restore();
                throw error;
            }
        }
        seq = { g, physics, lighting, o, marked: new Set(ir.outputs), t: 0 };
        return { ok: true, buildMs: performance.now() - t0, epoch: tclock().epoch };
    },
    /** One frame: optional camera, input aliases ({V2RInput key: stored key}), camera cut; returns readbacks + per-pass GPU ms.
     *  Stack/3.1 hooks: frameIndex, shake (with presentationTime) and shutter, see SeqFrame. */
    async stepSeq(f: SeqFrame) {
        const res: Record<string, unknown> = { ok: false, t: seq?.t };
        if (!seq) { res.errors = ["no sequence (call beginSeq)"]; return res; }
        if (physicsBusy) throw new Error("Physics is executing.");
        physicsBusy = seq.physics !== undefined;
        logs.length = 0;
        const ctx = device.renderContext, errs: string[] = [];
        device.gpuDevice.pushErrorScope("validation");
        try {
            for (const n of f.readback ?? []) if (!seq.marked.has(n)) { seq.g.markOutput(n); seq.marked.add(n); }
            const frameIndex = parseFrameIndex(f.frameIndex);
            const aspect = f.aspect ?? seq.o.width / seq.o.height;
            if (f.bind) for (const [k, v] of Object.entries(f.bind)) alias.set(k, v);
            if (f.cut) res.epoch = tclock().cut();
            if (f.physicsReadback?.length && (!seq.physics || f.shutter)) throw new Error("Physics readback requires a single physics geometry sample.");
            if (f.shutter && f.physicsStep !== undefined) throw new Error("A shutter frame samples physics at each shutter time.");
            if (f.shutter && f.deformation) throw new Error("A shutter frame takes no deformation: its sub-samples have their own times.");
            if (f.shutter) {
                clearItemDeformation(scene);
                Object.assign(res, await renderShutterFrame(seq, f, f.shutter, frameIndex, aspect));
            } else {
                const frameTime = f.time ?? seq.t / tclock().fps;
                if (f.shake && !f.camera) throw new Error("A shaken frame needs its explicit camera: the shake is layered on it.");
                if (f.camera && f.shake) applyShakenItemCamera(scene!.camera, f.camera, aspect, createCameraShake(f.shake), f.presentationTime ?? frameTime);
                else if (f.camera) V2R.setCamera(f.camera, aspect);
                applyFrameDeformation(res, f.deformation, frameTime, seq.o.withScene !== false);
                if (f.cut && seq.o.withScene !== false) scene?.camera.resetHistory();
                if (seq.physics) {
                    const start = performance.now();
                    await seq.physics.sample(frameTime, f.physicsStep, f.cut === true);
                    res.physicsPrepareMs = performance.now() - start;
                }
                if (scene && seq.o.withScene !== false) {
                    const start = performance.now();
                    res.posed = poseScene(scene, frameTime, f.cut === true);
                    if (seq.physics) res.scenePoseMs = performance.now() - start;
                }
                seq.lighting?.refreshAnimatedLights();
                sampleFrame(seq.g, frameTime, frameIndex, f.physicsStep, f.cut === true);
                const t1 = performance.now();
                seq.g.execute(ctx); await ctx.submitAndWait();
                res.frameMs = performance.now() - t1;
                await new Promise((r) => setTimeout(r, 30));
                res.images = await readGraphOutputs(seq.g, f.readback ?? []);
            }
            if (seq.physics && f.physicsReadback?.length) {
                res.physicsImages = await readGraphOutputs(seq.physics.graph, f.physicsReadback);
            }
            res.gpuPassMs = Object.fromEntries(profiler.getStats());
            const st: Record<string, unknown> = {};
            for (const id of f.state ?? []) {
                const p = (seq.physics?.graph.getPass(id) ?? seq.g.getPass(id)) as { temporalState?: () => unknown } | undefined;
                st[id] = p?.temporalState?.() ?? null;
            }
            res.state = st;
            res.ok = true;
            seq.t++;
        } catch (e) {
            errs.push(String((e as Error)?.stack ?? e).slice(0, 60000));
        }
        const ve = await device.gpuDevice.popErrorScope().finally(() => { physicsBusy = false; });
        if (ve) errs.push(`WebGPU validation: ${ve.message.slice(0, 2000)}`);
        res.errors = errs; res.logs = [...logs];
        return res;
    },
    /** Schedules a move before the named simulation step on the active sequence. */
    movePhysicsBaffle(passId: string, step: number, center: unknown) {
        if (!seq) throw new Error("Start a sequence before scheduling a baffle move.");
        const pass = seq.g.getPass(passId);
        if (!(pass instanceof WorldParticlePhysics)) throw new Error(`${passId} is not a WorldParticlePhysics pass.`);
        pass.scheduleBaffleMove(step, center);
        return { step, center };
    },
    async checkPhysics(graph: GraphSpec, check: PhysicsCheck) {
        if (physicsBusy) throw new Error("Physics is executing.");
        physicsBusy = true;
        try {
            return await checkPhysicsGraph(device, graph, check);
        } finally {
            physicsBusy = false;
        }
    },
    physicsAction(passId: string, step: number, action: unknown) {
        if (physicsBusy) throw new Error("Physics is executing.");
        if (!seq) throw new Error("Start a sequence before scheduling a physics action.");
        scheduleAction(seq.physics?.graph.getPass(passId) ?? seq.g.getPass(passId), step, action);
        return { step };
    },
    endSeq() {
        if (physicsBusy) throw new Error("Physics is executing.");
        const n = seq?.t ?? 0;
        if (seq?.physics) {
            seq.physics.graph.releaseResources(device.renderContext);
            seq.g.releaseResources(device.renderContext);
        }
        seq?.lighting?.restore();
        seq = null;
        alias.clear();
        clearItemDeformation(scene);
        scene?.setVertexPoses([]);
        return { frames: n };
    },
    /** Program cache control/stats (web-falcor branch program-cache; absent on upstream e969701). */
    programCache(enabled?: boolean, clear?: boolean) {
        const pm = device.programManager as unknown as { programCacheEnabled?: boolean; clearProgramCache?: () => void; programCacheSize?: number; getCompilationStats(): unknown };
        if (enabled !== undefined && enabled !== null && "programCacheEnabled" in pm) pm.programCacheEnabled = enabled;
        if (clear) pm.clearProgramCache?.();
        return { supported: "programCacheEnabled" in pm, enabled: pm.programCacheEnabled ?? false, size: pm.programCacheSize ?? 0, stats: pm.getCompilationStats() };
    },
    run(ir: IR, options: StillOptions) {
        return renderStill(ir, options, "V2R");
    },
    runBistroUnitVisibility(ir: IR, options: StillOptions) {
        return renderStill(ir, options, "BistroUnitVisibility");
    },
    /**
     * D146 unified project runner (v2r-project/1): loads scene + graph.ts (+ optional passes/),
     * executes ONLY the RenderGraph returned by buildGraph(ctx) with zero hidden passes and zero
     * driver side-channels (lights, materials, time, and camera are explicit nodes in graph.ts).
     */
    async runProject(req: {
        sceneUrl: string;
        graphUrl: string;
        passUrls?: readonly string[];
        width: number;
        height: number;
        frameIndex?: number;
        frameRate?: number;
        outputs?: readonly string[];
        inspect?: readonly string[];
        listPorts?: boolean;
        /** A464 scoring only: held-out camera that replaces the program's own camera nodes. */
        view?: unknown;
        /** A471: executions of the graph per output frame (an accumulating graph converges over them); default 1. */
        accumulate?: number;
        /** A471: {first, last, warmup?}: steps frames first-warmup..last on one graph, history kept; outputs come back per frame in `frames`. */
        sequence?: unknown;
    }) {
        const t0 = performance.now();
        logs.length = 0;
        const errs: string[] = [];
        const width = req.width;
        const height = req.height;
        let frameIndex = req.frameIndex ?? 0;
        const frameRate = req.frameRate ?? 24;
        let accumulate = 1;
        let sequence: ReturnType<typeof parseSequence> | null = null;
        const frames: { frameIndex: number; outputs: Record<string, unknown>; inspect: Record<string, unknown> }[] = [];
        const cacheBust = `?v2r_t=${Date.now()}_${Math.random().toString(36).slice(2)}`;

        let g: RenderGraph | null = null;
        let outputImages: Record<string, unknown> = {};
        let inspectImages: Record<string, unknown> = {};
        const structuredErrors: { stage: string; code: string; text: string }[] = [];
        const classifyError = (stage: string, raw: string): { stage: string; code: string; text: string } => {
            let code = "EXECUTION_ERROR";
            if (stage === "request") code = "BAD_REQUEST";
            else if (stage === "scene_load") code = "SCENE_LOAD_ERROR";
            else if (stage === "pass_import") code = "PASS_IMPORT_ERROR";
            else if (stage === "graph_import") code = "GRAPH_IMPORT_ERROR";
            else if (stage === "validation") code = "WEBGPU_VALIDATION_ERROR";
            else if (/Slang compilation failed|error\[E\d+\]/i.test(raw)) code = "SHADER_COMPILE_ERROR";
            else if (stage === "readback") code = "READBACK_ERROR";
            else if (/unknown property|unexpected property/i.test(raw)) code = "UNKNOWN_PROPERTY";
            else if (/slang|wgsl|shader|compile/i.test(raw)) code = "SHADER_COMPILE_ERROR";
            else if (stage === "graph_build") code = "GRAPH_BUILD_ERROR";
            return { stage, code, text: raw };
        };
        let stage = "request";
        if (!device) {
            await V2R.init();
        }
        const ctx = device.renderContext;
        try {
            accumulate = parseAccumulate(req.accumulate, 1);
            if (req.sequence !== undefined && req.sequence !== null) {
                sequence = parseSequence(req.sequence);
                frameIndex = sequenceSteps(sequence)[0]!.frameIndex;
            }
            stage = "scene_load";
            await V2R.loadSceneAny(req.sceneUrl, null, width / height);
            const activeScene = scene!;

            stage = "pass_import";
            for (const pUrl of req.passUrls ?? []) {
                await import(/* @vite-ignore */ `${pUrl}${cacheBust}`);
            }

            stage = "graph_import";
            const graphMod = (await import(/* @vite-ignore */ `${req.graphUrl}${cacheBust}`)) as {
                buildGraph?: (ctx: { device: Device; scene: Scene; width: number; height: number; frameIndex: number; frameRate: number }) => RenderGraph;
                default?: (ctx: { device: Device; scene: Scene; width: number; height: number; frameIndex: number; frameRate: number }) => RenderGraph;
            };
            const builder = graphMod.buildGraph ?? graphMod.default;
            if (typeof builder !== "function") {
                throw new Error(`D146 graph.ts at '${req.graphUrl}' must export buildGraph(ctx) or default(ctx)`);
            }

            stage = "graph_build";
            g = builder({ device, scene: activeScene, width, height, frameIndex, frameRate });
            g.onResize(width, height);
            for (const port of req.outputs ?? []) g.markOutput(port);
            for (const port of req.inspect ?? []) g.markOutput(port);
            g.setScene(activeScene);
            if (req.listPorts) {
                return {
                    ok: true,
                    ports: g.getAvailableOutputs().sort(),
                    wallMs: performance.now() - t0,
                    outputs: outputImages,
                    inspect: inspectImages,
                    logs: [...logs],
                    errors: errs,
                    structuredErrors,
                };
            }
            if (req.view !== undefined && req.view !== null) {
                applyHeldOutView(g, activeScene, parseHeldOutView(req.view, "view"));
            }

            device.gpuDevice.pushErrorScope("validation");
            try {
                const outNames = req.outputs && req.outputs.length > 0 ? [...req.outputs] : g.getOutputNames();
                const inspectNames = [...(req.inspect ?? [])];
                const readFrame = async () => {
                    stage = "readback";
                    const outputs = await readGraphOutputs(g!, outNames);
                    const inspect = inspectNames.length > 0 ? await readGraphOutputs(g!, inspectNames) : {};
                    stage = "execute";
                    return { outputs, inspect };
                };
                stage = "execute";
                if (sequence) {
                    await runSequence(g, ctx, sequence, frameRate, accumulate, async (index) => {
                        frames.push({ frameIndex: index, ...(await readFrame()) });
                    });
                    const last = frames[frames.length - 1]!;
                    outputImages = last.outputs;
                    inspectImages = last.inspect;
                } else {
                    await executeAccumulated(g, ctx, accumulate);
                    ({ outputs: outputImages, inspect: inspectImages } = await readFrame());
                }
            } finally {
                const ve = await device.gpuDevice.popErrorScope();
                if (ve) {
                    const msg = `WebGPU validation: ${ve.message.slice(0, 2000)}`;
                    errs.push(msg);
                    structuredErrors.push(classifyError("validation", msg));
                }
            }
        } catch (e) {
            const msg = String((e as Error)?.stack ?? e).slice(0, 60000);
            errs.push(msg);
            structuredErrors.push(classifyError(stage, msg));
        } finally {
            if (g) g.releaseResources(ctx);
        }

        return {
            ok: errs.length === 0,
            ports: undefined,
            wallMs: performance.now() - t0,
            outputs: outputImages,
            inspect: inspectImages,
            accumulate,
            ...(sequence ? { sequence: { first: sequence.first, last: sequence.last, warmup: effectiveWarmup(sequence) }, frames } : {}),
            logs: [...logs],
            errors: errs,
            structuredErrors,
        };
    },
};
(window as unknown as { V2R: typeof V2R }).V2R = V2R;
(window as unknown as { V2R_READY: boolean }).V2R_READY = true;
