/// <reference types="vite/client" />
/**
 * A478 scene viewer: one WebGPU device, one render graph (VBufferRT -> PathTracer -> AccumulatePass, the A431 compare
 * graph) and one program manager for the whole session. Switching scenes imports the new glTF and installs it into the
 * existing graph with RenderGraph.setScene (Mogwai's installScene); the device-wide program cache serves every program
 * whose define set the new scene shares, so only define sets a scene adds compile. The status line shows the counters.
 */
import { Device, EnvMap, GltfImporter, RenderGraph, Scene, createPass, initProgramSystem, setAssetBase, initScripting, runSceneScript, runPbrtScene, runMitsubaScene, type Texture } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { CameraController } from "../../packages/mogwai/src/CameraController.js";
import { applyItemCamera } from "../item-camera.js";

type View = { name: string; choice: string; origin: number[]; target: number[]; up: number[]; fov: number; depthRange?: [number, number]; ref: string | null; white: number | null };
type SceneEntry = { id: string; folder: string; kind: string; bytes: number; glb: string; src?: string; srcFormat?: string; category?: string; usable?: string; licence?: string; source?: string; verdict?: string; sky: number[] | null; views: View[] };
type Comment = { comment: string; reviewed: boolean; updated: string };

const BASE = import.meta.env.BASE_URL;
const url = (p: string) => new URL(p, new URL(BASE, location.href)).href;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("canvas");
const W = 512, H = 512;
const GRAPH = {
    passes: [
        { id: "V", type: "VBufferRT", params: { samplePattern: "Center", useAlphaTest: true } },
        { id: "PT", type: "PathTracer", params: { maxDiffuseBounces: 3, maxSpecularBounces: 3, maxSurfaceBounces: 16, maxTransmissionBounces: 10, maxTransparentBounces: 16, sampleClampDirect: 0, sampleClampIndirect: 0, samplesPerPixel: 1 } },
        { id: "Accum", type: "AccumulatePass", params: { precisionMode: "SingleCompensated" } },
    ],
    edges: [["V.vbuffer", "PT.vbuffer"], ["PT.color", "Accum.input"]],
    output: "Accum.output",
};

const st = {
    device: null as Device | null, graph: null as RenderGraph | null, scene: null as Scene | null, entry: null as SceneEntry | null, selectedId: null as string | null, cam: null as CameraController | null,
    scenes: [] as SceneEntry[], comments: {} as Record<string, Comment>, apiOk: false,
    view: null as View | null, viewMoved: false, white: 1, ev: 0, frames: 0, maxFrames: 512, accumulate: true,
    playing: false, t: 0, lastNow: -1, loading: 0, loadToken: 0, switches: [] as Record<string, unknown>[], errors: [] as string[],
};
(window as unknown as { __viewer: unknown }).__viewer = { st, loadScene: (id: string) => selectScene(id), selectView: (name: string) => selectViewByName(name), readMean, compileStats, wgslDigest, presentProbe, canvasProbe: () => new Promise((r) => { probeWaiters.push(r); }), saveNow: () => flushAll(), reviewState: () => ({ selectedId: st.selectedId, loadedId: st.entry?.id ?? null, dirty: [...dirty], inFlight: [...inFlight], drafts: Object.fromEntries(drafts) }) };

const status = (s: string) => { $("status").textContent = s; };
const fmtMB = (b: number) => b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB`;
function compileStats() {
    const pm = st.device?.programManager as unknown as { getCompilationStats(): { programVersionCount: number; programVersionCacheHits: number; programKernelsCount: number; programVersionTotalTime: number }; programCacheSize?: number } | undefined;
    const s = pm?.getCompilationStats();
    return s ? { compiled: s.programVersionCount, cacheHits: s.programVersionCacheHits, kernels: s.programKernelsCount, compileSec: s.programVersionTotalTime, cacheSize: pm?.programCacheSize ?? null } : null;
}

/** Test hook: runs the display pass into an offscreen texture of the canvas format and reads it back (mean 8-bit RGB). */
async function presentProbe() {
    const dev = st.device!, gd = dev.gpuDevice, tex = st.graph?.getOutput(GRAPH.output);
    if (!tex) return null;
    const t = gd.createTexture({ size: [W, H], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    present(dev, tex, t.createView());
    const buf = gd.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = gd.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: t }, { buffer: buf, bytesPerRow: W * 4 }, [W, H]);
    gd.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buf.getMappedRange()); let a = 0, b = 0, c = 0;
    for (let i = 0; i < px.length; i += 4) { a += px[i]!; b += px[i + 1]!; c += px[i + 2]!; }
    const c2 = document.createElement("canvas"); c2.width = W; c2.height = H;
    const img = new ImageData(W, H); img.data.set(px);
    if (format === "bgra8unorm") for (let i = 0; i < img.data.length; i += 4) { const r = img.data[i]!; img.data[i] = img.data[i + 2]!; img.data[i + 2] = r; }
    for (let i = 3; i < img.data.length; i += 4) img.data[i] = 255;
    c2.getContext("2d")!.putImageData(img, 0, 0);
    const n = W * H, out = { format, mean8: [a / n, b / n, c / n], scale: Math.pow(2, st.ev) / st.white, png: c2.toDataURL("image/png") };
    buf.unmap(); buf.destroy(); t.destroy();
    return out;
}

/** Test hook: the displayed canvas pixels, captured right after a present (mean sRGB and a PNG data URL). */
const probeWaiters: ((v: unknown) => void)[] = [];
function runProbes() {
    if (!probeWaiters.length) return;
    const c2 = document.createElement("canvas"); c2.width = W; c2.height = H;
    const g2 = c2.getContext("2d")!; g2.drawImage(canvas, 0, 0);
    const px = g2.getImageData(0, 0, W, H).data; let r = 0, g = 0, b = 0;
    for (let i = 0; i < px.length; i += 4) { r += px[i]!; g += px[i + 1]!; b += px[i + 2]!; }
    const n = px.length / 4, out = { meanSrgb8: [r / n, g / n, b / n], png: c2.toDataURL("image/png") };
    for (const w of probeWaiters.splice(0)) w(out);
}

/** Test hook: sha-256 of every cached kernel's WGSL (shows whether a define change altered the emitted code). */
async function wgslDigest() {
    const pm = st.device?.programManager as unknown as { versionCache?: Map<string, { kernels: { name: string; wgsl: string }[] }> };
    const out: string[] = [];
    for (const v of pm?.versionCache?.values() ?? []) for (const k of v.kernels) {
        const h = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(k.wgsl)));
        out.push(`${k.name}:${[...h.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join("")}`);
    }
    return out.sort();
}

// ---------- display: the A431 report tonemap on the accumulated float image ----------
let presentPipe: GPURenderPipeline | null = null, presentBuf: GPUBuffer | null = null;
const kPresent = `
struct U { scale: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: U;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn srgb(x: vec3f) -> vec3f {
  let c = clamp(x, vec3f(0.0), vec3f(1.0));
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3f(0.0031308));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = vec2f(textureDimensions(src));
  let q = vec2i(min(pos.xy, d - 1.0));
  var c = max(textureLoad(src, q, 0).rgb, vec3f(0.0));
  if (any(c != c)) { c = vec3f(1.0, 0.0, 1.0); }
  let y = c * u.scale;
  return vec4f(srgb(y / (1.0 + y) * 2.0), 1.0);
}`;
let ctx: GPUCanvasContext, format: GPUTextureFormat;
function present(dev: Device, tex: Texture, target?: GPUTextureView) {
    const gd = dev.gpuDevice;
    if (!presentPipe) {
        const module = gd.createShaderModule({ code: kPresent });
        presentPipe = gd.createRenderPipeline({ layout: "auto", vertex: { module, entryPoint: "vs" }, fragment: { module, entryPoint: "fs", targets: [{ format }] }, primitive: { topology: "triangle-list" } });
        presentBuf = gd.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    }
    gd.queue.writeBuffer(presentBuf!, 0, new Float32Array([Math.pow(2, st.ev) / Math.max(st.white, 1e-8), 0, 0, 0]));
    const bg = gd.createBindGroup({ layout: presentPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: tex.getSRV(0, 1) }, { binding: 1, resource: { buffer: presentBuf! } }] });
    dev.renderContext.submit();
    const enc = gd.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: target ?? ctx.getCurrentTexture().createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: "store" }] });
    pass.setPipeline(presentPipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
    gd.queue.submit([enc.finish()]);
}

/** Mean linear RGB of the accumulated output (test hook). */
async function readMean() {
    const tex = st.graph?.getOutput(GRAPH.output);
    if (!tex || !st.device) return null;
    await st.device.renderContext.submitAndWait();
    const bytes = await st.device.renderContext.readTextureSubresource(tex);
    const f = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    let r = 0, g = 0, b = 0, n = 0, nz = 0, bad = 0;
    for (let i = 0; i < f.length; i += 4) {
        const x = f[i]!, y = f[i + 1]!, z = f[i + 2]!;
        if (!Number.isFinite(x + y + z)) { bad++; continue; }
        r += x; g += y; b += z; n++; if (x + y + z > 1e-6) nz++;
    }
    return { mean: [r / n, g / n, b / n], nonBlackFraction: nz / Math.max(n, 1), nonFinite: bad, frames: st.frames, format: tex.gpuFormat };
}

// ---------- comments ----------
// The review panel is bound to the scene SELECTED now (st.selectedId, set the moment a scene is picked), never to the scene
// that last finished loading, so it works while a scene is still downloading/importing. Every edit is stored at once as a
// per-scene draft; saves are per scene id (debounced typing, immediate on the checkbox), retried until they succeed, and
// switching scenes never drops or misattributes a pending save.
let saveTimer: number | undefined;
const drafts = new Map<string, { comment: string; reviewed: boolean }>();
const dirty = new Set<string>();
const inFlight = new Set<string>();
let retryTimer: number | undefined, retryDelay = 2000;
async function loadComments() {
    try {
        const r = await fetch(url("api/comments"), { cache: "no-store" });
        if (!r.ok) throw new Error(String(r.status));
        st.comments = await r.json(); st.apiOk = true;
    } catch {
        st.apiOk = false;
        try { const r = await fetch(url("comments.json"), { cache: "no-store" }); if (r.ok) st.comments = await r.json(); } catch { /* none yet */ }
    }
}
function setSaveState(id: string, text: string, cls: "mut" | "ok" | "warn") {
    if (id !== st.selectedId) return;
    const el = $("saveState"); el.textContent = text; el.className = cls;
}
function captureDraft() {
    const id = st.selectedId; if (!id) return null;
    drafts.set(id, { comment: $<HTMLTextAreaElement>("comment").value, reviewed: $<HTMLInputElement>("reviewed").checked });
    dirty.add(id);
    return id;
}
function scheduleSave() {
    const id = captureDraft(); if (!id) return;
    setSaveState(id, "editing… (saves in a moment)", "mut");
    clearTimeout(saveTimer);
    saveTimer = window.setTimeout(() => void flushAll(), 700);
}
async function saveOne(id: string): Promise<boolean> {
    const d = drafts.get(id); if (!d) { dirty.delete(id); return true; }
    if (inFlight.has(id)) return false;
    inFlight.add(id); dirty.delete(id);
    st.comments[id] = { ...d, updated: new Date().toISOString() };
    refreshOptionLabel(id);
    setSaveState(id, "saving…", "mut");
    try {
        const r = await fetch(url("api/comments"), { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ id, ...d }), cache: "no-store" });
        if (!r.ok) throw new Error(`HTTP ${r.status}${r.status === 500 ? " " + ((await r.json().catch(() => ({}))) as { error?: string }).error : ""}`);
        const saved = await r.json() as { entry?: Comment };
        if (saved.entry) st.comments[id] = saved.entry;
        st.apiOk = true;
        if (!dirty.has(id)) setSaveState(id, `saved ${new Date().toLocaleTimeString()}`, "ok");
        return true;
    } catch (e) {
        dirty.add(id);  // keep it queued; the retry loop sends the newest draft
        setSaveState(id, `NOT saved (${String((e as Error).message ?? e)}) – retrying…`, "warn");
        return false;
    } finally { inFlight.delete(id); }
}
async function flushAll(): Promise<boolean> {
    clearTimeout(saveTimer);
    const ids = [...dirty];
    const res = await Promise.all(ids.map((id) => saveOne(id)));
    const ok = res.every(Boolean) && dirty.size === 0;
    clearTimeout(retryTimer);
    if (!ok) { retryTimer = window.setTimeout(() => void flushAll(), retryDelay); retryDelay = Math.min(retryDelay * 2, 30000); }
    else retryDelay = 2000;
    return ok;
}
window.addEventListener("beforeunload", (e) => { if (dirty.size || inFlight.size) { void flushAll(); e.preventDefault(); } });
window.addEventListener("online", () => void flushAll());

// ---------- scene list ----------
const sel = $<HTMLSelectElement>("sceneSel");
function optionLabel(s: SceneEntry, i: number) {
    const c = st.comments[s.id];
    const mark = c?.reviewed ? "✓ " : c?.comment ? "✎ " : "   ";
    return `${mark}${i + 1}. ${s.folder} / ${s.id.split("__").slice(1).join("__") || s.id} (${fmtMB(s.bytes)})`;
}
function visibleScenes() { return $<HTMLInputElement>("onlyOpen").checked ? st.scenes.filter((s) => !st.comments[s.id]?.reviewed || s.id === st.selectedId) : st.scenes; }
function buildOptions() {
    const cur = st.selectedId;
    sel.replaceChildren(...visibleScenes().map((s) => { const o = document.createElement("option"); o.value = s.id; o.textContent = optionLabel(s, st.scenes.indexOf(s)); return o; }));
    if (cur) sel.value = cur;
    const nrev = st.scenes.filter((s) => st.comments[s.id]?.reviewed).length;
    $("count").textContent = `${nrev} / ${st.scenes.length} reviewed${st.apiOk ? "" : " · comment saving unavailable (read-only)"}`;
}
function refreshOptionLabel(id: string) {
    const s = st.scenes.find((x) => x.id === id); if (!s) return;
    const o = [...sel.options].find((x) => x.value === id); if (o) o.textContent = optionLabel(s, st.scenes.indexOf(s));
    const nrev = st.scenes.filter((x) => st.comments[x.id]?.reviewed).length;
    $("count").textContent = `${nrev} / ${st.scenes.length} reviewed${st.apiOk ? "" : " · comment saving unavailable (read-only)"}`;
}
function step(d: number) {
    const list = visibleScenes(); if (!list.length) return;
    const i = Math.max(0, list.findIndex((s) => s.id === st.selectedId));
    void selectScene(list[(i + d + list.length) % list.length]!.id);
}

// ---------- scene loading (the scene swap) ----------
async function fetchWithProgress(u: string, total: number, token: number): Promise<Uint8Array> {
    const r = await fetch(u);
    if (!r.ok || !r.body) throw new Error(`fetch ${u}: HTTP ${r.status}`);
    const len = Number(r.headers.get("content-length")) || total;
    const prog = $<HTMLProgressElement>("progress");
    prog.hidden = false; prog.max = len; prog.value = 0;
    const reader = r.body.getReader();
    let buf = new Uint8Array(len), off = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (token !== st.loadToken) { await reader.cancel(); throw new Error("superseded"); }
        if (off + value.length > buf.length) { const nb = new Uint8Array(Math.max(buf.length * 2, off + value.length)); nb.set(buf.subarray(0, off)); buf = nb; }
        buf.set(value, off); off += value.length;
        prog.value = off;
        $("loadNote").textContent = `downloading ${fmtMB(off)} / ${fmtMB(len)}`;
    }
    prog.hidden = true;
    return off === buf.length ? buf : buf.slice(0, off);
}

// ---------- native import (original source files, mogwai's createScene dispatch) ----------
// `src` in scenes.json points at the ORIGINAL main file inside a served folder (native-import-first, 12-04):
// pbrt and Mitsuba XML have their own loaders; .pyscene runs as a Falcor scene script; every other format
// (FBX, USD/USDA/USDC/USDZ, OBJ, glTF/GLB) goes through SceneBuilder.importScene like Mogwai::loadScene.
// Python (Pyodide) is started only when the first scene that needs it is opened. `?native=0` forces the GLBs.
const NATIVE = new URLSearchParams(location.search).get("native") !== "0";
let scripting: Promise<void> | null = null;
async function importNative(dev: Device, abs: string): Promise<Scene> {
    const lower = abs.toLowerCase().split(/[?#]/)[0]!;
    const baseUrl = abs.slice(0, abs.lastIndexOf("/"));
    if (lower.endsWith(".pbrt")) return runPbrtScene(dev, await (await fetch(abs)).text(), baseUrl);
    if (lower.endsWith(".xml")) return runMitsubaScene(dev, await (await fetch(abs)).text(), baseUrl);
    scripting ??= initScripting(url("node_modules/pyodide"));
    await scripting;
    if (lower.endsWith(".pyscene")) return runSceneScript(dev, await (await fetch(abs)).text(), baseUrl, { cache: false, path: abs });
    return runSceneScript(dev, `sceneBuilder.importScene(${JSON.stringify(decodeURIComponent(abs.slice(baseUrl.length + 1)))})`, baseUrl, { cache: false, path: abs });
}

async function selectScene(id: string) {
    const entry = st.scenes.find((s) => s.id === id);
    if (!entry) return;
    if (st.selectedId !== id) {
        if (st.selectedId) captureDraftIfChanged();
        void flushAll();  // pending saves keep their own scene id; never awaited, so a slow save cannot block or misattribute
        st.selectedId = id;
        sel.value = id;
        showComment(entry);
        history.replaceState(null, "", `#${encodeURIComponent(id)}`);
    }
    if (!st.device) return;  // the review panel works without a GPU; the scene loads once the device is up
    const token = ++st.loadToken;
    st.loading++;
    $("loadNote").textContent = `loading ${entry.id} (${fmtMB(entry.bytes)})${entry.bytes > 150e6 ? " - large scene, this can take a minute" : ""}`;
    showInfo(entry, null);
    const before = compileStats();
    const t0 = performance.now();
    try {
        const native = !!entry.src && NATIVE;
        const bytes = native ? null : await fetchWithProgress(url(entry.glb), entry.bytes, token);
        const tf = performance.now();
        $("loadNote").textContent = native ? `importing the original ${entry.src} natively (${entry.srcFormat ?? ""})...` : `importing ${entry.id} (${fmtMB(bytes!.length)})...`;
        const scene = native ? await importNative(st.device, url(entry.src!)) : await GltfImporter.importFromBytes(st.device, bytes!, url(entry.glb));
        if (token !== st.loadToken) { scene.destroy(); return; }
        if (entry.sky) scene.setEnvMap(new EnvMap(st.device, { width: 1, height: 1, data: new Float32Array([entry.sky[0]!, entry.sky[1]!, entry.sky[2]!, 1]) } as never));
        scene.camera.setAspectRatio(W / H);
        const ti = performance.now();
        const prev = st.scene;
        st.scene = scene; st.entry = entry;
        if (!st.graph) st.graph = buildGraph(st.device, scene);
        else st.graph.setScene(scene);   // same graph, same passes: only the scene changes
        await st.device.renderContext.submitAndWait();
        prev?.destroy();
        st.t = 0; st.playing = false;
        setupCameras(entry, scene);
        setupAnimation(scene);
        // Render one frame now so the compile counters include this scene's programs.
        st.graph.execute(st.device.renderContext);
        await st.device.renderContext.submitAndWait();
        st.frames = 1;
        const after = compileStats();
        const sw = { id, native, bytes: bytes ? bytes.length : entry.bytes, fetchMs: Math.round(tf - t0), importMs: Math.round(ti - tf), installAndFirstFrameMs: Math.round(performance.now() - ti),
            newProgramCompiles: after && before ? after.compiled - before.compiled : null, cacheHits: after && before ? after.cacheHits - before.cacheHits : null, graphReused: st.switches.length > 0 };
        st.switches.push(sw);
        $("loadNote").textContent = "";
        showInfo(entry, scene, sw);
    } catch (e) {
        if (String(e).includes("superseded")) return;
        st.errors.push(String((e as Error)?.stack ?? e));
        $("progress").hidden = true;
        $("loadNote").innerHTML = `<span class="warn">failed to load ${entry.id}: ${String(e).slice(0, 400)}</span>`;
    } finally {
        st.loading--;
    }
}

function buildGraph(dev: Device, scene: Scene) {
    const g = new RenderGraph(dev, "A478 viewer");
    g.onResize(W, H);
    for (const p of GRAPH.passes) g.addPass(createPass(dev, p.type, p.params), p.id);
    for (const [a, b] of GRAPH.edges) g.addEdge(a!, b!);
    g.markOutput(GRAPH.output);
    g.setScene(scene);
    return g;
}

// ---------- cameras ----------
const camSel = $<HTMLSelectElement>("camSel");
function setupCameras(entry: SceneEntry, scene: Scene) {
    const opts: HTMLOptionElement[] = [];
    const add = (value: string, text: string) => { const o = document.createElement("option"); o.value = value; o.textContent = text; opts.push(o); };
    for (const v of entry.views) add(`view:${v.name}`, `${v.name}: ${v.choice === "authored" ? "authored (source) camera" : "our automatic camera"}${v.ref ? " · Cycles ref" : ""}`);
    scene.getCameras().forEach((c, i) => add(`gltf:${i}`, `glTF camera ${i}${c.name ? `: ${c.name}` : ""}`));
    add("free", "free (keep current pose)");
    camSel.replaceChildren(...opts);
    if (entry.views.length) selectView(entry.views[0]!);
    else { camSel.value = scene.getCameras().length ? "gltf:0" : "free"; onCamSel(); }
}
function selectView(v: View) {
    if (!st.scene) return;
    applyItemCamera(st.scene.camera, { origin: v.origin as [number, number, number], target: v.target as [number, number, number], up: v.up as [number, number, number], fov: v.fov, ...(v.depthRange ? { depthRange: v.depthRange } : {}) } as never, W / H);
    st.view = v; st.viewMoved = false;
    if (v.white) st.white = v.white;
    camSel.value = `view:${v.name}`;
    showRef();
    resetAccum();
}
function selectViewByName(name: string) {
    const v = st.entry?.views.find((x) => x.name === name);
    if (v) { selectView(v); return true; }
    if (name.startsWith("gltf:")) { camSel.value = name; onCamSel(); return true; }
    return false;
}
function onCamSel() {
    const v = camSel.value;
    if (!st.scene || !st.entry) return;
    if (v.startsWith("view:")) { const view = st.entry.views.find((x) => `view:${x.name}` === v); if (view) selectView(view); return; }
    if (v.startsWith("gltf:")) {
        const i = Number(v.slice(5)); const cams = st.scene.getCameras(); const c = cams[i];
        if (c) { const cur = st.scene.camera; cur.setPosition(c.getPosition()); cur.setTarget(c.getTarget()); cur.setUpVector(c.getUpVector()); cur.setFocalLength(c.getFocalLength()); cur.setFrameHeight(c.getFrameHeight()); cur.setAspectRatio(W / H); }
    }
    st.view = null; showRef(); resetAccum();
}
camSel.addEventListener("change", onCamSel);
function showRef() {
    const img = $<HTMLImageElement>("refImg"), empty = $("refEmpty"), fig = $("refFig");
    const v = st.view;
    if (v?.ref) { img.src = url(v.ref); img.hidden = false; empty.hidden = true; $("refCap").textContent = `Blender Cycles reference, ${v.name} (${v.choice}), 128 spp`; }
    else { img.hidden = true; empty.hidden = false; empty.textContent = st.entry?.views.length ? "pick a v* camera to see its Cycles reference" : "no Cycles reference for this scene"; $("refCap").textContent = "Blender Cycles reference"; }
    fig.classList.toggle("stale", !!v && st.viewMoved);
    if (v && st.viewMoved) $("refCap").textContent += " - camera moved, reference no longer matches";
}
function resetAccum() {
    st.frames = 0;
    (st.graph?.getPass("Accum") as { reset?: () => void } | undefined)?.reset?.();
}

// ---------- animation ----------
function setupAnimation(scene: Scene) {
    const has = scene.hasAnimation();
    $("animBox").hidden = !has;
    $("play").textContent = "▶ play";
    $("animT").textContent = has ? "t = 0.00 s (paused)" : "";
}
$("play").addEventListener("click", () => {
    st.playing = !st.playing; st.lastNow = -1;
    $("play").textContent = st.playing ? "❚❚ pause" : "▶ play";
});
$("rewind").addEventListener("click", () => { st.t = 0; if (st.scene?.hasAnimation()) { st.scene.animate(0); resetAccum(); } $("animT").textContent = "t = 0.00 s"; });

// ---------- comment UI ----------
function showComment(entry: SceneEntry) {
    const c = drafts.get(entry.id) ?? st.comments[entry.id];
    $<HTMLTextAreaElement>("comment").value = c?.comment ?? "";
    $<HTMLInputElement>("reviewed").checked = !!c?.reviewed;
    $("reviewFor").textContent = entry.id;
    $<HTMLTextAreaElement>("comment").disabled = false; $<HTMLInputElement>("reviewed").disabled = false;
    if (dirty.has(entry.id) || inFlight.has(entry.id)) setSaveState(entry.id, "saving…", "mut");
    else { const sc = st.comments[entry.id]; setSaveState(entry.id, sc?.updated ? `saved ${new Date(sc.updated).toLocaleString()}` : "not reviewed yet", sc?.updated ? "ok" : "mut"); }
}
function captureDraftIfChanged() {
    const id = st.selectedId; if (!id) return;
    const cur = { comment: $<HTMLTextAreaElement>("comment").value, reviewed: $<HTMLInputElement>("reviewed").checked };
    const base = drafts.get(id) ?? st.comments[id] ?? { comment: "", reviewed: false };
    if (cur.comment !== base.comment || cur.reviewed !== base.reviewed) captureDraft();
}
$("comment").addEventListener("input", scheduleSave);
$("reviewed").addEventListener("change", () => { captureDraft(); setSaveState(st.selectedId ?? "", "saving…", "mut"); void flushAll(); });

function showInfo(e: SceneEntry, scene: Scene | null, sw?: Record<string, unknown>) {
    const rows: [string, string][] = [["id", e.id], ["folder", e.folder], ["kind", e.kind], ["size", fmtMB(e.bytes)], ["category", e.category ?? ""], ["usable for items", e.usable ?? ""], ["A431 verdict", e.verdict ?? ""], ["licence", e.licence ?? ""], ["sky (linear)", e.sky ? e.sky.map((x) => x.toFixed(3)).join(", ") : "none"]];
    if (scene) rows.push(["instances", String(scene.getGeometryInstanceCount())], ["lights", String(scene.getLightCount())], ["animated", scene.hasAnimation() ? "yes" : "no"], ["glTF cameras", String(scene.getCameras().length)]);
    if (sw) rows.push(["load", `fetch ${sw.fetchMs} ms, import ${sw.importMs} ms, install+1st frame ${sw.installAndFirstFrameMs} ms`], ["programs", `${sw.newProgramCompiles} new compiles, ${sw.cacheHits} cache hits${sw.graphReused ? " (graph reused)" : " (first scene: graph built)"}`]);
    const dl = $("info"); dl.replaceChildren();
    for (const [k, v] of rows) { const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd"); dd.textContent = v; dl.append(dt, dd); }
    if (e.source) { const dt = document.createElement("dt"); dt.textContent = "source"; const dd = document.createElement("dd"); const a = document.createElement("a"); a.href = e.source; a.textContent = e.source; a.target = "_blank"; a.rel = "noopener"; dd.append(a); dl.append(dt, dd); }
}

// ---------- main ----------
async function main() {
    setAssetBase(BASE);
    // One hit-info layout for every scene: scene swaps then reuse the cached VBuffer/PathTracer programs unless the
    // scene's material/light features differ (see Scene.stableHitInfoLayout).
    Scene.stableHitInfoLayout = new URLSearchParams(location.search).get("stableHitInfo") !== "0";
    // Scene list and review panel first: commenting/reviewing never waits for (or depends on) WebGPU or a scene load.
    const [list] = await Promise.all([fetch(url("data/scenes.json")).then((r) => r.json()), loadComments()]);
    st.scenes = list.scenes;
    buildOptions();
    window.addEventListener("keydown", (e) => {
        if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
        if (e.key === ",") { step(-1); return; } if (e.key === ".") { step(1); return; }
        if (st.cam?.handleKey(e)) e.preventDefault();
    });
    window.addEventListener("keyup", (e) => st.cam?.handleKey(e));
    sel.addEventListener("change", () => void selectScene(sel.value));
    $("prev").addEventListener("click", () => step(-1));
    $("next").addEventListener("click", () => step(1));
    $("onlyOpen").addEventListener("change", buildOptions);
    $("ev").addEventListener("input", () => { st.ev = Number($<HTMLInputElement>("ev").value); $("evVal").textContent = String(st.ev); });
    $("accum").addEventListener("change", () => { st.accumulate = $<HTMLInputElement>("accum").checked; resetAccum(); });
    $("maxFrames").addEventListener("change", () => { st.maxFrames = Math.max(1, Number($<HTMLInputElement>("maxFrames").value) || 512); });
    const hash = decodeURIComponent(location.hash.slice(1));
    const first = st.scenes.find((s) => s.id === hash) ?? st.scenes[0];
    if (first) void selectScene(first.id);
    if (!navigator.gpu) { status("WebGPU is not available in this browser (use a recent Chrome/Edge, or Safari 26+)."); return; }
    status("starting WebGPU and the shader compiler...");
    // Device.create gives up when requestAdapter returns null; that happens transiently while the browser's GPU
    // process is still starting (seen on a headless Linux node), so retry a few times before giving up.
    let dev: Device | null = null;
    for (let i = 0; !dev; i++) {
        try { dev = await Device.create(); } catch (e) {
            if (i >= 5 || !/adapter/i.test(String(e))) throw e;
            status(`waiting for a WebGPU adapter (try ${i + 2})...`);
            await new Promise((r) => setTimeout(r, 1000 * (i + 1)));
        }
    }
    st.device = dev;
    ctx = canvas.getContext("webgpu")!;
    format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device: dev.gpuDevice, format });
    dev.gpuDevice.lost.then((i) => status(`GPU device lost: ${i.message}. Reload the page.`));
    await initProgramSystem(dev);
    const cam = new CameraController(canvas, () => st.scene);
    st.cam = cam;
    if (st.selectedId) void selectScene(st.selectedId);  // load the scene picked while the GPU was starting

    const frame = (now: number) => {
        try {
            const scene = st.scene, g = st.graph;
            if (scene && g && st.loading === 0) {
                let dirty = cam.update(scene, now);
                if (dirty && st.view && !st.viewMoved) { st.viewMoved = true; showRef(); }
                if (st.playing && scene.hasAnimation()) {
                    if (st.lastNow >= 0) st.t += (now - st.lastNow) / 1000;
                    st.lastNow = now;
                    if (scene.animate(st.t)) dirty = true;
                    $("animT").textContent = `t = ${st.t.toFixed(2)} s`;
                }
                if (dirty || !st.accumulate) resetAccum();
                if (st.frames < st.maxFrames) {
                    g.execute(dev.renderContext);
                    st.frames++;
                }
                const tex = g.getOutput(GRAPH.output);
                if (tex) { present(dev, tex); runProbes(); }
                const cs = compileStats();
                status(`${st.entry?.id ?? ""} · ${st.frames >= st.maxFrames ? `converged at ${st.maxFrames}` : `frame ${st.frames}`} spp · programs compiled this session: ${cs?.compiled ?? "?"} (cache hits ${cs?.cacheHits ?? "?"}) · scene switches: ${Math.max(0, st.switches.length - 1)}`);
            }
        } catch (e) {
            st.errors.push(String((e as Error)?.stack ?? e));
            status(`render error: ${String(e).slice(0, 300)}`);
        }
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    (window as unknown as { __viewerReady: boolean }).__viewerReady = true;
}
main().catch((e) => { st.errors.push(String(e?.stack ?? e)); status(`startup failed: ${String(e)}`); });
