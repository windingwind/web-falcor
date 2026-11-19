/// <reference types="vite/client" />
/**
 * Shared history-texture infrastructure for stateful temporal plugin passes (V2R, web-falcor @ e969701).
 *
 * What web-falcor already has and what is reused here:
 *  - TAA (render-passes/TAA): one persistent `prevColor` texture, (re)allocated when colorOut's size/format changes,
 *    filled with ctx.blit(colorOut, prevColor) after the pass. It never resets (no camera-cut handling).
 *  - AccumulatePass: resets on setScene and, with autoReset, when `scene.updateVersion | camera.getChangeKey()` changes
 *    (any camera move resets, which is right for accumulation but wrong for temporal filters).
 *  - Falcor GBufferRaster `mvec` (RG32F) = previous minus current screen position in UV units (fraction of W/H, y down);
 *    Camera.beginFrame() (called by RenderGraph.execute) rolls prevViewProj, so mvec is relative to the last executed frame.
 *  This module keeps TAA's allocate-on-shape-change idiom and Accumulate's setScene reset, and adds what both lack:
 *  ping-pong history pairs (a WebGPU texture may not be read and written in one dispatch, so no blit is needed),
 *  a frame counter since the last reset (= RPI Frame.t), a shared clip clock (fps) and an explicit camera-cut epoch.
 *
 * Reset triggers (history.valid = false, frame = 0):
 *  1. graph rebuild: a new RenderGraph creates new pass instances, hence new History objects (nothing is global but the clock);
 *  2. setScene (call history.reset() from the pass's setScene, done by TemporalPass);
 *  3. output size change (all persistent textures are reallocated);
 *  4. camera cut: temporalClock().cut() bumps a global epoch (the driver calls it; e.g. V2R.cameraCut());
 *  5. optional auto-cut: property `autoCut` > 0 resets when the camera position jumps by more than autoCut scene units
 *     between two executed frames;
 *  6. explicit `reset()` (also via property change on rebuild).
 * Reprojection: Slang `reproject(hist, mvTex, p, dim)` / `warpBorder(...)` in TemporalCommon.slang (prepended to every shader).
 */
import { ComputePass, Properties, RenderPass, RenderPassReflection, FieldFlags, ResourceBindFlags, ResourceFormat, ResourceType, Texture,
    type CompileData, type Device } from "@web-falcor/falcor";
import commonSlang from "./TemporalCommon.slang?raw";

export type TemporalClock = { epoch: number; fps: number; cut(): number };
const G = globalThis as unknown as { __v2rTemporalClock?: TemporalClock };
/** One clock per page, shared by all temporal plugins (and the driver): fps of the clip + camera-cut epoch. */
export function temporalClock(): TemporalClock {
    return (G.__v2rTemporalClock ??= { epoch: 0, fps: 24, cut() { return ++this.epoch; } });
}

export const UAV_SRV = ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource;

export function newTexture(device: Device, w: number, h: number, format: ResourceFormat, name: string): Texture {
    return new Texture(device, { type: ResourceType.Texture2D, width: w, height: h, format, bindFlags: UAV_SRV, name } as never);
}

/** Per-pass persistent history buffers. Call begin() at the top of execute(), end() after the last dispatch of a frame. */
export class History {
    frame = 0;            // frames since the last reset (RPI Frame.t)
    valid = false;        // history buffers hold the previous frame
    autoCut = 0;          // > 0: reset when the camera jumps farther than this (scene units)
    private epoch: number;
    private dims = "";
    private tex = new Map<string, Texture>();
    private pairs = new Map<string, [Texture, Texture]>();
    private flip = 0;
    private lastCamPos: [number, number, number] | null = null;
    resets = 0;
    lastResetReason = "init";

    constructor(private device: Device, private owner: string) { this.epoch = temporalClock().epoch; }

    reset(reason = "explicit"): void { this.frame = 0; this.valid = false; this.flip = 0; this.resets++; this.lastResetReason = reason; }

    /** Checks the reset triggers for this frame. */
    begin(w: number, h: number, scene?: { camera: { getPosition(): { x: number; y: number; z: number } } } | null): void {
        const d = `${w}x${h}`;
        if (d !== this.dims) { this.dims = d; this.tex.clear(); this.pairs.clear(); this.reset("resize"); }
        const c = temporalClock();
        if (this.epoch !== c.epoch) { this.epoch = c.epoch; this.reset("cut"); }
        if (scene) {
            const p = scene.camera.getPosition();
            const cur: [number, number, number] = [p.x, p.y, p.z];
            if (this.autoCut > 0 && this.lastCamPos && Math.hypot(cur[0] - this.lastCamPos[0], cur[1] - this.lastCamPos[1], cur[2] - this.lastCamPos[2]) > this.autoCut)
                this.reset("autoCut");
            this.lastCamPos = cur;
        }
    }

    /** Persistent single texture (scratch or state written once per frame). */
    texture(name: string, w: number, h: number, format = ResourceFormat.RGBA32Float): Texture {
        const k = `${name}:${w}x${h}:${format}`;
        let t = this.tex.get(k);
        if (!t) { t = newTexture(this.device, w, h, format, `${this.owner}::${name}`); this.tex.set(k, t); }
        return t;
    }

    /** Ping-pong history: `prev` = what was written last frame (valid only if this.valid), `next` = write target now. */
    pair(name: string, w: number, h: number, format = ResourceFormat.RGBA32Float): { prev: Texture; next: Texture } {
        const k = `${name}:${w}x${h}:${format}`;
        let p = this.pairs.get(k);
        if (!p) { p = [0, 1].map((i) => newTexture(this.device, w, h, format, `${this.owner}::${name}${i}`)) as [Texture, Texture]; this.pairs.set(k, p); }
        return this.flip ? { prev: p[1], next: p[0] } : { prev: p[0], next: p[1] };
    }

    end(): void { this.frame++; this.valid = true; this.flip ^= 1; }
}

/** Halton radical inverse (RPI halton). */
export function halton(i: number, b: number): number {
    let f = 1, r = 0;
    while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); }
    return r;
}
export const f32 = Math.fround;

/** Compute pass from TemporalCommon.slang + the pass shader. One instance per dispatch (each owns its constant buffer). */
export function makePass(device: Device, shader: string, name: string): ComputePass {
    return ComputePass.create(device, { modules: [{ sources: [{ string: `${commonSlang}\n${shader}`, path: `Plugins/Temporal/${name}.cs.slang` }] }] });
}

export type PortSpec = [name: string, desc: string, optional?: boolean];

/** Base class: params as properties, History with setScene reset, standard reflection (inputs + one RGBA32F `dst`). */
export abstract class TemporalPass<P extends Record<string, unknown>> extends RenderPass {
    protected p: P;
    protected history: History;
    private stages: ComputePass[] = [];
    private dummies = new Map<string, Texture>();
    constructor(device: Device, props: Properties, defaults: P, protected kName: string, protected shader: string, protected ports: PortSpec[]) {
        super(device);
        this.p = { ...defaults };
        for (const k of Object.keys(defaults)) (this.p as Record<string, unknown>)[k] = props.get(k, defaults[k] as never);
        this.history = new History(device, kName);
        this.history.autoCut = Number((this.p as Record<string, unknown>).autoCut ?? 0);
    }
    override getProperties(): Properties { return new Properties({ ...this.p }); }
    override setScene(scene: typeof this.scene): void { super.setScene(scene); this.history.reset("setScene"); }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        for (const [n, d, opt] of this.ports) {
            const f = r.addInput(n, d).bindFlags(ResourceBindFlags.ShaderResource);
            if (opt) f.flags(FieldFlags.Optional);
        }
        r.addOutput("dst", `${this.kName} output`).texture2D(w, h).format(ResourceFormat.RGBA32Float).bindFlags(UAV_SRV);
        return r;
    }
    /** i-th dispatch of a frame (separate constant buffers). */
    protected stage(i: number): ComputePass { return (this.stages[i] ??= makePass(this.device, this.shader, this.kName)); }
    /** 1x1 placeholder for unused slots; read and write slots get distinct textures. */
    protected dummy(slot: string): Texture {
        let t = this.dummies.get(slot);
        if (!t) { t = newTexture(this.device, 1, 1, ResourceFormat.RGBA32Float, `${this.kName}::dummy_${slot}`); this.dummies.set(slot, t); }
        return t;
    }
    /** Debug/driver view of the temporal state. */
    temporalState() { return { frame: this.history.frame, valid: this.history.valid, resets: this.history.resets, lastResetReason: this.history.lastResetReason }; }
}
