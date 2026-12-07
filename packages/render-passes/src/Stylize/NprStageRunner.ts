/**
 * Shared per-instance multi-stage compute runner for ported stylize/NPR nodes (A428 / N2).
 *
 * Each node owns its own `NprStageRunner` instance (no shared module-level GPU resource cache).
 */
import {
    ComputePass,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    Texture,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";

const kSlots = ["t0", "t1", "t2", "t3", "t4", "t5"] as const;
const kClashingCbNames = new Set(["sigma", "cross", "length", "texture", "smooth"]);

export const f32 = Math.fround;

/** Python-compatible round-half-to-even for parity with RPI filter radii. */
export function pyRound(v: number): number {
    const r = Math.round(v);
    return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** RPI pixel radius scaling: max(lo, round(v * scale)). */
export function ipx(v: number, scale: number, lo = 1): number {
    return Math.max(lo, pyRound(v * scale));
}

/** Gaussian blur support matching RPI torch gauss_blur: s = max(sigma, 0.3), R = ceil(3 s) + 1. */
export function gaussSupport(sigma: number): { sigma: number; R: number } {
    const s = Math.max(f32(sigma), f32(0.3));
    return { sigma: s, R: Math.ceil(3 * s) + 1 };
}

/** Maps a property name to its CB field name in the NPR shader layout. */
export function nprCbName(key: string, categoricalKeys: ReadonlySet<string>): string {
    if (categoricalKeys.has(key)) return `${key}Id`;
    return kClashingCbNames.has(key) ? `p_${key}` : key;
}

/** Per-instance compute pass + scratch texture pool for multi-stage NPR shaders. */
export class NprStageRunner {
    private readonly mPasses: ComputePass[] = [];
    private readonly mTexs = new Map<string, Texture>();
    private mStage = 0;

    constructor(
        private readonly mDevice: Device,
        private readonly mPassName: string,
        private readonly mShaderPath: string,
    ) {}

    resetFrame(): void {
        this.mStage = 0;
    }

    tex(name: string, w: number, h: number): Texture {
        let t = this.mTexs.get(name);
        if (!t || t.width !== w || t.height !== h) {
            t = new Texture(this.mDevice, {
                type: ResourceType.Texture2D,
                width: w,
                height: h,
                mipLevels: 1,
                format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource,
                name: `${this.mPassName}::${name}`,
            });
            this.mTexs.set(name, t);
        }
        return t;
    }

    run(
        ctx: RenderContext,
        frameDim: readonly [number, number],
        scale: number,
        cbParams: Readonly<Record<string, number>>,
        mode: number,
        extra: Readonly<Record<string, unknown>>,
        binds: Readonly<Record<string, Texture>>,
        out: Texture,
        w: number,
        h: number,
    ): void {
        const pass = (this.mPasses[this.mStage++] ??= ComputePass.create(this.mDevice, { path: this.mShaderPath }));
        const root = pass.getRootVar();
        const dummy = this.tex("dummy", 1, 1);
        const cb: Record<string, unknown> = { frameDim: [frameDim[0], frameDim[1]], dim: [w, h], scale, mode, sigma: 0, R: 0 };
        for (const [k, v] of Object.entries(cbParams)) cb[k] = v;
        Object.assign(cb, extra);
        cb.dim = [w, h];
        const set = (fn: () => void, what: string) => {
            try {
                fn();
            } catch (e) {
                if (!/No (member|shader parameter|constant buffer)/.test(String(e))) throw e;
                if (binds[what]) throw e;
            }
        };
        for (const [k, v] of Object.entries(cb)) set(() => { root["CB"][k] = v; }, k);
        for (const s of kSlots) set(() => { root[s] = binds[s] ?? dummy; }, s);
        root["outT"] = out;
        pass.execute(ctx, w, h);
    }

    blur2(
        ctx: RenderContext,
        frameDim: readonly [number, number],
        scale: number,
        cbParams: Readonly<Record<string, number>>,
        inT: Texture,
        sig: number,
        outT: Texture,
        w: number,
        h: number,
        vMode = 2,
        vBinds: Readonly<Record<string, Texture>> = {},
    ): void {
        const tmp = this.tex(`tmp${w}x${h}`, w, h);
        this.run(ctx, frameDim, scale, cbParams, 1, { dim: [w, h], ...gaussSupport(sig) }, { t0: inT }, tmp, w, h);
        this.run(ctx, frameDim, scale, cbParams, vMode, { dim: [w, h], ...gaussSupport(sig) }, { t0: tmp, ...vBinds }, outT, w, h);
    }
}
