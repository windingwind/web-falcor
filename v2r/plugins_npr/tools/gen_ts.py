"""Generate the TS halves of the RPI NPR/post ports (plugins_npr/<Name>.ts) from one spec table.
Each plugin is self-contained (one .ts + one .cs.slang, the `web-falcor new` scaffold form used by plugins/{Toon,Outline,Bloom}).
Every shader shares one CB header (frameDim, dim, scale, mode, sigma, R + pass params) and read slots t0..t5 + outT; the TS side runs
1..n dispatches ("stages"), each with its own ComputePass/CB, and binds a 1x1 dummy into unused slots (WebGPU: a texture may not be
sampled and written in one dispatch).  Usage: python3 tools/gen_ts.py  (writes ../*.ts)"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)

# name, rpi pass, file, defaults, categorical choices, inputs (static list or TS expression), desc, execute body
# Body helpers (in scope): T (input textures by port), dst, W, H, scale, P (numeric params incl. cat -> index), run(mode, extra, binds, w, h),
# tex(name, w, h), f32, pyRound, ipx, gR(sigma) -> {sigma, R} as the torch gauss_blur (clamp 0.3, R = ceil(3 s) + 1).
BLUR2 = """const blur2 = (inT: Texture, sig: number, outT: Texture, w: number, h: number, vMode = 2, vBinds: Record<string, Texture> = {}) => {
            const tmp = this.tex(`tmp${w}x${h}`, w, h);
            run(1, { dim: [w, h], ...gR(sig) }, { t0: inT }, tmp, w, h);
            run(vMode, { dim: [w, h], ...gR(sig) }, { t0: tmp, ...vBinds }, outT, w, h);
        };"""

SPECS = [
    # ---------------------------------------------------------------- post / pipeline
    ("Exposure", "exposure", "passes.py", {"ev": 0.0}, {}, [("src", "colour")], "RPI exposure (x * 2^ev)",
     "run(0, { gain: f32(Math.pow(2, f32(P.ev!))) }, { t0: T.src! }, dst, W, H);"),
    ("TonemapAces", "tonemap_aces", "passes.py", {"prescale": 1.0}, {}, [("src", "colour (linear HDR)")], "RPI ACES (Narkowicz) tonemap",
     "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("TonemapReinhard", "tonemap_reinhard", "passes.py", {"prescale": 1.0, "white": 4.0}, {}, [("src", "colour (linear HDR)")],
     "RPI extended Reinhard tonemap", "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("TonemapFilmic", "tonemap_filmic", "passes.py", {"prescale": 1.6, "white": 6.0}, {}, [("src", "colour (linear HDR)")],
     "RPI Hable/Uncharted2 filmic tonemap", "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("Curves", "curves", "passes.py", {"lift": 0.0, "gamma": 1.0, "gain": 1.0}, {}, [("src", "colour")], "RPI lift/gamma/gain curves",
     "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("Lut", "lut", "passes.py", {"name": "teal_orange", "strength": 1.0},
     {"name": ["teal_orange", "bleach_bypass", "sepia", "cross_process", "mono", "warm", "cool"]}, [("src", "colour")],
     "RPI 3D-LUT colour look (17^3 lattice, trilinear)", "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("ColorBalance", "color_balance", "passes.py", {"saturation": 1.0, "temperature": 0.0, "tint": 0.0}, {}, [("src", "colour")],
     "RPI saturation / temperature / tint", "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("Fog", "fog", "passes.py", {"density": 1.5, "start": 0.1, "r": 0.7, "g": 0.75, "b": 0.8}, {},
     [("src", "colour"), ("depth", "normalised depth (r), far = 1")], "RPI exponential depth fog",
     "run(0, {}, { t0: T.src!, t1: T.depth! }, dst, W, H);"),
    ("Vignette", "vignette", "passes.py", {"strength": 0.5, "radius": 0.6, "softness": 0.5}, {}, [("src", "colour")], "RPI smoothstep vignette",
     "run(0, {}, { t0: T.src! }, dst, W, H);"),
    ("ChromaticAberration", "chromatic_aberration", "passes.py", {"shift": 2.0}, {}, [("src", "colour")],
     "RPI radial chromatic aberration (R/B radial rescale, bilinear border)",
     "run(0, { kk: f32(f32(f32(P.shift!) * 2) / 512) }, { t0: T.src! }, dst, W, H);"),
    ("Blur", "blur", "passes.py", {"sigma": 1.5}, {}, [("src", "colour")], "RPI separable Gaussian blur (replicate border)",
     BLUR2 + "\n        blur2(T.src!, f32(f32(P.sigma!) * scale), dst, W, H);"),
    ("Sharpen", "sharpen", "passes.py", {"amount": 1.0, "sigma": 1.2}, {}, [("src", "colour")], "RPI unsharp mask",
     BLUR2 + "\n        blur2(T.src!, f32(f32(P.sigma!) * scale), dst, W, H, 3, { t1: T.src! });"),
    ("Dof", "dof", "passes.py", {"focus": 0.4, "max_coc": 6.0}, {}, [("src", "colour"), ("depth", "normalised depth (r)")],
     "RPI depth of field (CoC-indexed blend of 3 Gaussian levels)",
     BLUR2 + """
        const mc = f32(f32(P.max_coc!) * scale);
        const b = [0.25, 0.5, 1.0].map((f, i) => { const o = this.tex(`b${i}`, W, H); blur2(T.src!, f32(mc * f), o, W, H); return o; });
        run(3, {}, { t0: T.src!, t1: b[0]!, t2: b[1]!, t3: b[2]!, t4: T.depth! }, dst, W, H);"""),
    ("Grain", "grain", "passes.py", {"amount": 0.05, "size": 1.5, "noiseSource": "hash"}, {"noiseSource": ["hash", "input"]},
     "this.p.noiseSource === 'input' ? [['src', 'colour'], ['noise', 'static N(0,1) noise (r), e.g. the torch randn(seed 1234) texture']] : [['src', 'colour']]",
     "RPI film grain (blurred static Gaussian noise, normalised by its global std)",
     BLUR2 + """
        const n0 = this.tex("n0", W, H), nb = this.tex("nb", W, H), rows = this.tex("rows", 1, H), stat = this.tex("stat", 1, 1);
        run(0, {}, { t0: T.noise ?? T.src! }, n0, W, H);                                   // noise source (copy or hash Box-Muller)
        blur2(n0, f32(f32(f32(f32(f32(P.size!) - 1) * 0.5) * scale) + f32(0.3)), nb, W, H);
        run(4, {}, { t0: nb }, rows, 1, H);                                                 // per-row sum, sum of squares
        run(5, {}, { t0: rows }, stat, 1, 1);                                               // global std (unbiased)
        run(6, {}, { t0: T.src!, t1: nb, t2: stat }, dst, W, H);"""),
    ("Blend", "blend", "passes.py", {"mode": "mix", "opacity": 1.0}, {"mode": ["mix", "multiply", "screen", "overlay", "add", "soft_light"]},
     [("a", "base colour"), ("b", "blend colour")], "RPI two-input blend modes", "run(0, {}, { t0: T.a!, t1: T.b! }, dst, W, H);"),
    ("MaskBlend", "mask_blend", "passes.py", {"mask": "luma", "threshold": 0.5, "softness": 0.1},
     {"mask": ["ao", "shadow", "depth_near", "depth_far", "fresnel", "specular", "luma"]},
     "(() => { const m = ['ao', 'shadow', 'depth', 'depth', 'normal', 'specular', ''][this.num('mask')]!; "
     "return m ? [['a', 'base colour'], ['b', 'blend colour'], [m, `${m} AOV (mask source)`]] : [['a', 'base colour'], ['b', 'blend colour']]; })()",
     "RPI AOV/luma-masked blend (the mask's AOV port appears per the `mask` param)",
     "const aux = T.ao ?? T.shadow ?? T.depth ?? T.normal ?? T.specular ?? T.a!;\n        run(0, {}, { t0: T.a!, t1: T.b!, t2: aux }, dst, W, H);"),
    ("Palette", "palette", "passes_sg.py",
     {"dark_r": 0.1, "dark_g": 0.1, "dark_b": 0.2, "mid_r": 0.5, "mid_g": 0.45, "mid_b": 0.4, "light_r": 0.95, "light_g": 0.9, "light_b": 0.8,
      "levels": 4, "softness": 0.08, "chroma": 0.3, "strength": 1.0}, {}, [("src", "colour")],
     "RPI/SPG 3-colour palette mapping of soft-quantised luminance", "run(0, { L: pyRound(P.levels!) }, { t0: T.src! }, dst, W, H);"),
    # ---------------------------------------------------------------- stylisation
    ("Gooch", "gooch", "passes.py", {"cool": 0.5, "warm": 0.5, "strength": 0.7}, {}, [("src", "colour"), ("shading", "white-diffuse shading (r)")],
     "RPI Gooch cool-to-warm shading", "run(0, {}, { t0: T.src!, t1: T.shading! }, dst, W, H);"),
    ("Hatching", "hatching", "passes.py", {"angle": 0.8, "period": 8.0, "strength": 0.8, "cross": 0.5}, {}, [("src", "colour")],
     "RPI luminance-driven (cross-)hatching",
     "const a = f32(P.angle!);\n        run(0, { ca: f32(Math.cos(a)), sa: f32(Math.sin(a)) }, { t0: T.src! }, dst, W, H);"),
    ("Halftone", "halftone", "passes.py", {"cell": 8.0, "angle": 0.4, "strength": 0.9}, {}, [("src", "colour")], "RPI rotated-grid halftone dots",
     BLUR2 + """
        const a = f32(P.angle!), lum = this.tex("lum", W, H);
        const cb = { ca: f32(Math.cos(a)), sa: f32(Math.sin(a)) };
        run(4, cb, { t0: T.src! }, lum, W, H);                                         // t = lum^(1/2.2)
        const tmp = this.tex(`tmp${W}x${H}`, W, H), s = f32(f32(f32(P.cell!) * f32(0.3)) * scale);
        run(1, { dim: [W, H], ...gR(s) }, { t0: lum }, tmp, W, H);
        run(3, { dim: [W, H], ...gR(s), ...cb }, { t0: tmp, t1: T.src! }, dst, W, H);  // v-blur + dots"""),
    ("Pixelate", "pixelate", "passes.py", {"block": 4}, {}, [("src", "colour")], "RPI pixelate (adaptive avg-pool + nearest upsample)",
     "const k = ipx(P.block!, scale);\n        run(0, { k, cells: [Math.max(1, Math.floor(W / k)), Math.max(1, Math.floor(H / k))] }, { t0: T.src! }, dst, W, H);"),
    ("Dither", "dither", "passes.py", {"levels": 4, "strength": 1.0}, {}, [("src", "colour")], "RPI ordered (4x4 Bayer) dither",
     "run(0, { k: Math.max(1, pyRound(scale * 2)), L: pyRound(P.levels!) - 1 }, { t0: T.src! }, dst, W, H);"),
    ("Kuwahara", "kuwahara", "passes.py", {"radius": 3}, {}, [("src", "colour")], "RPI soft (softmax-weighted) 4-quadrant Kuwahara",
     "run(0, { r: ipx(P.radius!, scale) }, { t0: T.src! }, dst, W, H);"),
    ("Posterise", "posterise", "passes.py", {"levels": 5, "softness": 0.05}, {}, [("src", "colour")], "RPI soft per-channel posterisation",
     "run(0, { L: pyRound(P.levels!) }, { t0: T.src! }, dst, W, H);"),
    ("Xdog", "xdog", "passes.py", {"sigma": 1.2, "threshold": 0.01, "strength": 0.9}, {}, [("src", "colour")],
     "RPI XDoG-style line darkening (DoG of luminance)",
     BLUR2 + """
        const l = this.tex("l", W, H), b1 = this.tex("b1", W, H), b2 = this.tex("b2", W, H), s = f32(f32(P.sigma!) * scale);
        run(4, {}, { t0: T.src! }, l, W, H);
        blur2(l, s, b1, W, H);
        blur2(l, f32(f32(1.6) * s), b2, W, H);
        run(3, {}, { t0: T.src!, t1: b1, t2: b2 }, dst, W, H);"""),
    ("Watercolor", "watercolor", "passes_sg.py", {"wetness": 2.5, "edge": 0.6, "paper": 0.5, "granulation": 0.5, "grain_scale": 5.0, "strength": 1.0}, {},
     [("src", "colour"), ("depth", "normalised depth (r)"), ("normal", "normal (rgb)")],
     "RPI/SPG watercolour (wet blur, edge darkening, paper + granulation noise)",
     BLUR2 + """
        const s = f32(f32(P.wetness!) * scale), gs = f32(P.grain_scale!), w2 = Math.floor(W / 2), h2 = Math.floor(H / 2);
        const r3 = (v: number) => f32(Math.round(v * 1000) / 1000);           // python round(cell, 3), then float32
        const cells = { cP0: r3(8 * gs), cP1: r3(8 * gs / 2), cP2: r3(8 * gs / 4), cG: r3(gs), cN: r3(Math.max(1, gs / 3)) };
        const c = this.tex("c", W, H), cb = this.tex("cb", W, H), l2 = this.tex("l2", w2, h2), lb = this.tex("lb", w2, h2), e = this.tex("e", W, H), eb = this.tex("eb", W, H);
        run(4, {}, { t0: T.src! }, c, W, H);                                   // c = to_g(x)
        blur2(c, s, cb, W, H);                                                 // cb
        run(5, { dim: [w2, h2] }, { t0: cb }, l2, w2, h2);                     // avg_pool2(lum(cb))
        blur2(l2, s, lb, w2, h2);
        run(6, {}, { t1: T.depth!, t2: T.normal! }, e, W, H);                  // geo edges, clamp 0..1
        blur2(e, f32(0.5 * s), eb, W, H);
        run(7, { hdim: [w2, h2], ...cells }, { t0: T.src!, t1: cb, t2: lb, t3: eb }, dst, W, H);"""),
    ("Painterly", "painterly", "passes_sg.py", {"length": 8.0, "smooth": 4.0, "texture": 0.5, "strength": 1.0}, {},
     [("src", "colour"), ("normal", "normal (rgb)")], "RPI/SPG painterly strokes (structure-tensor LIC + brush-streak noise)",
     BLUR2 + """
        const w2 = Math.floor(W / 2), h2 = Math.floor(H / 2), L = f32(P.length!);
        const J = this.tex("J", W, H), J2 = this.tex("J2", w2, h2), JB = this.tex("JB", w2, h2), S = this.tex("S", W, H);
        run(4, {}, { t0: T.src!, t1: T.normal! }, J, W, H);                     // structure tensor (E, F, G)
        run(5, { dim: [w2, h2] }, { t0: J }, J2, w2, h2);                       // avg_pool2
        blur2(J2, f32(f32(f32(P.smooth!) * scale) / 2), JB, w2, h2);
        run(6, {}, { t0: T.src! }, S, W, H);                                    // (to_g(x), value noise)
        const nh = Math.ceil(L / 3);
        run(7, { hdim: [w2, h2], nh, sig: f32(L / 3), sqk: f32(Math.sqrt(2 * nh + 1)) }, { t0: T.src!, t1: JB, t2: S }, dst, W, H);"""),
    ("Sketch", "sketch", "passes_sg.py", {"strokes": 2, "jitter": 1.5, "threshold": 0.1, "wash": 0.5, "strength": 1.0}, {},
     [("src", "colour"), ("depth", "normalised depth (r)"), ("normal", "normal (rgb)")],
     "RPI/SPG jittered multi-stroke sketch lines",
     """const e = this.tex("e", W, H), e2 = this.tex("e2", W, H), k = 2 * ipx(1, scale) - 1;
        run(4, {}, { t0: T.src!, t1: T.depth!, t2: T.normal! }, e, W, H);    // edge field
        if (k > 1) run(5, { r: (k - 1) >> 1 }, { t0: e }, e2, W, H);          // max-pool dilation
        run(6, { ns: Math.max(1, pyRound(P.strokes!)) }, { t0: T.src!, t1: k > 1 ? e2 : e }, dst, W, H);"""),
]

TEMPLATE = r'''/// <reference types="vite/client" />
/** __NAME__: port of the RPI torch pass `__RPI__` (girecon rpi/rpi/__FILE__) for web-falcor @ e969701.
 *  __DESC__. Generated by plugins_npr/tools/gen_ts.py; math lives in __NAME__.cs.slang. Params as in RPI (px at 512 width, scaled by W/512). */
import { ComputePass, Properties, RenderData, RenderPass, RenderPassReflection, ResourceBindFlags, ResourceFormat, ResourceType, Texture,
    registerRenderPass, type CompileData, type Device, type RenderContext } from "@web-falcor/falcor";
import shaderSource from "./__NAME__.cs.slang?raw";

type V = number | string;
const DEF: Record<string, V> = __DEF__;
const CATS: Record<string, string[]> = __CATS__;
const SLOTS = ["t0", "t1", "t2", "t3", "t4", "t5"];
/** CB field of a param: <k>Id for categorical; p_<k> where the name clashes with a CB/Slang identifier */
const cbName = (k: string) => k in CATS ? `${k}Id` : (["sigma", "cross", "length", "texture", "smooth"].includes(k) ? `p_${k}` : k);
const f32 = Math.fround;
/** python round() (half to even) */
const pyRound = (v: number) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };
/** rpi ipx: max(lo, round(v * scale)) */
const ipx = (v: number, scale: number, lo = 1) => Math.max(lo, pyRound(v * scale));
/** torch gauss_blur support: s = max(sigma, 0.3) (float32), R = ceil(3 s) + 1 */
const gR = (sigma: number) => { const s = Math.max(f32(sigma), f32(0.3)); return { sigma: s, R: Math.ceil(3 * s) + 1 }; };

export class __NAME__ extends RenderPass {
    private p: Record<string, V> = { ...DEF };
    private passes: ComputePass[] = [];
    private texs = new Map<string, Texture>();
    private stage = 0;
    constructor(device: Device, props: Properties) {
        super(device);
        for (const k of Object.keys(DEF)) this.p[k] = props.get(k, DEF[k]);
    }
    override getProperties(): Properties { return new Properties({ ...this.p }); }
    private num(k: string): number {
        const v = this.p[k]!, c = CATS[k];
        if (c) { const i = typeof v === "string" ? c.indexOf(v) : Math.round(Number(v)); if (i < 0 || i >= c.length) throw new Error(`__NAME__: bad ${k}=${v}`); return i; }
        return Number(v);
    }
    private ports(): string[][] { return __INPUTS__; }
    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        for (const [n, d] of this.ports()) r.addInput(n!, d!).bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "__NAME__ output").texture2D(w, h).format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }
    private tex(name: string, w: number, h: number): Texture {
        let t = this.texs.get(name);
        if (!t || t.width !== w || t.height !== h) {
            t = new Texture(this.device, { type: ResourceType.Texture2D, width: w, height: h, mipLevels: 1, format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource, name: `__NAME__::${name}` });
            this.texs.set(name, t);
        }
        return t;
    }
    override execute(ctx: RenderContext, rd: RenderData): void {
        const T: Record<string, Texture | undefined> = {};
        for (const [n] of this.ports()) { const x = rd.getTexture(n!); if (!x) return; T[n!] = x; }
        const dst = rd.getTexture("dst");
        if (!dst) return;
        const W = dst.width, H = dst.height, scale = W / 512;
        const P: Record<string, number> = {};
        for (const k of Object.keys(DEF)) P[k] = this.num(k);
        const dummy = this.tex("dummy", 1, 1);
        this.stage = 0;
        // one ComputePass (own constant buffer) per dispatch, so all stages can share one encoder
        const run = (mode: number, extra: Record<string, unknown>, binds: Record<string, Texture>, out: Texture, w: number, h: number) => {
            const pass = (this.passes[this.stage++] ??= ComputePass.create(this.device,
                { modules: [{ sources: [{ string: shaderSource, path: "Plugins/__NAME__/__NAME__.cs.slang" }] }] }));
            const root = pass.getRootVar();
            const cb: Record<string, unknown> = { frameDim: [W, H], dim: [w, h], scale, mode, sigma: 0, R: 0 };
            for (const k of Object.keys(DEF)) cb[cbName(k)] = P[k];   // categorical -> int index field <k>Id
            Object.assign(cb, extra);
            cb.dim = [w, h];
            // fields/slots the compiled shader does not use may be stripped from reflection: skip those (setter throws "No member ...")
            const set = (f: () => void, what: string) => { try { f(); } catch (e) { if (!/No (member|shader parameter|constant buffer)/.test(String(e))) throw e; if (binds[what]) throw e; } };
            for (const [k, v] of Object.entries(cb)) set(() => { root["CB"][k] = v; }, k);
            for (const s of SLOTS) set(() => { root[s] = binds[s] ?? dummy; }, s);
            root["outT"] = out;
            pass.execute(ctx, w, h);
        };
        __BODY__
    }
}
registerRenderPass("__NAME__", (d, p) => new __NAME__(d, p), { desc: "__DESC__" });
'''

for name, rpi, f, d, cats, ins, desc, body in SPECS:
    inputs = ins if isinstance(ins, str) else json.dumps([list(x) for x in ins])
    s = (TEMPLATE.replace("__NAME__", name).replace("__RPI__", rpi).replace("__FILE__", f).replace("__DESC__", desc)
         .replace("__DEF__", json.dumps(d)).replace("__CATS__", json.dumps(cats)).replace("__INPUTS__", inputs).replace("__BODY__", body))
    open(os.path.join(OUT, f"{name}.ts"), "w").write(s)
print(len(SPECS), "TS plugins written")
