/**
 * SurfaceWetness, RainLayer and the rainy-night chain (pre-lighting SurfaceWetness -> DeferredLighting -> SSR -> RainLayer).
 *  1. RainLayer CPU parity: drop positions at `time`, streak projection, line coverage, occlusion and the integer
 *     accumulation against a CPU splat of the same drops.
 *  2. RainLayer is stateless and time-driven: same time = same layer (same graph, fresh graph), other time differs;
 *     opacity 0 = empty layer = DepthComposite identity.
 *  3. Cold vs consecutive on the whole rainy-night graph (SSR temporal on): shot X on a fresh graph equals X after shots
 *     A and B on one graph with a camera reset, a prime render or resetGraphHistory in between (bit for bit); without
 *     a cut X differs (control: SSR's history); with SSR temporal off the chain is stateless.
 *  4. RainLayer sky occlusion (RayTraced): under the floor plane (the "roof") drops vanish, drops with open sky above
 *     them are drawn exactly as without occlusion (bit for bit wherever no roofed drop lands); parity against the CPU
 *     splat minus the roofed drops (camera above the floor: only drops ending inside a box or below the floor are
 *     roofed; camera below the floor: the floor is a roof); default layer hashes (defaultHash) for comparison with the
 *     pass before the option existed.
 *  5. RainOcclusionMap -> RainLayer, SurfaceWetness, Ripples parity + fail-fast compile() checks.
 */

import { Properties, type Device, type RenderGraph, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, kBoxA, kBoxB, kSize, log, makeScene, read, type PassDecl } from "./stylize-helpers.js";
import { buildGraph, coldVsConsecutive, kPoseA, setPose, warmUp } from "./fx-helpers.js";

const kFar = 3.402823466e38;
/** One scene for every test of this file (a second Scene on the same device renders empty until the CopyContext fix lands). */
const kSky: [number, number, number] = [0.3, 0.35, 0.45];
const f32 = Math.fround;
const sat = (x: number) => Math.min(Math.max(x, 0), 1);

// ---------------------------------------------------------------------------------------------------------------- hash

function pcg(v: number): number {
    const state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
    const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
    return ((word >>> 22) ^ word) >>> 0;
}

const kWet = {
    wetness: 0.8, sideWetness: 0.3, darkening: 0.45, gloss: 0.6, puddleCoverage: 0.45, puddleEdge: 0.08, puddleScale: 0.6,
    puddleUpMin: 0.9, puddleRoughness: 0.02, rippleStrength: 1, rippleScale: 0.5, rippleRate: 1.5, time: 1.3, seed: 3,
};

const kWetEdges: [string, string][] = [
    ["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "L.skyIndirect"],
    ["G.vbuffer", "W.vbuffer"], ["G.viewW", "W.viewW"],
    ["G.vbuffer", "L.vbuffer"], ["G.viewW", "L.viewW"],
    ["W.wetnessMap", "L.wetnessMap"], ["W.wetNormal", "L.wetNormal"],
];

// ---------------------------------------------------------------------------------------------------------- RainLayer

interface RainParams { count: number; seed: number; box: number; speed: number; speedJitter: number; wind: number[]; exposure: number; width: number; maxLengthPx: number; colour: number[]; intensity: number; opacity: number; near: number; time: number }

function rnd(i: number, salt: number, seed: number): number {
    return (pcg((i ^ pcg((Math.imul(salt, 7919) + pcg(seed)) >>> 0)) >>> 0) >>> 8) / 16777216;
}

/** CPU splat of RainLayer (same algorithm, doubles; accumulation in the same fixed point). */
function rainCpu(scene: Scene, p: RainParams, pos: Float32Array, skip?: (head: number[]) => boolean): { rgba: Float32Array; depth: Float32Array; drawn: number } {
    const N = kSize;
    const cam = scene.camera;
    const cp = cam.getPosition(), ct = cam.getTarget();
    const C = [cp.x, cp.y, cp.z];
    let fwd = [ct.x - cp.x, ct.y - cp.y, ct.z - cp.z];
    const fl = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!);
    fwd = fwd.map((x) => x / fl);
    const vp = cam.getViewProjMatrix();
    const clip = (x: number[]) => [0, 1, 2, 3].map((r) => vp.get(r, 0) * x[0]! + vp.get(r, 1) * x[1]! + vp.get(r, 2) * x[2]! + vp.get(r, 3));
    const toPx = (c: number[]) => [(c[0]! / c[3]! * 0.5 + 0.5) * N, (-c[1]! / c[3]! * 0.5 + 0.5) * N];
    const vd = (x: number[]) => (x[0]! - C[0]!) * fwd[0]! + (x[1]! - C[1]!) * fwd[1]! + (x[2]! - C[2]!) * fwd[2]!;
    const sceneD = (qx: number, qy: number) => { const k = (qy * N + qx) * 4; return pos[k + 3] !== 0 ? vd([pos[k]!, pos[k + 1]!, pos[k + 2]!]) : kFar; };
    const acc = new Float64Array(N * N * 4), depth = new Float32Array(N * N).fill(kFar);
    const half = Math.max(p.width, 0.1) * 0.5;
    let drawn = 0;
    for (let i = 0; i < p.count; i++) {
        const base = [0, 1, 2].map((s) => rnd(i, s, p.seed) * p.box);
        const sp = p.speed * (1 + p.speedJitter * (rnd(i, 3, p.seed) - 0.5));
        const vel = [p.wind[0]!, -sp + p.wind[1]!, p.wind[2]!];
        const head = [0, 1, 2].map((c) => { const o = C[c]! - 0.5 * p.box; let q = base[c]! + vel[c]! * p.time - o; q -= p.box * Math.floor(q / p.box); return o + q; });
        const tail = [0, 1, 2].map((c) => head[c]! - vel[c]! * p.exposure);
        const dh = vd(head), dtl = vd(tail);
        if (dh < p.near || dtl < p.near) continue;
        const rel = Math.max(...[0, 1, 2].map((c) => Math.abs(head[c]! - C[c]!) / (0.5 * p.box)));
        const fade = sat((1 - rel) * 4);
        if (fade <= 0) continue;
        if (skip && skip(head)) continue;
        const a = toPx(clip(head));
        let b = toPx(clip(tail));
        let ab = [b[0]! - a[0]!, b[1]! - a[1]!];
        let len = Math.hypot(ab[0]!, ab[1]!), dTail = dtl;
        if (len > p.maxLengthPx) { const s = p.maxLengthPx / len; b = [a[0]! + ab[0]! * s, a[1]! + ab[1]! * s]; dTail = dh + (dtl - dh) * s; ab = [b[0]! - a[0]!, b[1]! - a[1]!]; len = p.maxLengthPx; }
        if ((Math.max(a[0]!, b[0]!) < -4 && Math.max(a[1]!, b[1]!) < -4) || Math.min(a[0]!, b[0]!) > N + 4 || Math.min(a[1]!, b[1]!) > N + 4) continue;
        drawn++;
        const w0 = p.opacity * fade;
        const xMajor = Math.abs(ab[0]!) >= Math.abs(ab[1]!);
        const dir = len > 1e-6 ? [ab[0]! / len, ab[1]! / len] : [0, 1];
        const nrm = [-dir[1]!, dir[0]!];
        const a0 = xMajor ? a[0]! : a[1]!, a1 = xMajor ? b[0]! : b[1]!;
        const m0 = Math.floor(Math.min(a0, a1)), m1 = Math.floor(Math.max(a0, a1));
        const r = Math.ceil(half) + 1;
        const span = xMajor ? ab[0]! : ab[1]!;
        for (let m = m0; m <= m1; m++) {
            const t = Math.abs(span) > 1e-6 ? sat((m + 0.5 - a0) / span) : 0;
            const c = [a[0]! + ab[0]! * t, a[1]! + ab[1]! * t];
            const minorC = Math.floor(xMajor ? c[1]! : c[0]!);
            for (let n = minorC - r; n <= minorC + r; n++) {
                const qx = xMajor ? m : n, qy = xMajor ? n : m;
                const pcx = qx + 0.5 - a[0]!, pcy = qy + 0.5 - a[1]!;
                const tt = len > 1e-6 ? sat((pcx * dir[0]! + pcy * dir[1]!) / len) : 0;
                const dist = Math.abs(pcx * nrm[0]! + pcy * nrm[1]!);
                const along = pcx * dir[0]! + pcy * dir[1]!;
                const cov = sat(half + 0.5 - dist) * sat(1 + Math.min(along, len - along));
                const wgt = w0 * cov * (0.35 + 0.65 * (1 - tt));
                if (qx < 0 || qy < 0 || qx >= N || qy >= N || wgt <= 0) continue;
                const d = dh + (dTail - dh) * tt;
                if (d >= sceneD(qx, qy)) continue;
                const k = qy * N + qx;
                for (let ch = 0; ch < 3; ch++) acc[k * 4 + ch]! += Math.floor(p.colour[ch]! * wgt * p.intensity * 4096 + 0.5);
                acc[k * 4 + 3]! += Math.floor(wgt * 4096 + 0.5);
                depth[k] = Math.min(depth[k]!, f32(d));
            }
        }
    }
    const rgba = new Float32Array(N * N * 4);
    for (let k = 0; k < N * N; k++) {
        for (let ch = 0; ch < 3; ch++) rgba[k * 4 + ch] = acc[k * 4 + ch]! / 4096;
        rgba[k * 4 + 3] = Math.min(acc[k * 4 + 3]! / 4096, 1);
    }
    return { rgba, depth, drawn };
}

const kRain: RainParams = { count: 600, seed: 5, box: 6, speed: 8, speedJitter: 0.3, wind: [1.5, 0, -0.5], exposure: 0.03, width: 1.5, maxLengthPx: 40, colour: [0.7, 0.8, 1.0], intensity: 1.2, opacity: 0.5, near: 0.2, time: 0.7 };

function rainGraph(device: Device, scene: Scene, props: Record<string, unknown>, outputs: string[], dc = false): RenderGraph {
    const passes: PassDecl[] = [["RainLayer", "R", props]];
    const edges: [string, string][] = [["G.posW", "R.posW"]];
    if (dc) {
        passes.unshift(["SkyVisibility", "Sky", { brdf: "LambertGGX" }], ["DeferredLighting", "L", { brdf: "LambertGGX", shadowMode: "None" }]);
        passes.push(["DepthComposite", "D", { alphaMode: "premultiplied" }]);
        edges.push(["G.vbuffer", "Sky.vbuffer"], ["G.viewW", "Sky.viewW"], ["Sky.skyIndirect", "L.skyIndirect"], ["G.vbuffer", "L.vbuffer"], ["G.viewW", "L.viewW"], ["L.color", "D.src"], ["G.posW", "D.posW"], ["R.color", "D.layer"], ["R.depth", "D.layerDepth"]);
    }
    return buildGraph(device, scene, passes, edges, outputs, kSize, kSize);
}

gpuTest("RainLayer.cpuParity", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    setPose(scene, kPoseA);
    const g = rainGraph(device, scene, kRain, ["R.color", "R.depth"]);
    g.execute(device.renderContext);
    const col = await read(device, g.getOutput("R.color")!), dep = await read(device, g.getOutput("R.depth")!), pos = await read(device, g.getOutput("G.posW")!);
    const ref = rainCpu(scene, kRain, pos);
    let off = 0, lit = 0, maxErr = 0, depthOff = 0, occl = 0;
    for (let k = 0; k < kSize * kSize; k++) {
        let e = 0;
        for (let c = 0; c < 4; c++) e = Math.max(e, Math.abs(col[k * 4 + c]! - ref.rgba[k * 4 + c]!));
        if (col[k * 4 + 3]! > 0 || ref.rgba[k * 4 + 3]! > 0) lit++;
        if (e > 2e-3) off++;
        else maxErr = Math.max(maxErr, e);
        const gd = dep[k * 4]!, rd = ref.depth[k]!;
        if ((gd === kFar) !== (rd === kFar) || (gd !== kFar && Math.abs(gd - rd) > 1e-4 * Math.max(1, rd))) depthOff++;
        if (col[k * 4 + 3]! > 0 && pos[k * 4 + 3] !== 0) {
            const cam = scene.camera.getPosition(), t = scene.camera.getTarget();
            const f = [t.x - cam.x, t.y - cam.y, t.z - cam.z], fl = Math.hypot(f[0]!, f[1]!, f[2]!);
            const sd = ((pos[k * 4]! - cam.x) * f[0]! + (pos[k * 4 + 1]! - cam.y) * f[1]! + (pos[k * 4 + 2]! - cam.z) * f[2]!) / fl;
            if (gd > sd * (1 + 1e-5)) occl++;
        }
    }
    log(`RainLayer parity: drops drawn ${ref.drawn}/${kRain.count}, layer px ${lit}, off-ref (> 2e-3) ${off}, max err of the rest ${maxErr.toExponential(2)}, depth mismatches ${depthOff}, streak px behind the scene ${occl}`);
    expectEq(ref.drawn > 100 && lit > 1000, true, "enough streaks on screen");
    expectEq(off <= Math.ceil(0.005 * lit), true, "<= 0.5 % of the layer pixels off the CPU splat");
    expectEq(depthOff <= Math.ceil(0.005 * lit), true, "nearest-streak depth matches");
    expectEq(occl, 0, "no streak pixel behind the scene surface");
});

gpuTest("RainLayer.statelessTimeDrivenAndIdentity", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    setPose(scene, kPoseA);
    const outs = ["R.color", "R.depth"];
    const g = rainGraph(device, scene, kRain, outs);
    const frames: Float32Array[] = [];
    for (let f = 0; f < 3; f++) { g.execute(device.renderContext); frames.push(await read(device, g.getOutput("R.color")!)); }
    const g2 = rainGraph(device, scene, kRain, outs);
    g2.execute(device.renderContext);
    const fresh = await read(device, g2.getOutput("R.color")!);
    const g3 = rainGraph(device, scene, { ...kRain, time: kRain.time + 0.05 }, outs);
    g3.execute(device.renderContext);
    const later = await read(device, g3.getOutput("R.color")!);
    const same = bitwiseEqual(frames[0]!, frames[2]!) && bitwiseEqual(frames[0]!, fresh);
    const moved = !bitwiseEqual(frames[0]!, later);
    // identity through DepthComposite
    const id: boolean[] = [];
    for (const props of [{ ...kRain, opacity: 0 }, { ...kRain, count: 0 }]) {
        const gi = rainGraph(device, scene, props, ["D.dst", "L.color", "R.color"], true);
        gi.execute(device.renderContext);
        const d = await read(device, gi.getOutput("D.dst")!), l = await read(device, gi.getOutput("L.color")!), r = await read(device, gi.getOutput("R.color")!);
        id.push(bitwiseEqual(d, l) && r.every((v) => v === 0));
    }
    log(`RainLayer: same time on 3 frames + fresh graph bitwise ${same}; time + 0.05 s differs ${moved}; opacity 0 / count 0 -> empty layer, DepthComposite identity ${id.join(", ")}`);
    expectEq(same, true, "stateless: same time = same layer");
    expectEq(moved, true, "the rain moves with time");
    expectEq(id.every((x) => x), true, "empty layer = identity");
});

// ------------------------------------------------------------------------------------------------ rainy-night chain

function rainyNight(device: Device, scene: Scene, ssrTemporal: boolean, outputs: string[]): RenderGraph {
    const passes: PassDecl[] = [
        ["SkyVisibility", "Sky", { brdf: "LambertGGX" }],
        ["SurfaceWetness", "W", kWet],
        ["DeferredLighting", "L", { brdf: "LambertGGX", shadowMode: "None" }],
        ["HiZBuild", "Z", {}],
        ["SSR", "S", { maxRoughness: 0.95, temporal: ssrTemporal }],
        ["RainLayer", "R", { ...kRain, count: 2000 }],
        ["DepthComposite", "D", { alphaMode: "premultiplied" }],
    ];
    const edges: [string, string][] = [
        ...kWetEdges, ["G.depth", "Z.depth"],
        ["L.color", "S.color"], ["G.depth", "S.depth"], ["W.wetNormal", "S.normW"], ["G.specRough", "S.specRough"], ["Z.hiz", "S.hiz"], ["G.mvec", "S.mvec"],
        ["G.posW", "R.posW"], ["S.dst", "D.src"], ["G.posW", "D.posW"], ["R.color", "D.layer"], ["R.depth", "D.layerDepth"],
    ];
    return buildGraph(device, scene, passes, edges, outputs, kSize, kSize);
}

gpuTest("RainyNight.coldVsConsecutive", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const outs = ["D.dst", "S.reflection", "W.wetnessMap"];
    const res = await coldVsConsecutive(device, scene, () => rainyNight(device, scene, true, outs), outs, ["camera-reset", "prime", "explicit", "none"]);
    for (const r of res) log(`RainyNight (wetness + SSR temporal + rain) cold vs consecutive [${r.method}]: X frames bitwise equal ${r.equalFrames}/${r.frames} (cold drift ${r.coldDrift})`);
    // A88: a failing cut names the outputs that differ (D.dst / S.reflection / W.wetness), so a rare failure is diagnosable.
    for (const r of res) if (r.method !== "none") for (const line of r.detail) log(`RainyNight [${r.method}] differs: ${line}`);
    for (const r of res.filter((r) => r.method !== "none")) expectEq(r.equalFrames, r.frames, `cold = consecutive after ${r.method}`);
    expectEq(res.find((r) => r.method === "none")!.differs.some((d) => d), true, "without a cut SSR's history changes X (control)");
    const off = await coldVsConsecutive(device, scene, () => rainyNight(device, scene, false, outs), outs, ["none"]);
    log(`RainyNight, SSR temporal off, no cut: X frames bitwise equal ${off[0]!.equalFrames}/${off[0]!.frames}`);
    expectEq(off[0]!.equalFrames, off[0]!.frames, "temporal off: the chain keeps no state");
});

// ---------------------------------------------------------------------------------------------- RainLayer sky occlusion

/** Up-ray (+y) from x hits the test scene: floor quad (y = 0, |x|,|z| <= 6) or one of the boxes (origin below its top). */
function roofed(x: number[]): boolean {
    const under = (lo: number[], hi: number[]) => x[0]! >= lo[0]! && x[0]! <= hi[0]! && x[2]! >= lo[2]! && x[2]! <= hi[2]! && x[1]! < hi[1]!;
    return under([-6, 0, -6], [6, 0, 6]) || under(kBoxA[0], kBoxA[1]) || under(kBoxB[0], kBoxB[1]);
}

/** Camera below the floor plane near its edge (z = 6), looking along +z: the floor is a roof over the near drops. */
const kPoseUnder = { pos: [1.0, -1.0, 3.0] as [number, number, number], target: [1.0, -0.6, 9.0] as [number, number, number] };
/** Larger box and more drops for the under-the-roof pose: roofed drops at z < 6, open-sky drops at z > 6. */
const kRainUnder: RainParams = { ...kRain, box: 10, count: 3000 };

function fnv(a: Float32Array): string {
    const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    let h = 0x811c9dc5;
    for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i]!, 16777619) >>> 0;
    return h.toString(16).padStart(8, "0");
}

gpuTest("RainLayer.skyOcclusion", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);
    const outs = ["R.color", "R.depth"];
    const render = async (props: Record<string, unknown>) => {
        const g = rainGraph(device, scene, props, outs);
        g.execute(device.renderContext);
        return { col: await read(device, g.getOutput("R.color")!), dep: await read(device, g.getOutput("R.depth")!), pos: await read(device, g.getOutput("G.posW")!) };
    };
    // (a) default hashes (compare with the pass before the option existed) and explicit "None" = default
    const hashes: string[] = [];
    let explicitNone = true;
    for (const [name, pose] of [["A", kPoseA], ["under", kPoseUnder]] as const) {
        setPose(scene, pose);
        // Default before and after the explicit render: equal to either (see coldVsConsecutive on drivers that re-optimise
        // a pipeline after creation).
        const d = await render(kRain), n = await render({ ...kRain, skyOcclusion: "None" }), d2 = await render(kRain);
        hashes.push(`${name}: color=${fnv(d.col)} depth=${fnv(d.dep)}`);
        const eq = (a: typeof d, b: typeof d) => bitwiseEqual(a.col, b.col) && bitwiseEqual(a.dep, b.dep);
        explicitNone &&= eq(n, d) || eq(n, d2);
    }
    log(`defaultHash RainLayer ${hashes.join(" ")}`);
    // (b) both poses: RayTraced vs the CPU splat without roofed drops, and vs None
    let ok = explicitNone;
    const lines: string[] = [];
    for (const [name, pose, p] of [["above", kPoseA, kRain], ["under", kPoseUnder, kRainUnder]] as const) {
        setPose(scene, pose);
        // None before and after RayTraced: an open-sky pixel must equal one of them bit for bit (the splat program is the
        // same in both modes; the two None renders only differ if the driver re-optimised it in between).
        const un = await render(p), ur = await render({ ...p, skyOcclusion: "RayTraced" }), un2 = await render(p);
        const all = rainCpu(scene, p, un.pos), open = rainCpu(scene, p, un.pos, roofed);
        let off = 0, lit = 0, depthOff = 0, maxErr = 0, roofPx = 0, roofLeft = 0, openPx = 0, openChanged = 0;
        for (let k = 0; k < kSize * kSize; k++) {
            let e = 0;
            for (let c = 0; c < 4; c++) e = Math.max(e, Math.abs(ur.col[k * 4 + c]! - open.rgba[k * 4 + c]!));
            if (ur.col[k * 4 + 3]! > 0 || open.rgba[k * 4 + 3]! > 0) lit++;
            if (e > 2e-3) off++;
            else maxErr = Math.max(maxErr, e);
            const gd = ur.dep[k * 4]!, rd = open.depth[k]!;
            if ((gd === kFar) !== (rd === kFar) || (gd !== kFar && Math.abs(gd - rd) > 1e-4 * Math.max(1, rd))) depthOff++;
            const allA = all.rgba[k * 4 + 3]!, openA = open.rgba[k * 4 + 3]!;
            if (allA > 0 && openA === 0) { roofPx++; if (ur.col[k * 4 + 3]! !== 0) roofLeft++; }
            let sameRef = all.depth[k] === open.depth[k];
            for (let c = 0; c < 4; c++) sameRef &&= all.rgba[k * 4 + c] === open.rgba[k * 4 + c];
            if (openA > 0 && sameRef) {
                openPx++;
                const sameAs = (v: typeof un) => {
                    let same = ur.dep[k * 4] === v.dep[k * 4];
                    for (let c = 0; c < 4; c++) same &&= ur.col[k * 4 + c] === v.col[k * 4 + c];
                    return same;
                };
                if (!sameAs(un) && !sameAs(un2)) openChanged++;
            }
        }
        lines.push(`${name}: drops drawn ${all.drawn} -> ${open.drawn} (CPU), layer px ${lit}, off-ref (> 2e-3) ${off}, max err ${maxErr.toExponential(2)}, depth mismatches ${depthOff}; roof-only px ${roofPx} (still lit ${roofLeft}); open-sky px ${openPx} (changed vs None ${openChanged})`);
        ok &&= off <= Math.ceil(0.005 * lit) && depthOff <= Math.ceil(0.005 * lit) && openPx > 200 && openChanged === 0 && roofLeft <= Math.ceil(0.005 * roofPx);
        if (name === "under") ok &&= all.drawn - open.drawn > 50 && open.drawn > 50 && roofPx > 200;
    }
    log(`RainLayer sky occlusion: explicit None = default ${explicitNone}; ${lines.join("; ")}`);
    expectEq(ok, true, "roofed drops vanish (CPU parity), open-sky streaks unchanged bit for bit, explicit None = default");
});

gpuTest("RainOcclusionMap.occludesRainLayerRipplesAndWetness", async ({ device }) => {
    const scene = makeScene(device, kSky);
    await warmUp(device, scene);

    // 1. RainLayer with skyOcclusion: "OcclusionMap" under kPoseUnder (floor y=0 roofs z < 6, open sky z > 6):
    //    must agree with skyOcclusion: "RayTraced" on >= 98% of pixels and hide roofed drops while drawing open-sky drops.
    setPose(scene, kPoseUnder);
    const gRT = rainGraph(device, scene, { ...kRainUnder, skyOcclusion: "RayTraced" }, ["R.color"]);
    gRT.execute(device.renderContext);
    const colRT = await read(device, gRT.getOutput("R.color")!);

    const gOM = buildGraph(
        device,
        scene,
        [
            ["RainOcclusionMap", "Occ", { box: 24, resolution: 512 }],
            ["RainLayer", "R", { ...kRainUnder, skyOcclusion: "OcclusionMap" }],
        ],
        [
            ["G.posW", "R.posW"],
            ["Occ.occlusionDepth", "R.rainOcclusionDepth"],
            ["Occ.occlusionMatrix", "R.rainOcclusionMatrix"],
        ],
        ["R.color"],
        kSize,
        kSize,
    );
    gOM.execute(device.renderContext);
    const colOM = await read(device, gOM.getOutput("R.color")!);

    let agreeRain = 0, litOM = 0;
    for (let k = 0; k < kSize * kSize; k++) {
        let e = 0;
        for (let c = 0; c < 4; c++) e = Math.max(e, Math.abs(colOM[k * 4 + c]! - colRT[k * 4 + c]!));
        if (e <= 2e-3) agreeRain++;
        if (colOM[k * 4 + 3]! > 0) litOM++;
    }
    const agreeFrac = agreeRain / (kSize * kSize);
    log(`RainOcclusionMap -> RainLayer: agree with RayTraced ${(agreeFrac * 100).toFixed(2)}% (${agreeRain}/${kSize * kSize}), lit open-sky px ${litOM}`);
    expectEq(agreeFrac >= 0.98, true, `RainLayer OcclusionMap agrees with RayTraced >= 98% (got ${(agreeFrac * 100).toFixed(2)}%)`);
    expectEq(litOM > 200, true, "RainLayer OcclusionMap still draws open-sky streaks");

    // 2. SurfaceWetness with skyOcclusion: "OcclusionMap" at kPoseA: agrees with RayTraced on >= 98% of pixels.
    setPose(scene, kPoseA);
    const gWetRT = buildGraph(
        device,
        scene,
        [["SurfaceWetness", "W", { ...kWet, skyOcclusion: "RayTraced" }]],
        [["G.vbuffer", "W.vbuffer"], ["G.viewW", "W.viewW"]],
        ["W.wetnessMap"],
        kSize,
        kSize,
    );
    gWetRT.execute(device.renderContext);
    const wetRT = await read(device, gWetRT.getOutput("W.wetnessMap")!);

    const gWetOM = buildGraph(
        device,
        scene,
        [
            ["RainOcclusionMap", "Occ", { box: 24, resolution: 512 }],
            ["SurfaceWetness", "W", { ...kWet, skyOcclusion: "OcclusionMap" }],
        ],
        [
            ["G.vbuffer", "W.vbuffer"],
            ["G.viewW", "W.viewW"],
            ["Occ.occlusionDepth", "W.rainOcclusionDepth"],
            ["Occ.occlusionMatrix", "W.rainOcclusionMatrix"],
        ],
        ["W.wetnessMap"],
        kSize,
        kSize,
    );
    gWetOM.execute(device.renderContext);
    const wetOM = await read(device, gWetOM.getOutput("W.wetnessMap")!);
    let agreeWet = 0;
    for (let k = 0; k < kSize * kSize; k++) {
        if (Math.abs(wetOM[k * 4]! - wetRT[k * 4]!) <= 1e-2) agreeWet++;
    }
    const wetFrac = agreeWet / (kSize * kSize);
    log(`RainOcclusionMap -> SurfaceWetness: agree with RayTraced ${(wetFrac * 100).toFixed(2)}%`);
    expectEq(wetFrac >= 0.98, true, `SurfaceWetness OcclusionMap agrees with RayTraced >= 98%`);

    // 3. Ripples with skyOcclusion: "OcclusionMap": drops on a water plane at y = -1 underneath the y = 0 floor
    //    must be occluded (zero wave height), whereas drops on y = 0 open sky produce non-zero ripples.
    const runRipples = async (levelY: number, occ: boolean) => {
        const passes: PassDecl[] = [
            ...(occ ? [["RainOcclusionMap", "Occ", { box: 24, resolution: 512 }] as PassDecl] : []),
            ["Ripples", "Rip", {
                centre: [0, levelY, 0], size: 8, resolution: 64, dropsPerStep: 8, substeps: 2, seed: 7,
                skyOcclusion: occ ? "OcclusionMap" : "None",
            }],
        ];
        const edges: [string, string][] = [
            ["G.posW", "Rip.posW"], ["G.normW", "Rip.normW"],
            ...(occ ? [["Occ.occlusionDepth", "Rip.rainOcclusionDepth"] as [string, string], ["Occ.occlusionMatrix", "Rip.rainOcclusionMatrix"] as [string, string]] : []),
        ];
        const g = buildGraph(device, scene, passes, edges, ["Rip.normWOut"], kSize, kSize);
        for (let f = 0; f < 4; f++) g.execute(device.renderContext);
        const ripPass = g.getPasses().find((p) => p.name === "Rip")!.pass as unknown as { fieldTexture: unknown };
        const field = await read(device, ripPass.fieldTexture as never);
        let maxAbsH = 0;
        for (let i = 0; i < field.length; i += 4) maxAbsH = Math.max(maxAbsH, Math.abs(field[i]!));
        return maxAbsH;
    };
    const hRoofedNone = await runRipples(-1, false);
    const hRoofedOcc = await runRipples(-1, true);
    const hOpenOcc = await runRipples(0, true);
    log(`RainOcclusionMap -> Ripples: roofed(None)=${hRoofedNone.toExponential(2)}, roofed(OccMap)=${hRoofedOcc.toExponential(2)}, open(OccMap)=${hOpenOcc.toExponential(2)}`);
    expectEq(hRoofedNone > 1e-4, true, "roofed plane ripples without occlusion (control)");
    expectEq(hRoofedOcc, 0, "roofed plane has zero rain ripples under OcclusionMap");
    expectEq(hOpenOcc > 1e-4, true, "open-sky plane still ripples under OcclusionMap");

    // 4. R6/R7 compile() validation: skyOcclusion: "OcclusionMap" without connected edges must throw on all 3 passes.
    for (const [passType, props] of [
        ["RainLayer", { skyOcclusion: "OcclusionMap" }],
        ["Ripples", { skyOcclusion: "OcclusionMap" }],
        ["SurfaceWetness", { skyOcclusion: "OcclusionMap" }],
    ] as const) {
        let threw = false;
        try {
            const gBad = buildGraph(
                device,
                scene,
                [[passType, "P", props as Record<string, unknown>]],
                passType === "RainLayer"
                    ? [["G.posW", "P.posW"]]
                    : passType === "Ripples"
                        ? [["G.posW", "P.posW"], ["G.normW", "P.normW"]]
                        : [["G.vbuffer", "P.vbuffer"]],
                [passType === "RainLayer" ? "P.color" : passType === "Ripples" ? "P.normWOut" : "P.wetnessMap"],
                kSize,
                kSize,
            );
            gBad.execute(device.renderContext);
        } catch {
            threw = true;
        }
        expectEq(threw, true, `${passType} compile() rejects OcclusionMap without rainOcclusionDepth/Matrix`);

        // Malformed-edge regression: wiring an RGBA32Float Texture2D (G.posW) to rainOcclusionDepth must be rejected.
        let threwFmt = false;
        try {
            const gWrongFmt = buildGraph(
                device,
                scene,
                [
                    ["RainOcclusionMap", "Occ", { box: 24, resolution: 256 }],
                    [passType, "P", props as Record<string, unknown>],
                ],
                [
                    ...(passType === "RainLayer"
                        ? [["G.posW", "P.posW"] as [string, string]]
                        : passType === "Ripples"
                            ? [["G.posW", "P.posW"] as [string, string], ["G.normW", "P.normW"] as [string, string]]
                            : [["G.vbuffer", "P.vbuffer"] as [string, string]]),
                    ["G.posW", "P.rainOcclusionDepth"],
                    ["Occ.occlusionMatrix", "P.rainOcclusionMatrix"],
                ],
                [passType === "RainLayer" ? "P.color" : passType === "Ripples" ? "P.normWOut" : "P.wetnessMap"],
                kSize,
                kSize,
            );
            gWrongFmt.execute(device.renderContext);
        } catch {
            threwFmt = true;
        }
        expectEq(threwFmt, true, `${passType} compile() rejects non-R32Float rainOcclusionDepth`);
    }

    // 5. Zero-length upAxis rejected before committing properties.
    const occPass = gOM.getPasses().find((p) => p.name === "Occ")!.pass;
    let threwZeroUp = false;
    try {
        occPass.setProperties(new Properties({ upAxis: [0, 0, 0] }));
    } catch {
        threwZeroUp = true;
    }
    expectEq(threwZeroUp, true, "RainOcclusionMap rejects zero-length upAxis");
    const preservedUp = occPass.getProperties().get("upAxis") as number[];
    expectEq(preservedUp[0] === 0 && preservedUp[1] === 1 && preservedUp[2] === 0, true, "RainOcclusionMap preserves previous upAxis after rejection");
});
