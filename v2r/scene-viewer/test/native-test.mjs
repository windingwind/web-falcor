// A478 native-import test (vp node, headless Chromium + WebGPU): each converted GLB and its original source loaded natively.
// Usage: node native-test.mjs URL OUTDIR
import { chromium } from "playwright";
import { writeFileSync } from "node:fs";
const [url, out, BASE_COMMIT = "?"] = process.argv.slice(2);
const res = []; const log = [];
const browser = await chromium.launch({ channel: "chromium", headless: true, ignoreDefaultArgs: ["--enable-features"],
    args: ["--enable-unsafe-webgpu", "--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface", "--disable-gpu-watchdog", "--js-flags=--max-old-space-size=16384"] });
const page = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
page.on("console", (m) => log.push(`[${m.type()}] ${m.text()}`.slice(0, 600)));
page.on("pageerror", (e) => log.push(`[pageerror] ${e.message}`.slice(0, 600)));
const V = (fn, a) => page.evaluate(fn, a);
await page.goto(url);
await page.waitForFunction(() => window.__viewerReady === true, undefined, { timeout: 600000 });
await V(() => { window.__viewer.st.maxFrames = 16; });
const ids = await V(() => window.__viewer.st.scenes.map((s) => s.id));
for (const [k, id] of ids.entries()) {
    const e0 = await V(() => window.__viewer.st.errors.length);
    const c0 = await V(() => window.__viewer.compileStats());
    const t0 = Date.now(); let status = "ok";
    void V((x) => window.__viewer.loadScene(x), id);
    try {
        await page.waitForFunction(([x, n]) => { const s = window.__viewer.st; return (s.entry?.id === x && s.loading === 0 && s.frames >= 16) || s.errors.length > n || (s.loading === 0 && /failed/.test(document.getElementById("loadNote").textContent)); }, [id, e0], { timeout: 900000, polling: 1000 });
    } catch { status = "timeout"; }
    const info = await V(([x, n]) => {
        const s = window.__viewer.st; const sc = s.entry?.id === x ? s.scene : null; let stats = null;
        if (sc) { const g = sc.getSceneStats(); stats = { meshes: g.meshCount, instances: g.meshInstanceCount, uniqueTris: g.uniqueTriangleCount, instancedTris: g.instancedTriangleCount, materials: sc.getMaterialCount(), lights: sc.getLightCount(), emissiveTris: g.triangleCount, textures: g.materials?.textureCount ?? null, cameras: sc.getCameras().length, envMap: !!sc.getEnvMap?.() }; }
        return { loaded: !!sc, stats, sw: s.switches.at(-1)?.id === x ? s.switches.at(-1) : null, errors: s.errors.slice(n).map((t) => t.slice(0, 500)), note: document.getElementById("loadNote").textContent.slice(0, 400) };
    }, [id, e0]);
    if (info.loaded) { await page.waitForTimeout(500); await page.screenshot({ path: `${out}/${String(k).padStart(2, "0")}-${id.slice(0, 60)}.png`, clip: { x: 0, y: 0, width: 1500, height: 1000 } }); }
    const c1 = await V(() => window.__viewer.compileStats());
    info.compile = { seconds: c1 && c0 ? +(c1.compileSec - c0.compileSec).toFixed(1) : null, newPrograms: c1 && c0 ? c1.compiled - c0.compiled : null, deviceLost: log.some((l) => /device lost|DEVICE_LOST|Device was lost/i.test(l)) };
    info.base = BASE_COMMIT;
    if (!info.loaded && status === "ok") status = "failed";
    res.push({ id, status, seconds: Math.round((Date.now() - t0) / 1000), ...info });
    console.log(JSON.stringify(res.at(-1)).slice(0, 900));
    writeFileSync(`${out}/native-test.json`, JSON.stringify({ res, log: log.slice(-200) }, null, 1));
    // Conductor: main's PathTracer compile regression -> abort on this base, rerun on b35742d2.
    if (process.env.ABORT_SLOW && (info.compile.deviceLost || (info.compile.seconds ?? 0) > 60)) { console.log(`ABORT_SLOW_COMPILE ${JSON.stringify(info.compile)}`); await browser.close(); process.exit(3); }
}
await browser.close();
