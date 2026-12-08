// A478 page test (vp node, headless Chromium + hardware WebGPU). Usage: node page-test.mjs URL OUTDIR COMMENTS_FILE
import { chromium } from "playwright";
import { readFileSync, writeFileSync } from "node:fs";
const [url, out, commentsFile] = process.argv.slice(2);
const log = []; const res = { url, steps: [] };
const step = (name, data) => { res.steps.push({ name, ...data }); console.log(name, JSON.stringify(data)); };
const browser = await chromium.launch({
    channel: "chromium", headless: true, ignoreDefaultArgs: ["--enable-features"],
    args: ["--enable-unsafe-webgpu", "--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface", "--disable-gpu-watchdog"],
});
const page = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
page.on("console", (m) => log.push(`[${m.type()}] ${m.text()}`.slice(0, 1000)));
page.on("pageerror", (e) => log.push(`[pageerror] ${e.message}`));
const V = (fn, arg) => page.evaluate(fn, arg);
const waitFrames = async (n) => page.waitForFunction((k) => window.__viewer.st.loading === 0 && window.__viewer.st.frames >= k, n, { timeout: 600000 });
try {
    const t0 = Date.now();
    await page.goto(url);
    await page.waitForFunction(() => window.__viewerReady === true, undefined, { timeout: 600000 });
    step("ready", { ms: Date.now() - t0, adapter: await V(() => navigator.gpu.requestAdapter().then((a) => a?.info?.vendor + " " + a?.info?.architecture)) });
    await V(() => { window.__viewer.st.maxFrames = 32; });   // fixed sample count: means comparable across runs
    await page.waitForFunction(() => window.__viewer.st.switches.length >= 1 || window.__viewer.st.errors.length, undefined, { timeout: 600000 });
    await waitFrames(32);
    const scenes = await V(() => window.__viewer.st.scenes.map((s) => s.id));
    step("scene1", { id: scenes[0], sw: await V(() => window.__viewer.st.switches.at(-1)), mean: await V(() => window.__viewer.readMean()), compile: await V(() => window.__viewer.compileStats()) });
    await page.screenshot({ path: `${out}/01-scene1.png` });
    const probe = async (name) => { const p = await V(() => window.__viewer.canvasProbe()); writeFileSync(`${out}/canvas-${name}.png`, Buffer.from(p.png.split(",")[1], "base64")); const o = await V(() => window.__viewer.presentProbe()); writeFileSync(`${out}/display-${name}.png`, Buffer.from(o.png.split(",")[1], "base64")); delete o.png; return { canvas: p.meanSrgb8, offscreen: o }; };
    step("canvas-probe-scene1", { meanSrgb8: await probe("scene1") });
    for (const [i, id] of scenes.slice(1).entries()) {
        await V((x) => window.__viewer.loadScene(x), id);
        await waitFrames(32);
        step(`switch-to-${id}`, { sw: await V(() => window.__viewer.st.switches.at(-1)), mean: await V(() => window.__viewer.readMean()), compile: await V(() => window.__viewer.compileStats()), anim: await V(() => window.__viewer.st.scene.hasAnimation()) });
        await page.screenshot({ path: `${out}/0${i + 2}-${id.slice(0, 40)}.png` });
    }
    res.wgsl = await V(() => window.__viewer.wgslDigest());
    res.cacheKeys = await V(() => [...window.__viewer.st.device.programManager.versionCache.keys()].map((k) => { const a = JSON.parse(k); return { mod: JSON.stringify(a[0]).slice(0, 120), ep: JSON.stringify(a[1]).slice(0, 80), defines: a[2] }; }));
    // back to scene 1: every program is cached now
    await V((x) => window.__viewer.loadScene(x), scenes[0]);
    await waitFrames(32);
    step("back-to-scene1", { sw: await V(() => window.__viewer.st.switches.at(-1)), mean: await V(() => window.__viewer.readMean()) });
    // camera switch on a scene with 2 views
    const multi = await V(() => window.__viewer.st.scenes.find((s) => s.views.length > 1)?.id);
    if (multi) {
        await V((x) => window.__viewer.loadScene(x), multi); await waitFrames(32);
        const m0 = await V(() => window.__viewer.readMean());
        await V(() => window.__viewer.selectView("v1")); await waitFrames(32);
        const m1 = await V(() => window.__viewer.readMean());
        step("camera-switch", { scene: multi, v0: m0, v1: m1, camSel: await V(() => document.getElementById("camSel").value), refSrc: await V(() => document.getElementById("refImg").src), refLoaded: await V(() => document.getElementById("refImg").naturalWidth) });
        await page.screenshot({ path: `${out}/09-camera-v1.png` });
        step("canvas-probe-v1", { meanSrgb8: await probe("v1") });
    }
    // animation play/pause where available
    const animId = await V(() => window.__viewer.st.scenes.find((s) => s.id.startsWith("littlest_tokyo"))?.id);
    if (animId) {
        await V((x) => window.__viewer.loadScene(x), animId); await waitFrames(32);
        const before = await V(() => window.__viewer.readMean());
        const boxShown = await V(() => !document.getElementById("animBox").hidden);
        await page.click("#play"); await page.waitForTimeout(3000);
        const label = await V(() => document.getElementById("play").textContent);
        await page.click("#play");
        await V(() => { window.__viewer.st.frames = 0; }); await waitFrames(32);
        step("anim", { id: animId, sw: await V(() => window.__viewer.st.switches.at(-1)), boxShown, labelWhilePlaying: label, t: await V(() => window.__viewer.st.t), before, after: await V(() => window.__viewer.readMean()), meanSrgb8: await probe("anim") });
        await page.screenshot({ path: `${out}/11-anim.png` });
    }
    // comment autosave + reviewed
    const cur = await V(() => window.__viewer.st.entry.id);
    await page.fill("#comment", "A478 test comment " + new Date().toISOString());
    await page.check("#reviewed");
    await page.waitForTimeout(2500);
    const onDisk = JSON.parse(readFileSync(commentsFile, "utf8"));
    step("comment-put", { id: cur, saveState: await V(() => document.getElementById("saveState").textContent), onDisk: onDisk[cur], optionLabel: await V((x) => [...document.getElementById("sceneSel").options].find((o) => o.value === x).textContent, cur), count: await V(() => document.getElementById("count").textContent) });
    await page.screenshot({ path: `${out}/10-comment.png` });
    res.errors = await V(() => window.__viewer.st.errors);
    res.ok = true;
} catch (e) {
    res.ok = false; res.error = String(e?.stack ?? e);
    try { await page.screenshot({ path: `${out}/99-fail.png` }); } catch { }
}
res.console = log.slice(-150);
writeFileSync(`${out}/page-test.json`, JSON.stringify(res, null, 1));
await browser.close();
process.exit(res.ok ? 0 : 1);
