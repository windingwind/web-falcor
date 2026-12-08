// A478 review-panel test (vp node, headless Chromium + WebGPU). Scene downloads are throttled so every check runs while a
// large scene is still loading. Usage: node rp-test.mjs URL OUTDIR COMMENTS_FILE
import { chromium } from "playwright";
import { readFileSync, writeFileSync } from "node:fs";
const [url, out, cf] = process.argv.slice(2);
const res = { steps: [], fails: [] }; const log = [];
const step = (n, d) => { res.steps.push({ n, ...d }); console.log(n, JSON.stringify(d)); };
const check = (n, ok, d) => { step(`${ok ? "PASS" : "FAIL"} ${n}`, d ?? {}); if (!ok) res.fails.push(n); };
const disk = () => { try { return JSON.parse(readFileSync(cf, "utf8")); } catch { return {}; } };
const browser = await chromium.launch({ channel: "chromium", headless: true, ignoreDefaultArgs: ["--enable-features"],
    args: ["--enable-unsafe-webgpu", "--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface", "--disable-gpu-watchdog"] });
const page = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
page.on("console", (m) => log.push(`[${m.type()}] ${m.text()}`.slice(0, 800)));
page.on("pageerror", (e) => log.push(`[pageerror] ${e.message}`));
const V = (fn, a) => page.evaluate(fn, a);
const DELAY = 20000;  // every .glb answers only after 20 s: a slow, large download
await page.route("**/*.glb", async (r) => { const resp = await r.fetch(); await new Promise((z) => setTimeout(z, DELAY)); await r.fulfill({ response: resp }); });
const RS = () => V(() => window.__viewer.reviewState());
const saveState = () => V(() => ({ text: document.getElementById("saveState").textContent, cls: document.getElementById("saveState").className, for: document.getElementById("reviewFor").textContent }));
try {
    const sc = JSON.parse(await (await fetch(new URL("data/scenes.json", url))).text()).scenes.map((s) => s.id);
    const big = sc.find((s) => s.startsWith("source_Downloads_modern")), s2 = sc.find((s) => s.startsWith("littlest_tokyo")), s3 = sc.find((s) => s.startsWith("hacienda"));
    await page.goto(`${url}#${encodeURIComponent(big)}`);
    await page.waitForFunction((b) => window.__viewer?.reviewState().selectedId === b, big, { timeout: 120000 });
    // 1) reviewed + comment on a scene that is still downloading
    await page.waitForFunction(() => !document.getElementById("reviewed").disabled);
    const r0 = await RS(); step("selected-big", { r0, loading: await V(() => window.__viewer.st.loading) });
    await page.click("#reviewed");
    await page.waitForTimeout(1500);
    check("reviewed-click-while-loading-saved", disk()[big]?.reviewed === true && (await RS()).loadedId !== big, { disk: disk()[big], rs: await RS(), ss: await saveState() });
    await page.fill("#comment", ""); await page.type("#comment", "rp-test A typed while loading", { delay: 30 });
    await page.waitForTimeout(1500);
    const ssA = await saveState();
    check("comment-while-loading-saved", disk()[big]?.comment === "rp-test A typed while loading" && /^saved/.test(ssA.text) && ssA.cls === "ok", { disk: disk()[big], ss: ssA, loadedId: (await RS()).loadedId });
    await page.screenshot({ path: `${out}/rp-1-saved-while-loading.png` });
    // 2) switch mid-load; type on s2 and switch to s3 before the debounce fires; tick reviewed on s3 at once
    await page.selectOption("#sceneSel", s2);
    await page.type("#comment", "rp-test B", { delay: 10 });
    await page.selectOption("#sceneSel", s3);   // within the 700 ms debounce
    await page.click("#reviewed");
    await page.waitForTimeout(2000);
    const d2 = disk();
    check("switch-mid-load-no-drop-no-misattribution", d2[s2]?.comment === "rp-test B" && !d2[s2]?.reviewed && d2[s3]?.reviewed === true && !d2[s3]?.comment && d2[big]?.comment === "rp-test A typed while loading", { s2: d2[s2], s3: d2[s3], big: d2[big], rs: await RS(), ss: await saveState() });
    // 3) failed save -> red state -> retry succeeds
    await page.route("**/api/comments", (r) => r.request().method() === "PUT" ? r.abort("connectionrefused") : r.continue());
    await page.type("#comment", "rp-test C", { delay: 10 });
    await page.waitForTimeout(1500);
    const ssF = await saveState();
    check("failed-save-shows-red", /NOT saved/.test(ssF.text) && ssF.cls === "warn" && !disk()[s3]?.comment, { ss: ssF });
    await page.screenshot({ path: `${out}/rp-2-not-saved.png` });
    await page.unroute("**/api/comments");
    await page.waitForFunction(() => /^saved/.test(document.getElementById("saveState").textContent), undefined, { timeout: 40000 });
    check("retry-after-failure-saved", disk()[s3]?.comment === "rp-test C" && disk()[s3]?.reviewed === true, { s3: disk()[s3], ss: await saveState() });
    // 4) the scene finally loaded is the selected one and renders; panel still bound to it
    await page.waitForFunction((x) => window.__viewer.st.entry?.id === x && window.__viewer.st.loading === 0 && window.__viewer.st.frames >= 8, s3, { timeout: 300000 });
    check("selected-scene-loaded-after-switches", (await RS()).loadedId === s3, { rs: await RS(), switches: await V(() => window.__viewer.st.switches.map((s) => s.id)), errors: await V(() => window.__viewer.st.errors) });
    // 5) reload: on-disk state comes back for each scene
    await page.unroute("**/*.glb");
    await page.goto(`${url}?reload=1#${encodeURIComponent(s2)}`);  // a new query forces a real reload (hash-only goto would not)
    await page.waitForFunction((b) => window.__viewer?.reviewState().selectedId === b && !document.getElementById("comment").disabled, s2, { timeout: 120000 });
    check("reload-shows-saved-comment", (await V(() => document.getElementById("comment").value)) === "rp-test B", { ss: await saveState() });
    await page.screenshot({ path: `${out}/rp-3-reload.png` });
    step("final-disk", { disk: disk() });
} catch (e) { res.fails.push(`exception ${e}`); console.log("EXC", String(e)); }
res.log = log.slice(-60);
writeFileSync(`${out}/rp-test.json`, JSON.stringify(res, null, 1));
console.log(res.fails.length ? `RESULT FAIL ${res.fails.join("; ")}` : "RESULT PASS");
await browser.close();
process.exit(res.fails.length ? 1 : 0);
