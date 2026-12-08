#!/usr/bin/env node
/**
 * V2R unified driver (INT 2026-11-13): driver/driver.mjs + driver_temporal's /reload (fresh page, for the slang-wasm 2 GB heap).
 * V2R spike driver: Vite (127.0.0.1 only) + headless Chromium (hardware WebGPU via Vulkan) + a tiny JSON API on
 * 127.0.0.1 so a Python/Node agent can submit graphs and pass code and get images, timings and logs back.
 *   node v2r/driver.mjs --api-port 8765        (run from the web-falcor checkout root)
 * API (POST, JSON body):
 *   /call  {fn, args}           -> window.V2R[fn](...args)       (init, loadScene, setCamera, setInputs, run, passes)
 *   /pass  {name, ts, slang}    -> writes v2r/agent/<name>_<n>/{name}.ts + .cs.slang, imports it (plugin)
 *   /reload                     -> fresh page (new device; empties the slang-wasm heap); call init again
 *   /quit
 * Writes its PID to v2r/driver.pid. No external ports: every listener binds 127.0.0.1.
 */
import { createServer as createVite } from "vite";
import { chromium } from "playwright";
import { createServer } from "node:http";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { existsSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const arg = (n, d) => { const i = process.argv.indexOf(n); return i >= 0 ? process.argv[i + 1] : d; };
const apiPort = Number(arg("--api-port", "8765"));
writeFileSync(resolve(repoRoot, arg("--pid-file", "v2r/driver.pid")), String(process.pid));

const { dirListing } = await import(resolve(repoRoot, "scripts/vite-plugin-dir-listing.mjs"));
const media = resolve(repoRoot, "Falcor/media");
const vite = await createVite({
    root: repoRoot,
    server: { port: 0, host: "127.0.0.1", hmr: false, watch: null, fs: { strict: false } },
    resolve: { alias: {
        "@web-falcor/falcor": resolve(repoRoot, "packages/falcor/src/index.ts"),
        "@web-falcor/render-passes": resolve(repoRoot, "packages/render-passes/src/index.ts"),
    } },
    logLevel: "warn",
    plugins: [dirListing({ root: repoRoot, allow: existsSync(media) ? [realpathSync(media)] : [] })],
});
await vite.listen();
const port = vite.httpServer.address().port;

const browser = await chromium.launch({
    channel: "chromium", headless: true, ignoreDefaultArgs: ["--enable-features"],
    args: ["--enable-unsafe-webgpu", "--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan", "--disable-vulkan-surface",
        "--disable-gpu-watchdog", "--disable-gpu-process-crash-limit"],
});
const page = await browser.newPage();
const consoleLines = [];
page.on("console", (m) => { consoleLines.push(`[${m.type()}] ${m.text()}`.slice(0, 2000)); if (consoleLines.length > 500) consoleLines.shift(); });
page.on("pageerror", (e) => consoleLines.push(`[pageerror] ${e.message}`));
const openPage = async () => {
    await page.goto(`http://127.0.0.1:${port}/v2r/index.html`);
    await page.waitForFunction(() => window.V2R_READY === true, undefined, { timeout: 300000 });
};
await openPage();

let n = 0;
const shutdown = async () => { await browser.close().catch(() => {}); await vite.close().catch(() => {}); process.exit(0); };
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);

createServer(async (req, res) => {
    let body = "";
    for await (const c of req) body += c;
    const send = (code, obj) => { res.writeHead(code, { "content-type": "application/json" }).end(JSON.stringify(obj)); };
    try {
        const q = body ? JSON.parse(body) : {};
        const t0 = performance.now();
        consoleLines.length = 0;
        if (req.url === "/call") {
            const out = await page.evaluate(([fn, args]) => window.V2R[fn](...args), [q.fn, q.args ?? []]);
            return send(200, { out, wallMs: performance.now() - t0, console: consoleLines.slice(-80) });
        }
        if (req.url === "/pass") {
            const dir = `v2r/agent/${q.name}_${n++}`;
            mkdirSync(resolve(repoRoot, dir), { recursive: true });
            writeFileSync(resolve(repoRoot, dir, `${q.name}.cs.slang`), q.slang);
            writeFileSync(resolve(repoRoot, dir, `${q.name}.ts`), q.ts);
            const out = await page.evaluate((u) => window.V2R.loadPass(u).catch((e) => ({ error: String(e?.stack ?? e) })), `/${dir}/${q.name}.ts`);
            return send(200, { out, dir, wallMs: performance.now() - t0, console: consoleLines.slice(-80) });
        }
        if (req.url === "/project/run") {
            const projectDir = resolve(q.projectDir);
            const toFsUrl = (absPath) => `/@fs${absPath.startsWith("/") ? "" : "/"}${absPath.replace(/\\/g, "/")}`;
            const payload = {
                sceneUrl: toFsUrl(resolve(projectDir, q.scene)),
                graphUrl: toFsUrl(resolve(projectDir, q.graph ?? "graph.ts")),
                passUrls: (q.passes ?? []).map((p) => toFsUrl(resolve(projectDir, p))),
                width: q.width,
                height: q.height,
                frameIndex: q.frameIndex ?? 0,
                frameRate: q.frameRate ?? 24,
                outputs: q.outputs ?? [],
                inspect: q.inspect ?? [],
                listPorts: q.listPorts === true,
                ...(q.view !== undefined ? { view: q.view } : {}),
                ...(q.accumulate !== undefined ? { accumulate: q.accumulate } : {}),
                ...(q.sequence !== undefined ? { sequence: q.sequence } : {}),
            };
            const out = await page.evaluate((p) => window.V2R.runProject(p), payload);
            return send(200, { out, wallMs: performance.now() - t0, console: consoleLines.slice(-80) });
        }
        if (req.url === "/reload") { await openPage(); return send(200, { reloaded: true, wallMs: performance.now() - t0 }); }
        if (req.url === "/quit") { send(200, { bye: true }); return shutdown(); }
        send(404, { error: "unknown" });
    } catch (e) {
        send(500, { error: String(e?.stack ?? e), console: consoleLines.slice(-80) });
    }
}).listen(apiPort, "127.0.0.1", () => console.log(`V2R driver ready: api http://127.0.0.1:${apiPort} pid ${process.pid}`));
