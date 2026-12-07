#!/usr/bin/env node
/**
 * A211 phase 4: regenerate the BSDF energy tables from their definitions (scripts/bsdf-lut/gen.mjs) and compare them with the
 * shipped data in packages/falcor/src/Scene/Material/BsdfLutTables.ts. It never rewrites the shipped file.
 *
 *   node scripts/gen-bsdf-lut.mjs [--table ggxE|ggxEavg|genSchlickIorS|genSchlickS|all] [--samples N] [--stride K] [--threads T] [--out file.json]
 *
 * --stride K regenerates every K-th cell only (the CPU test uses a sparse subset). Prints max and mean absolute difference per
 * table against the shipped values.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { generate, kLayout } from "./bsdf-lut/gen.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));

export function loadShipped() {
    const src = fs.readFileSync(path.resolve(here, "../packages/falcor/src/Scene/Material/BsdfLutTables.ts"), "utf8");
    const body = src.slice(src.indexOf("new Float32Array(["));
    const nums = body.replace(/\/\/[^\n]*/g, "").match(/-?\d+\.\d+(?:e-?\d+)?/g).map(Number);
    return Float32Array.from(nums);
}

if (isMainThread) {
    const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => (v.startsWith("--") ? [...a, [v.slice(2), arr[i + 1]]] : a), []));
    const tables = args.table && args.table !== "all" ? [args.table] : Object.keys(kLayout);
    const samples = Number(args.samples ?? 1 << 16);
    const stride = Number(args.stride ?? 1);
    const threads = Number(args.threads ?? Math.max(1, Math.min(16, os.cpus().length - 1)));
    const shipped = loadShipped();
    const report = {};
    for (const table of tables) {
        const L = kLayout[table];
        const total = L.nx * L.ny * L.nz;
        const cells = [];
        for (let i = 0; i < total; i += stride) cells.push(i);
        const chunks = Array.from({ length: threads }, (_, t) => cells.filter((_, k) => k % threads === t));
        const parts = await Promise.all(chunks.map((c) => new Promise((resolve, reject) => {
            const w = new Worker(fileURLToPath(import.meta.url), { workerData: { table, samples, cells: c } });
            w.on("message", resolve); w.on("error", reject);
        })));
        let max = 0, sum = 0, n = 0, worst = -1;
        chunks.forEach((c, t) => c.forEach((flat, k) => {
            const d = Math.abs(parts[t][k] - shipped[L.offset + flat]);
            if (d > max) { max = d; worst = flat; }
            sum += d; n++;
        }));
        report[table] = { cells: n, samples, maxAbsDiff: max, meanAbsDiff: sum / n, worstCell: worst };
        console.log(`${table}: cells ${n} samples ${samples} max |diff| ${max.toExponential(2)} (cell ${worst}) mean |diff| ${(sum / n).toExponential(2)}`);
    }
    if (args.out) fs.writeFileSync(args.out, JSON.stringify(report, null, 2));
} else {
    const { table, samples, cells } = workerData;
    parentPort.postMessage(Array.from(generate(table, samples, cells)));
}
