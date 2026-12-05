/**
 * Every render pass's property dictionary against native getDictionary() (tests/oracle/pass-properties.py):
 * the same keys in the same order and the same values (floats compared at f32 precision).
 */

import { Properties, RenderGraph, ResourceBindFlags, ResourceFormat, createPass, float16ToFloat32 } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { expectEq, gpuTest } from "../harness/registry.js";
import { Expect } from "../harness/expect.js";

type Json = null | boolean | number | string | Json[] | { [k: string]: Json };

function diff(path: string, web: unknown, nat: Json, out: string[]): void {
    if (typeof nat === "number" && typeof web === "number") {
        if (web !== nat && Math.fround(web) !== Math.fround(nat)) out.push(`${path}: ${web} vs ${nat}`);
    } else if (Array.isArray(nat)) {
        const w = Array.isArray(web) ? web : web && typeof web === "object" ? ["x", "y", "z", "w"].slice(0, nat.length).map((c) => (web as Record<string, unknown>)[c]) : null;
        if (!w || w.length !== nat.length) out.push(`${path}: ${JSON.stringify(web)} vs ${JSON.stringify(nat)}`);
        else nat.forEach((v, i) => diff(`${path}[${i}]`, w[i], v, out));
    } else if (nat && typeof nat === "object") {
        if (!web || typeof web !== "object") return void out.push(`${path}: ${JSON.stringify(web)} vs object`);
        const wk = Object.keys(web), nk = Object.keys(nat);
        if (wk.join() !== nk.join()) out.push(`${path}: keys [${wk.join(", ")}] vs [${nk.join(", ")}]`);
        for (const k of nk) if (k in web) diff(`${path}.${k}`, (web as Record<string, unknown>)[k], nat[k]!, out);
    } else if (web !== nat) out.push(`${path}: ${JSON.stringify(web)} vs ${JSON.stringify(nat)}`);
}

/**
 * Intended Web-Falcor departures from native dictionaries, applied to the web side before comparing.
 * ToneMapper (A188): useSceneMetadata defaults to false (native true, a silent override of the exposure settings),
 * and exposureFormula is a Web-Falcor key after native's.
 * PathTracer (A206, docs/parity-matrix.md item 21): five Web-Falcor-only keys (incl. rouletteMode, item 22) (pinned at their defaults when the oracle
 * case does not set them) are dropped before the comparison, which still checks every other key, the key order and
 * the values; `useRussianRoulette` defaults to true (native false), pinned the same way.
 * TAA (A336): five Web-Falcor-only keys (tonemapBlend, velocityDilation, disocclusionThreshold, reactiveStrength, catmullRomHistory) after
 * native's three, pinned at their defaults when the oracle case does not set them and dropped before the comparison.
 */
function compareRTAlphaBlendPolicy(web: Record<string, unknown>, props: Record<string, unknown>, out: string[]): void {
    // A259: A217 exposes the RT blend policy. Native includes BLEND by default.
    const expected = props["alphaBlendPolicy"] ?? "Include";
    if (web["alphaBlendPolicy"] !== expected) {
        out.push(`alphaBlendPolicy: ${web["alphaBlendPolicy"]} vs ${expected}`);
    }
    delete web["alphaBlendPolicy"];
}

const kTAAExtensions: Record<string, number | boolean> = { tonemapBlend: true, velocityDilation: true, disocclusionThreshold: 0.05, reactiveStrength: 0.9, catmullRomHistory: true };
const kPathTracerExtensions: Record<string, number | string> = { rrStartBounce: 3, rrMaxSurvival: 0.95, rouletteMode: "throughput", sampleClampDirect: 0, sampleClampIndirect: 10 };
const kWebDeviations: Record<string, (web: Record<string, unknown>, props: Record<string, unknown>, out: string[]) => void> = {
    ToneMapper: (web, props) => {
        delete web["exposureFormula"];
        if (!("useSceneMetadata" in props)) web["useSceneMetadata"] = true;
    },
    TAA: (web, props) => {
        for (const [k, v] of Object.entries(kTAAExtensions)) {
            if (!(k in web)) throw new Error(`TAA extension key '${k}' is missing`);
            if (!(k in props) && web[k] !== v) throw new Error(`TAA extension '${k}' default is ${JSON.stringify(web[k])}, declared ${v}`);
            delete web[k];
        }
    },
    GBufferRT: compareRTAlphaBlendPolicy,
    VBufferRT: compareRTAlphaBlendPolicy,
    PathTracer: (web, props, out) => {
        for (const [k, v] of Object.entries(kPathTracerExtensions)) {
            if (!(k in web)) throw new Error(`PathTracer extension key '${k}' is missing`);
            if (!(k in props) && web[k] !== v) throw new Error(`PathTracer extension '${k}' default is ${JSON.stringify(web[k])}, declared ${v}`);
            delete web[k];
        }
        if (!("useRussianRoulette" in props)) {
            if (web["useRussianRoulette"] !== true) throw new Error("PathTracer useRussianRoulette default is no longer the declared true");
            web["useRussianRoulette"] = false;
        }

        // A217 transparent shadows and the Train 4+5 ruling C keep an independent null-event cap.
        const transparent = props["maxTransparentBounces"] ?? 8;
        if (web["maxTransparentBounces"] !== transparent) {
            out.push(`PathTracer.maxTransparentBounces: ${web["maxTransparentBounces"]} vs ${transparent}`);
        }
        delete web["maxTransparentBounces"];

        // A217's 12-bounce default follows A254's largest-per-type-cap rule when no total is authored.
        if (!("maxSurfaceBounces" in props)) {
            const diffuse = Number(props["maxDiffuseBounces"] ?? 3);
            const specular = Number(props["maxSpecularBounces"] ?? 3);
            const authoredTransmission = props["maxTransmissionBounces"];
            const portTransmission = Number(authoredTransmission ?? 12);
            const portTotal = Math.max(diffuse, specular, portTransmission);
            if (web["maxSurfaceBounces"] !== portTotal) {
                out.push(`PathTracer.maxSurfaceBounces: ${web["maxSurfaceBounces"]} vs ${portTotal}`);
            }
            if (authoredTransmission === undefined) {
                if (web["maxTransmissionBounces"] !== portTransmission) {
                    out.push(`PathTracer.maxTransmissionBounces: ${web["maxTransmissionBounces"]} vs ${portTransmission}`);
                }
                web["maxTransmissionBounces"] = 10;
            }
            web["maxSurfaceBounces"] = Math.max(diffuse, specular, Number(authoredTransmission ?? 10));
        }
    },
};

gpuTest("PassProperties.matchNativeDictionaries", async ({ device }) => {
    const oracle = (await (await fetch("/tests/oracle/out-native/pass-properties.json")).json()) as Record<string, { props: Record<string, never>; dict?: Json; error?: string }>;
    const e = new Expect();
    for (const [key, { props, dict }] of Object.entries(oracle)) {
        if (dict === undefined) continue; // native can't create it here (ROVs, NRD plugin)
        const name = key.split("#")[0]!;
        const out: string[] = [];
        // A227 keeps full-precision samples always on. Normalize only the native LogLuvHDR
        // spelling for this PathTracer input and expected key, so RGBA32F is still asserted.
        const creationProps = name === "PathTracer" && props["colorFormat"] === "LogLuvHDR"
            ? { ...props, colorFormat: "RGBA32F" }
            : props;
        const expected = name === "PathTracer" && dict !== null && typeof dict === "object" && !Array.isArray(dict)
            && dict.colorFormat === "LogLuvHDR"
            ? { ...dict, colorFormat: "RGBA32F" }
            : dict;
        const web = createPass(device, name, new Properties(creationProps)).getProperties().toJSON() as Record<string, unknown>;
        kWebDeviations[name]?.(web, props, out);
        diff(key, web, expected, out);
        // useRealMonitorInfo: native under Xvfb reports no monitor, the browser its screen width.
        if (props["useRealMonitorInfo"]) out.splice(0, out.length, ...out.filter((l) => !l.includes(".monitorWidthPixels:")));
        for (const line of out) console.error(`# ${line}`);
        e.check(out.length === 0, () => out.join("; "));
    }
    e.done("pass properties");
});

// AccumulatePass 'outputFormat' (native: any format; here the storage-capable float ones).
gpuTest("AccumulatePass.outputFormat", async ({ device }) => {
    const graph = new RenderGraph(device, "Acc");
    graph.addPass(createPass(device, "AccumulatePass", new Properties({ outputFormat: "RGBA16Float" })), "Acc");
    graph.markOutput("Acc.output");
    const src = device.createTexture2D(4, 4, ResourceFormat.RGBA32Float, 1, 1, new Float32Array(64).fill(0.5), ResourceBindFlags.ShaderResource);
    graph.setInput("Acc.input", src);
    await graph.init();
    graph.onResize(4, 4);
    graph.execute(device.renderContext);
    graph.execute(device.renderContext);
    const out = graph.getOutput("Acc.output")!;
    expectEq(ResourceFormat[out.format], "RGBA16Float", "output format");
    const half = new Uint16Array((await device.renderContext.readTextureSubresource(out)).buffer);
    expectEq(float16ToFloat32(half[0]!), 0.5, "accumulated value");
    expectEq(graph.getPass("Acc")!.getProperties().toJSON()["outputFormat"], "RGBA16Float", "outputFormat round-trips");
});
