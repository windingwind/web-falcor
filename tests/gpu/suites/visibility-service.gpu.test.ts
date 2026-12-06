/**
 * Visibility service (RasterLighting/Visibility.slangh + VisibilityService.ts) through the VisibilityQuery pass:
 *  1. ShadowMap and RayTraced modes reproduce DeferredLighting's visibility output bit for bit (same CSM, same biases);
 *  2. RayTraced agrees with a CPU ray/box shadow test on the stylize test scene (floor + two boxes, one directional light);
 *  3. ShadowMap agrees with RayTraced except along shadow edges; None is all ones; repeated execution is bitwise equal.
 */

import { RenderGraph, createPass, type Device, type Scene } from "@web-falcor/falcor";
import { kV1CsmCascadeDataMigrationId, migrateV1Graph } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { kBoxA, kBoxB, kL, kSize, makeScene, read, log, bitwiseEqual, type V3 } from "./stylize-helpers.js";

const kMinCosTheta = 1e-6;
let graphCount = 0;

async function render(device: Device, scene: Scene, mode: string, dlShadow: string | null, extra: Record<string, unknown> = {}) {
    const g = new RenderGraph(device, `VisibilityTest${++graphCount}`);
    g.onResize(kSize, kSize);
    g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    g.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    g.addPass(createPass(device, "VisibilityQuery", { mode, ...extra }), "V");
    g.addEdge("G.vbuffer", "V.vbuffer");
    g.addEdge("CSM.shadowMap", "V.shadowMap");
    g.addEdge("CSM.cascadeData", "V.cascadeData");
    g.markOutput("V.visibility");
    g.markOutput("G.posW");
    if (dlShadow) {
        g.addPass(createPass(device, "DeferredLighting", { brdf: "Material", shadowMode: dlShadow, envLighting: false, ...extra }), "DL");
        g.addEdge("G.vbuffer", "DL.vbuffer");
        g.addEdge("CSM.shadowMap", "DL.shadowMap");
        g.addEdge("CSM.cascadeData", "DL.cascadeData");
        g.markOutput("DL.visibility");
    }
    g.setScene(scene);
    g.execute(device.renderContext);
    {
        const pos = await read(device, g.getOutput("G.posW")!);
        let hits = 0;
        for (let i = 3; i < pos.length; i += 4) if (pos[i] !== 0) hits++;
        if (hits <= 0.2 * kSize * kSize) throw new Error(`G-buffer empty on the first frame (${hits} px)`);
    }
    g.execute(device.renderContext);
    const vis = await read(device, g.getOutput("V.visibility")!);
    const pos = await read(device, g.getOutput("G.posW")!);
    const dl = dlShadow ? await read(device, g.getOutput("DL.visibility")!) : null;
    g.execute(device.renderContext);
    const again = await read(device, g.getOutput("V.visibility")!);
    return { vis, pos, dl, again };
}

/** CPU: is the ray p + t*L (t > 0) blocked by box A or B? */
function blocked(p: V3, L: V3): boolean {
    for (const [mn, mx] of [kBoxA, kBoxB]) {
        let t0 = 1e-3, t1 = Infinity;
        for (let a = 0; a < 3; a++) {
            const inv = 1 / L[a]!;
            let ta = (mn[a]! - p[a]!) * inv, tb = (mx[a]! - p[a]!) * inv;
            if (ta > tb) [ta, tb] = [tb, ta];
            t0 = Math.max(t0, ta);
            t1 = Math.min(t1, tb);
        }
        if (t0 <= t1) return true;
    }
    return false;
}

gpuTest("Visibility.matchesDeferredLighting", async ({ device }) => {
    const scene = makeScene(device, [0.02, 0.02, 0.02]);
    for (const [mode, extra] of [["ShadowMap", {}], ["ShadowMap", { pcfRadius: 2, normalBias: 2.5 }], ["RayTraced", {}]] as const) {
        const r = await render(device, scene, mode, mode, extra);
        let n = 0, bad = 0, lit = 0, shadow = 0;
        for (let i = 0; i < kSize * kSize; i++) {
            if (r.vis[i * 4 + 3] === 0) continue;
            const expected = r.vis[i * 4 + 1]! > kMinCosTheta ? r.vis[i * 4]! : 1; // DeferredLighting reports 1 for back-facing light
            n++;
            if (expected === 1) lit++;
            if (expected === 0) shadow++;
            if (new Uint32Array(Float32Array.of(expected).buffer)[0] !== new Uint32Array(Float32Array.of(r.dl![i]!).buffer)[0]) bad++;
        }
        log(`Visibility[${mode} ${JSON.stringify(extra)}] vs DeferredLighting: ${n} px, ${bad} differ (lit ${lit}, shadowed ${shadow}); repeat bitwise ${bitwiseEqual(r.vis, r.again)}`);
        expectEq(n > 0.5 * kSize * kSize && shadow > 100, true, "geometry and shadows visible");
        expectEq(bad, 0, "visibility bitwise equal to DeferredLighting");
        expectEq(bitwiseEqual(r.vis, r.again), true, "repeated execution bitwise equal");
    }
});

gpuTest("Visibility.rayTracedMatchesCpuAndShadowMap", async ({ device }) => {
    const scene = makeScene(device, [0.02, 0.02, 0.02]);
    const rt = await render(device, scene, "RayTraced", null);
    const sm = await render(device, scene, "ShadowMap", null);
    const none = await render(device, scene, "None", null);
    let n = 0, cpuBad = 0, smBad = 0, noneBad = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        if (rt.vis[i * 4 + 3] === 0 || rt.pos[i * 4 + 3] === 0) continue;
        if (none.vis[i * 4] !== 1) noneBad++;
        if (!(rt.vis[i * 4 + 1]! > kMinCosTheta)) continue; // back-facing: self-shadowed, not a light query
        n++;
        const p: V3 = [rt.pos[i * 4]!, rt.pos[i * 4 + 1]!, rt.pos[i * 4 + 2]!];
        const cpu = blocked(p, kL) ? 0 : 1;
        if (rt.vis[i * 4] !== cpu) cpuBad++;
        if (Math.abs(sm.vis[i * 4]! - rt.vis[i * 4]!) > 0.5) smBad++;
    }
    log(`Visibility: ${n} front-lit px; RayTraced vs CPU differ ${cpuBad} (${(100 * cpuBad / n).toFixed(2)}%), ShadowMap vs RayTraced differ ${smBad} (${(100 * smBad / n).toFixed(2)}%), None != 1: ${noneBad}`);
    expectEq(cpuBad <= 0.01 * n, true, "ray-traced visibility = CPU shadow test (edge pixels aside)");
    expectEq(smBad <= 0.03 * n, true, "shadow map = ray traced except along shadow edges");
    expectEq(noneBad, 0, "mode None is all ones");

    // A345: DeferredLighting shadowMode="ShadowMap" with shadowMap alone (no cascadeData edge) must fail at compile().
    let dlThrew = false;
    try {
        const gBad = new RenderGraph(device, "VisibilityNoCascadeData");
        gBad.onResize(kSize, kSize);
        gBad.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
        gBad.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 512 }), "CSM");
        gBad.addPass(createPass(device, "DeferredLighting", { brdf: "Material", shadowMode: "ShadowMap", envLighting: false }), "DL");
        gBad.addEdge("G.vbuffer", "DL.vbuffer");
        gBad.addEdge("CSM.shadowMap", "DL.shadowMap");
        gBad.markOutput("DL.color");
        gBad.setScene(scene);
        gBad.execute(device.renderContext);
    } catch { dlThrew = true; }
    expectEq(dlThrew, true, "DeferredLighting ShadowMap rejects missing cascadeData edge");
});

gpuTest("Visibility.v1MigrationAndFroxelFogFailClosed", async ({ device }) => {
    const scene = makeScene(device);

    // 1. Frozen v1 DeferredLighting card example (pass_cards.json:836-857) + FroxelFog ShadowMap without cascadeData.
    const v1Graph = {
        recipeVersion: "v1",
        passes: [
            { id: "GBuffer", type: "GBufferRaster", params: { samplePattern: "Center" } },
            { id: "CSM", type: "CascadedShadowMap", params: { cascadeCount: 2, mapSize: 1024 } },
            { id: "P", type: "DeferredLighting", params: { brdf: "Material", shadowMode: "ShadowMap", envLighting: true, analyticLights: true } },
            { id: "F", type: "FroxelFog", params: { visMode: "ShadowMap", density: 0.2, far: 8, temporal: false, gridX: 32, gridY: 32, gridZ: 24 } },
        ],
        edges: [
            "GBuffer.vbuffer -> P.vbuffer",
            "GBuffer.viewW -> P.viewW",
            "CSM.shadowMap -> P.shadowMap",
            "P.color -> F.color",
            "GBuffer.posW -> F.posW",
            "CSM.shadowMap -> F.shadowMap",
        ],
        outputs: ["P.visibility", "F.fog"],
    };

    const buildFromSpec = (spec: { passes: readonly { id: string; type: string; params?: Record<string, unknown> }[]; edges: readonly string[]; outputs: readonly string[] }, name: string) => {
        const g = new RenderGraph(device, name);
        g.onResize(kSize, kSize);
        for (const p of spec.passes) g.addPass(createPass(device, p.type, p.params ?? {}), p.id);
        for (const e of spec.edges) {
            const [a, b] = e.split("->").map((s) => s.trim());
            g.addEdge(a!, b!);
        }
        for (const o of spec.outputs) g.markOutput(o);
        g.setScene(scene);
        return g;
    };

    // Unmigrated FroxelFog ShadowMap (even when DeferredLighting is RayTraced) must throw a named error, not silently resolve to None.
    let fogErr = "";
    try {
        const gFogBad = buildFromSpec({
            ...v1Graph,
            passes: v1Graph.passes.map((p) => (p.id === "P" ? { ...p, params: { ...p.params, shadowMode: "RayTraced" } } : p)),
            edges: v1Graph.edges.filter((e) => !e.includes("-> P.shadowMap")),
        }, "FroxelFogNoCascadeData");
        gFogBad.execute(device.renderContext);
    } catch (e) { fogErr = String(e); }
    expectEq(fogErr.includes("FroxelFog") && fogErr.includes("cascadeData"), true, `FroxelFog ShadowMap fails closed with named error (got: ${fogErr})`);

    // Unversioned copy stays strict: migrateV1Graph does not touch it and compile() fails naming cascadeData.
    const { recipeVersion: _omit, ...unversionedSpec } = v1Graph;
    const unvRes = migrateV1Graph(unversionedSpec);
    expectEq(unvRes.applied.length, 0, "unversioned graph is not migrated");

    // Explicit recipeVersion: "v1" graph-reader migration adds CSM.cascadeData edges and logs by name.
    const origEdgesLen = v1Graph.edges.length;
    const migrationLogs: string[] = [];
    const migrated = migrateV1Graph(v1Graph, { log: (m) => migrationLogs.push(m) });
    expectEq(migrated.applied.length, 2, "v1 migration adds cascadeData for both DeferredLighting and FroxelFog");
    expectEq(v1Graph.edges.length, origEdgesLen, "original v1Graph spec is unmutated");
    expectEq(migrationLogs[0], `A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "P"`, "named log for DeferredLighting");
    expectEq(migrationLogs[1], `A345 ${kV1CsmCascadeDataMigrationId}: "CSM" -> "F"`, "named log for FroxelFog");
    // Already wired cascadeData edges are not duplicated on re-migration.
    const second = migrateV1Graph(migrated.graph, { log: () => { throw new Error("unexpected duplicate log"); } });
    expectEq(second.applied.length, 0, "already wired cascadeData edges are not duplicated");

    const gOk = buildFromSpec(migrated.graph, "V1MigratedCsmGraph");
    await gOk.init();
    gOk.execute(device.renderContext);
    const vis = await read(device, gOk.getOutput("P.visibility")!);
    const fog = await read(device, gOk.getOutput("F.fog")!);
    let shadowedPx = 0, litPx = 0, finiteFog = 0;
    for (let i = 0; i < kSize * kSize; i++) {
        const v = vis[i * 4]!;
        if (v < 0.2) shadowedPx++;
        else if (v > 0.8) litPx++;
        if (Number.isFinite(fog[i * 4]!)) finiteFog++;
    }
    log(`A345 v1 migration GPU: shadowedPx=${shadowedPx} litPx=${litPx} finiteFog=${finiteFog}/${kSize * kSize}`);
    expectEq(shadowedPx > 0 && litPx > 0, true, "migrated frozen v1 DeferredLighting card renders real shadows on GPU");
    expectEq(finiteFog, kSize * kSize, "migrated FroxelFog ShadowMap renders finite fog on GPU");
});

gpuTest("Visibility.allConsumersFailClosedWithoutCsmEdges", async ({ device }) => {
    const scene = makeScene(device);

    const expectNamedCompileError = (label: string, passName: string, setup: (g: RenderGraph) => void) => {
        let err = "";
        try {
            const g = new RenderGraph(device, `A346_${label}`);
            g.onResize(kSize, kSize);
            g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
            g.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 512 }), "CSM");
            setup(g);
            g.setScene(scene);
            g.execute(device.renderContext);
        } catch (e) { err = String(e); }
        expectEq(err.includes(passName) && err.includes("cascadeData"), true, `${label} throws named ${passName}/cascadeData error (got: ${err})`);
    };

    // VisibilityQuery ShadowMap with shadowMap alone (missing cascadeData).
    expectNamedCompileError("VisibilityQuery", "VisibilityQuery", (g) => {
        g.addPass(createPass(device, "VisibilityQuery", { mode: "ShadowMap" }), "V");
        g.addEdge("G.vbuffer", "V.vbuffer");
        g.addEdge("CSM.shadowMap", "V.shadowMap");
        g.markOutput("V.visibility");
    });

    // LitDustMotes ShadowMap with shadowMap alone (missing cascadeData).
    expectNamedCompileError("LitDustMotes", "LitDustMotes", (g) => {
        g.addPass(createPass(device, "LitDustMotes", { visibility: "ShadowMap" }), "D");
        g.addEdge("G.posW", "D.posW");
        g.addEdge("CSM.shadowMap", "D.shadowMap");
        g.markOutput("D.color");
    });

    // PlaceableVolume ShadowMap with shadowMap alone (missing cascadeData).
    expectNamedCompileError("PlaceableVolume", "PlaceableVolume", (g) => {
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "L");
        g.addPass(createPass(device, "PlaceableVolume", { visMode: "ShadowMap" }), "PV");
        g.addEdge("G.vbuffer", "L.vbuffer");
        g.addEdge("G.viewW", "L.viewW");
        g.addEdge("L.color", "PV.color");
        g.addEdge("G.posW", "PV.posW");
        g.addEdge("CSM.shadowMap", "PV.shadowMap");
        g.markOutput("PV.dst");
    });

    // FroxelFog ShadowMap with shadowMap alone (missing cascadeData).
    expectNamedCompileError("FroxelFog", "FroxelFog", (g) => {
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", shadowMode: "RayTraced" }), "L");
        g.addPass(createPass(device, "FroxelFog", { visMode: "ShadowMap" }), "F");
        g.addEdge("G.vbuffer", "L.vbuffer");
        g.addEdge("G.viewW", "L.viewW");
        g.addEdge("L.color", "F.color");
        g.addEdge("G.posW", "F.posW");
        g.addEdge("CSM.shadowMap", "F.shadowMap");
        g.markOutput("F.dst");
    });

    // StyleShade with undersized RawBuffer (EnvPrefilterPass.envIrradianceSH = 144 B < 320 B) fails closed on cascadeData.
    expectNamedCompileError("StyleShade", "cascadeData", (g) => {
        g.addPass(createPass(device, "EnvPrefilterPass", {}), "Env");
        g.addPass(createPass(device, "StyleShade", {}), "S");
        g.addEdge("G.vbuffer", "S.vbuffer");
        g.addEdge("Env.envIrradianceSH", "S.cascadeData");
        g.markOutput("S.color");
    });
});
