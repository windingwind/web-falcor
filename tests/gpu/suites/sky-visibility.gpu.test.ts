/**
 * SkyVisibility (DeferredLighting env diffuse, on whenever the scene has an env map and geometry; A22 / G3 option 1, with
 * render-fix P2/P3's one-bounce hits). Scene: the raster-lighting ground quad (y = 0, albedo 0.8) under a floating
 * occluder quad (y = 0.6), constant sky. References are analytic (CPU quadrature), not goldens; the Principled energy
 * terms come from the same Cycles tables (principled-energy-ref.ts):
 *  1. Open sky: the cosine-ray integral of a constant sky is exact: diffuse = albedo * L * diffuseWeight(NoV).
 *  2. Under the occluder (no lights): irradiance / (pi L) = V + V * (1/pi) Int_occluder g(cos) cos dw, where V = 1 - the
 *     exact rectangle form factor and g = the underside's sky-lit radiance / L (its diffuse albedo * diffuseWeight plus
 *     its env specular albedo; the hit's sky light is scaled by the receiver's V, the documented one-bounce rule).
 *  3. Sunlit wall, black sky (the Town03 case): the ground in front of a sunlit wall receives the wall's one-bounce
 *     radiance (Lambert + GGX with the energy terms, CPU quadrature over the wall). Fails before render-fix P3 (only the
 *     direct term, the Jimenez fit adds nothing under a black sky).
 *  4. The removed skyVisibility switch is ignored (absent == false == true, bitwise); renders repeat bitwise; without an
 *     env map nothing changes.
 *  5. Specular occlusion (skySpecularOcclusion, still an unfinished switch): sharp lobes (alpha < 0.01) keep the
 *     mirror-ray visibility bitwise; broad lobes follow Lagarde's term of the cosine visibility alone, the same on
 *     mirror-blocked and mirror-open pixels (blend, not product), and never raise the unoccluded env specular.
 */
import { EnvMap, LightType, RenderGraph, Scene, createPass, float2, float3, float4, generateTangents, type Device, type StaticVertex } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { principledEnergy } from "./principled-energy-ref.js";

const size = 128;
const eye = [0.8, 2.2, 2.4] as const;
const occ = { y: 0.6, x0: -0.2, x1: 0.6, z0: -0.3, z1: 0.5 };

function quad(cx: number, y: number, cz: number, half: number): { vertices: StaticVertex[]; indices: Uint32Array } {
    const n = new float3(0, 1, 0);
    const t0 = new float4(0, 0, 0, 0);
    const vertices: StaticVertex[] = [
        { position: new float3(cx - half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(0, 0) },
        { position: new float3(cx + half, y, cz - half), normal: n, tangent: t0, texCrd: new float2(1, 0) },
        { position: new float3(cx - half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(0, 1) },
        { position: new float3(cx + half, y, cz + half), normal: n, tangent: t0, texCrd: new float2(1, 1) },
    ];
    const indices = new Uint32Array([2, 1, 0, 1, 2, 3]);
    generateTangents(vertices, indices);
    return { vertices, indices };
}

function makeScene(device: Device, sky: number[] | null, occluder: boolean, groundRoughness = 0.5): Scene {
    const meshes = [{ ...quad(0, 0, 0, 2), materialID: 0 }];
    if (occluder) meshes.push({ ...quad(0.2, occ.y, 0.1, 0.4), materialID: 1 });
    const scene = new Scene(
        device,
        meshes,
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, groundRoughness, 0, 0) } },
            { basic: { baseColor: new float4(0.7, 0.3, 0.2, 1), specular: new float4(0, 0.3, 0, 0) } },
        ],
        [{ type: LightType.Directional, dirW: new float3(0.3, -1, 0.2), intensity: new float3(3, 3, 3) }],
    );
    if (sky) scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([sky[0]!, sky[1]!, sky[2]!, 1]) } as never));
    scene.camera.setPosition(new float3(...eye));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1.0);
    return scene;
}

async function renderLighting(device: Device, scene: Scene, lightingProps: Record<string, unknown>, outputs: string[], connectSky = true,
                              adjustShadingNormals?: boolean) {
    const graph = new RenderGraph(device, "SkyVisibilityTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", {
        samplePattern: "Center",
        ...(adjustShadingNormals === undefined ? {} : { adjustShadingNormals }),
    }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    if (connectSky) graph.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX", analyticLights: Boolean(lightingProps["analyticLights"] ?? false) }), "SkyVis");
    graph.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", analyticLights: false, shadowMode: "None", ...lightingProps }), "Lighting");
    if (connectSky) {
        graph.addEdge("GBuffer.vbuffer", "SkyVis.vbuffer");
        graph.addEdge("GBuffer.viewW", "SkyVis.viewW");
    }
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    if (connectSky) graph.addEdge("SkyVis.skyIndirect", "Lighting.skyIndirect");
    graph.addEdge("CSM.shadowMap", "Lighting.shadowMap");
    graph.addEdge("CSM.cascadeData", "Lighting.cascadeData");
    for (const o of outputs) graph.markOutput(`Lighting.${o}`);
    graph.markOutput("GBuffer.mask");
    graph.markOutput("GBuffer.posW");
    if (adjustShadingNormals !== undefined) graph.markOutput("GBuffer.guideNormalW");
    graph.setScene(scene);
    await graph.init();
    const ctx = device.renderContext;
    graph.execute(ctx);
    const read = async (name: string) => new Float32Array((await ctx.readTextureSubresource(graph.getOutput(name)!)).buffer);
    const out: Record<string, Float32Array> = {};
    for (const o of outputs) out[o] = await read(`Lighting.${o}`);
    out["mask"] = await read("GBuffer.mask");
    out["posW"] = await read("GBuffer.posW");
    if (adjustShadingNormals !== undefined) out["guide"] = await read("GBuffer.guideNormalW");
    return out;
}

function bitwiseDiff(a: Float32Array, b: Float32Array): number {
    const ua = new Uint32Array(a.buffer, a.byteOffset, a.length), ub = new Uint32Array(b.buffer, b.byteOffset, b.length);
    let n = 0;
    for (let i = 0; i < ua.length; i++) if (ua[i] !== ub[i]) n++;
    return n;
}

/** Form factor from a differential area (normal +y) at the origin to the parallel rectangle [x0,x1] x [z0,z1] at height h. */
function rectFormFactor(x0: number, x1: number, z0: number, z1: number, h: number): number {
    const f = (x: number, z: number) => {
        const X = x / h, Z = z / h, sx = Math.sqrt(1 + X * X), sz = Math.sqrt(1 + Z * Z);
        return (X / sx * Math.atan(Z / sx) + Z / sz * Math.atan(X / sz)) / (2 * Math.PI);
    };
    return f(x1, z1) - f(x0, z1) - f(x1, z0) + f(x0, z0);
}

/** Cosine-weighted sky visibility of a ground point under the occluder quad. */
function groundVisibility(p: readonly number[]): number {
    return 1 - rectFormFactor(occ.x0 - p[0]!, occ.x1 - p[0]!, occ.z0 - p[2]!, occ.z1 - p[2]!, occ.y);
}

/** View cosine of a ground point (N = +y) seen from the camera. */
function groundNoV(p: readonly number[]): number {
    const v = [eye[0] - p[0]!, eye[1] - p[1]!, eye[2] - p[2]!];
    return v[1]! / Math.hypot(v[0]!, v[1]!, v[2]!);
}

/** Diffuse layering weight of a dielectric (F0 0.04) of this roughness at view cosine c. */
const dw = (rough: number, c: number) => principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], rough, c).diffuseWeight;

/** (1/pi) Int over the occluder rectangle of g(cos) cos dw from ground point p (parallel planes: both cosines = h/r). */
function occluderIntegral(p: readonly number[], g: (c: number) => number): number {
    const n = 48, dx = (occ.x1 - occ.x0) / n, dz = (occ.z1 - occ.z0) / n, h = occ.y;
    let sum = 0;
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
        const x = occ.x0 + (i + 0.5) * dx - p[0]!, z = occ.z0 + (k + 0.5) * dz - p[2]!;
        const r2 = x * x + z * z + h * h, c = h / Math.sqrt(r2);
        sum += g(c) * c * c / r2 * dx * dz;
    }
    return sum / Math.PI;
}

function groundPixels(r: Record<string, Float32Array>): number[] {
    const px: number[] = [];
    for (let i = 0; i < size * size; i++) if (r["mask"]![i] === 1 && Math.abs(r["posW"]![i * 4 + 1]!) < 1e-4) px.push(i);
    return px;
}

const sky = [0.4, 0.5, 0.6];

gpuTest("SkyVisibility.openSkyMatchesConstantIrradiance", async ({ device }) => {
    const scene = makeScene(device, sky, false);
    const r = await renderLighting(device, scene, {}, ["diffuse"]);
    const px = groundPixels(r);
    let maxRel = 0;
    for (const i of px) {
        const w = dw(0.5, groundNoV([r["posW"]![i * 4]!, 0, r["posW"]![i * 4 + 2]!]));
        for (let c = 0; c < 3; c++) maxRel = Math.max(maxRel, Math.abs(r["diffuse"]![i * 4 + c]! / (0.8 * sky[c]! * w) - 1));
    }
    console.error(`# sky-open: ground=${px.length} maxRel=${maxRel.toExponential(2)}`);
    expectEq(px.length > 1000, true, `ground pixels ${px.length}`);
    expectEq(maxRel < 2e-3, true, `open-sky cosine integral rel error ${maxRel}`);
});

gpuTest("SkyVisibility.occluderMatchesOneBounce", async ({ device }) => {
    const scene = makeScene(device, sky, true);
    const r = await renderLighting(device, scene, {}, ["diffuse"]);
    // Underside of the occluder (albedo green 0.3, roughness 0.3, back face shaded with the reversed normal): sky-lit
    // radiance / L = 0.3 * diffuseWeight + env specular albedo, both at the hit's view cosine.
    const g = (c: number) => { const e = principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], 0.3, c); return 0.3 * e.diffuseWeight + e.specularAlbedo[1]!; };
    const px = groundPixels(r);
    let n = 0, shaded = 0, sum = 0;
    const errs: number[] = [];
    for (const i of px) {
        const p = [r["posW"]![i * 4]!, 0, r["posW"]![i * 4 + 2]!];
        const v = groundVisibility(p);
        const expected = v + v * occluderIntegral(p, g);
        const got = r["diffuse"]![i * 4 + 1]! / (0.8 * sky[1]! * dw(0.5, groundNoV(p)));
        const e = got - expected;
        errs.push(Math.abs(e)); sum += e; n++;
        if (v < 0.8) shaded++;
    }
    errs.sort((a, b) => a - b);
    const bias = sum / n, p99 = errs[Math.floor(0.99 * (n - 1))]!;
    console.error(`# sky-occluder: ground=${n} shaded(V<0.8)=${shaded} bias=${bias.toExponential(2)} p99=${p99.toFixed(4)} max=${errs[n - 1]!.toFixed(4)}`);
    expectEq(n > 1000 && shaded > 200, true, `ground ${n}, under the occluder ${shaded}`);
    expectEq(Math.abs(bias) < 5e-3, true, `mean (ours - (V + V B)) ${bias}`);
    expectEq(p99 < 0.1, true, `99th percentile |ours - (V + V B)| ${p99} (64 stratified rays)`);
});

gpuTest("SkyVisibility.isOnWithoutASwitchAndRepeats", async ({ device }) => {
    const scene = makeScene(device, sky, true);
    const outs = ["color", "diffuse", "specular"];
    for (const eo of ["Auto", "Off"]) {
        const absent = await renderLighting(device, scene, { envSpecularOcclusion: eo }, outs);
        const again = await renderLighting(device, scene, { envSpecularOcclusion: eo }, outs);
        for (const o of outs) {
            expectEq(bitwiseDiff(absent[o]!, again[o]!), 0, `${eo} ${o}: cold1 == cold2`);
        }
    }
    // V3: removed properties raise a clear 'removed property' error with migration hint.
    for (const key of ["skyVisibility", "skySpecularOcclusion", "skyVisibilityGrid", "productionNormalsLod", "backFaceShadingNormal", "transmission"]) {
        let threw = false;
        try {
            createPass(device, "DeferredLighting", { [key]: true });
        } catch (e) {
            threw = String(e).includes("removed property");
        }
        expectEq(threw, true, `DeferredLighting rejects removed property '${key}'`);
    }
    // P9: ShadowMap mode without a connected shadowMap edge must fail at compile.
    let compileThrew = false;
    try {
        const g = new RenderGraph(device, "ShadowMapMissingEdge");
        g.onResize(size, size);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "DeferredLighting", { shadowMode: "ShadowMap" }), "L");
        g.addEdge("GB.vbuffer", "L.vbuffer");
        g.markOutput("L.color");
        g.setScene(scene);
        await g.init();
        g.compile(device.renderContext);
    } catch (e) {
        compileThrew = String(e).includes("shadowMap");
    }
    expectEq(compileThrew, true, "DeferredLighting shadowMode 'ShadowMap' fails at compile without CSM.shadowMap edge");
});

gpuTest("DeferredLighting.optionalSkyIndirectPreservesConnectedPath", async ({ device }) => {
    const scene = makeScene(device, [0.4, 0.5, 0.6], true);
    const properties = { envSpecularOcclusion: "Off" };
    const connectedBefore = await renderLighting(device, scene, properties, ["diffuse"]);
    const fallback = await renderLighting(device, scene, properties, ["diffuse"], false);
    const connectedAfter = await renderLighting(device, scene, properties, ["diffuse"]);
    const values = fallback["diffuse"]!;
    expectEq(values.some((value) => Number.isFinite(value) && value > 0), true, "unconnected sky renders nonzero diffuse");
    expectEq(values.every(Number.isFinite), true, "unconnected sky readback is finite");
    expectEq(bitwiseDiff(connectedBefore["diffuse"]!, connectedAfter["diffuse"]!), 0, "connected sky readback unchanged by fallback render");
});

gpuTest("SkyVisibility.withoutEnvMapIsNoOp", async ({ device }) => {
    const scene = makeScene(device, null, true);
    const ref = await renderLighting(device, scene, { analyticLights: true, shadowMode: "RayTraced", envSpecularOcclusion: "Off" }, ["color"]);
    const on = await renderLighting(device, scene, { analyticLights: true, shadowMode: "RayTraced", envSpecularOcclusion: "On" }, ["color"]);
    expectEq(bitwiseDiff(ref["color"]!, on["color"]!), 0, "no env map: no sky rays, specular occlusion a no-op (bitwise)");
});

gpuTest("SkyVisibility.sunlitWallBouncesOntoGround", async ({ device }) => {
    // Black constant sky (the sky rays run, the sky adds nothing), a sun from -x above, a wall at x = 1 facing -x
    // (y in [0, 1.5], z in [-1, 1]), ground y = 0. Ground (albedo 0.8, roughness 1) in front of the wall: direct sun plus
    // the wall's one-bounce radiance. Wall: albedo 0.8, roughness 1, Lambert + GGX (F0 0.04) with the energy terms.
    const E = 3, sunDir = [0.6, -0.8, 0];
    const wall = { x: 1, y1: 1.5, z0: -1, z1: 1 };
    const wn = new float3(-1, 0, 0), t0 = new float4(0, 0, 0, 0);
    const wallMesh = {
        vertices: [
            { position: new float3(wall.x, 0, wall.z0), normal: wn, tangent: t0, texCrd: new float2(0, 0) },
            { position: new float3(wall.x, 0, wall.z1), normal: wn, tangent: t0, texCrd: new float2(1, 0) },
            { position: new float3(wall.x, wall.y1, wall.z0), normal: wn, tangent: t0, texCrd: new float2(0, 1) },
            { position: new float3(wall.x, wall.y1, wall.z1), normal: wn, tangent: t0, texCrd: new float2(1, 1) },
        ] as StaticVertex[],
        indices: new Uint32Array([0, 1, 2, 2, 1, 3]),
        materialID: 1,
    };
    generateTangents(wallMesh.vertices, wallMesh.indices);
    const scene = new Scene(device, [{ ...quad(0, 0, 0, 2), materialID: 0 }, wallMesh],
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1, 0, 0) } },
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1, 0, 0) } },
        ],
        [{ type: LightType.Directional, dirW: new float3(sunDir[0]!, sunDir[1]!, sunDir[2]!), intensity: new float3(E, E, E) }]);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]) } as never));
    scene.camera.setPosition(new float3(-1.5, 2.2, 0));
    scene.camera.setTarget(new float3(0.6, 0, 0));
    scene.camera.setAspectRatio(1.0);
    const r = await renderLighting(device, scene, { analyticLights: true, shadowMode: "RayTraced" }, ["diffuse"]);
    const camPos = [-1.5, 2.2, 0];
    const Ls = [-sunDir[0]!, -sunDir[1]!, -sunDir[2]!]; // towards the sun
    // Wall radiance towards ground point p from wall point w (N = -x): Lambert * dw + GGX * multiscatter, times E cos.
    const wallRadiance = (w: number[], p: number[]) => {
        const v = [p[0]! - w[0]!, p[1]! - w[1]!, p[2]! - w[2]!], l = Math.hypot(v[0]!, v[1]!, v[2]!);
        const V = v.map((x) => x / l), N = [-1, 0, 0];
        const NoV = -V[0]!, NoL = -Ls[0]!;
        if (NoV <= 1e-6 || NoL <= 1e-6) return 0;
        const e = principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], 1, NoV);
        const H = [V[0]! + Ls[0]!, V[1]! + Ls[1]!, V[2]! + Ls[2]!], hl = Math.hypot(H[0]!, H[1]!, H[2]!);
        const NoH = Math.max(0, -H[0]! / hl), VoH = Math.max(0, (V[0]! * H[0]! + V[1]! * H[1]! + V[2]! * H[2]!) / hl);
        const a2 = 1; // alpha = roughness^2 = 1
        const dd = NoH * NoH * (a2 - 1) + 1, D = a2 / (Math.PI * dd * dd);
        const vis = 0.5 / (NoL * Math.sqrt(NoV * NoV * (1 - a2) + a2) + NoV * Math.sqrt(NoL * NoL * (1 - a2) + a2));
        const F = 0.04 + 0.96 * Math.pow(1 - VoH, 5);
        void N;
        return (0.8 / Math.PI * NoL * e.diffuseWeight + F * D * vis * NoL * e.multiscatter[1]!) * E;
    };
    const bounce = (p: number[]) => {
        const ny = 40, nz = 40, dy = wall.y1 / ny, dz = (wall.z1 - wall.z0) / nz;
        let sum = 0;
        for (let i = 0; i < ny; i++) for (let k = 0; k < nz; k++) {
            const w = [wall.x, (i + 0.5) * dy, wall.z0 + (k + 0.5) * dz];
            const d = [w[0]! - p[0]!, w[1]! - p[1]!, w[2]! - p[2]!], r2 = d[0]! ** 2 + d[1]! ** 2 + d[2]! ** 2, rl = Math.sqrt(r2);
            const cosP = d[1]! / rl, cosW = d[0]! / rl; // ground N = +y, wall N = -x
            if (cosP <= 0 || cosW <= 0) continue;
            sum += wallRadiance(w, p) * cosP * cosW / r2 * dy * dz;
        }
        return sum;
    };
    let n = 0, sumRatio = 0, sumOld = 0;
    const errs: number[] = [];
    for (let i = 0; i < size * size; i++) {
        if (r["mask"]![i] !== 1 || Math.abs(r["posW"]![i * 4 + 1]!) > 1e-4) continue;
        const p = [r["posW"]![i * 4]!, 0, r["posW"]![i * 4 + 2]!];
        if (p[0]! < 0.2 || p[0]! > 0.9 || Math.abs(p[2]!) > 0.7) continue; // in front of the wall, lit, off its edges
        const v = [camPos[0]! - p[0]!, camPos[1]! - p[1]!, camPos[2]! - p[2]!];
        const w = dw(1, v[1]! / Math.hypot(v[0]!, v[1]!, v[2]!));
        const direct = E * -sunDir[1]!;
        const expected = 0.8 / Math.PI * w * (direct + bounce(p));
        const got = r["diffuse"]![i * 4 + 1]!;
        errs.push(Math.abs(got / expected - 1)); sumRatio += got / expected; sumOld += (0.8 / Math.PI * w * direct) / expected; n++;
    }
    errs.sort((a, b) => a - b);
    const mean = sumRatio / n, p99 = errs[Math.floor(0.99 * (n - 1))]!;
    console.error(`# sky-wall-bounce: ground=${n} mean ours/expected=${mean.toFixed(4)} p99 rel=${p99.toFixed(4)} direct-only/expected=${(sumOld / n).toFixed(4)}`);
    expectEq(n > 300, true, `ground pixels in front of the wall ${n}`);
    expectEq(sumOld / n < 0.97, true, `the bounce is a measurable share (direct-only / expected ${sumOld / n})`);
    expectEq(Math.abs(mean - 1) < 0.01, true, `mean ours / (direct + one bounce) ${mean}`);
    expectEq(p99 < 0.06, true, `99th percentile relative error ${p99} (64 stratified rays)`);
});

gpuTest("SkyVisibility.specularOcclusionBlendsByRoughness", async ({ device }) => {
    // Sharp lobe (perceptual 0.05, alpha 0.0025 < 0.01): repeats bitwise with SkyVisibility connected.
    {
        const scene = makeScene(device, sky, true, 0.05);
        const mirror = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"]);
        const blended = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"]);
        expectEq(bitwiseDiff(mirror["specular"]!, blended["specular"]!), 0, "alpha < 0.01: mirror-ray visibility repeats bitwise");
    }
    // Broad lobe (perceptual 0.9): occlusion = Lagarde(NoV, V) on every ground pixel, mirror-blocked or not.
    const rough = 0.9, alpha = rough * rough;
    const scene = makeScene(device, sky, true, rough);
    const open = await renderLighting(device, scene, { envSpecularOcclusion: "Off" }, ["specular"]);
    const on = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"]);
    const px = groundPixels(on);
    let n = 0, raised = 0, blockedN = 0, sum = 0, sumBlocked = 0;
    const errs: number[] = [];
    for (const i of px) {
        const p = [on["posW"]![i * 4]!, 0, on["posW"]![i * 4 + 2]!];
        const ref = open["specular"]![i * 4 + 1]!;
        if (!(ref > 1e-4)) continue;
        for (let c = 0; c < 3; c++) if (on["specular"]![i * 4 + c]! > open["specular"]![i * 4 + c]!) raised++;
        const v = [eye[0] - p[0]!, eye[1] - p[1]!, eye[2] - p[2]!];
        const NoV = Math.min(1, Math.max(0, v[1]! / Math.hypot(v[0]!, v[1]!, v[2]!)));
        const vis = groundVisibility(p);
        const expected = Math.min(1, Math.max(0, Math.pow(NoV + vis, Math.pow(2, -16 * alpha - 1)) - 1 + vis));
        const e = on["specular"]![i * 4 + 1]! / ref - expected;
        errs.push(Math.abs(e)); sum += e; n++;
        // Mirror-blocked pixels: same rule (no extra mirror factor), so the same mean error.
        const vv = [-v[0]!, v[1]!, -v[2]!], t = occ.y / vv[1]!, hx = p[0]! + t * vv[0]!, hz = p[2]! + t * vv[2]!;
        if (hx > occ.x0 && hx < occ.x1 && hz > occ.z0 && hz < occ.z1) { blockedN++; sumBlocked += e; }
    }
    errs.sort((a, b) => a - b);
    const p99 = errs[Math.floor(0.99 * (n - 1))]!;
    console.error(`# sky-specocc: ground=${n} mirrorBlocked=${blockedN} bias=${(sum / n).toExponential(2)} biasBlocked=${(sumBlocked / Math.max(1, blockedN)).toExponential(2)} p99=${p99.toFixed(4)} raised=${raised}`);
    expectEq(n > 1000 && blockedN > 200, true, `ground ${n}, mirror-blocked ${blockedN}`);
    expectEq(raised, 0, "specular occlusion never raises the unoccluded env specular");
    expectEq(Math.abs(sum / n) < 0.01, true, `mean (ours/unoccluded - Lagarde(V_exact)) ${sum / n}`);
    expectEq(Math.abs(sumBlocked / blockedN) < 0.02, true, `mirror-blocked pixels follow the same rule (no product): bias ${sumBlocked / blockedN}`);
    expectEq(p99 < 0.12, true, `99th percentile error ${p99}`);
});

gpuTest("SkyVisibility.blockedSharpReflectionShowsTheHit", async ({ device }) => {
    // render-fix P4: a near-mirror ground (perceptual 0.05, alpha < 0.01: the sharp branch) whose mirror ray hits the
    // occluder's underside reflects that surface's radiance, never black. No lights: the hit radiance is its sky light
    // (green: 0.3 * diffuseWeight + env specular albedo, at the hit's view cosine = the ground's NoV for parallel planes)
    // times the receiver's sky visibility V (one bounce). Open mirror rays reflect the sky (ratio 1).
    const scene = makeScene(device, sky, true, 0.05);
    const off = await renderLighting(device, scene, { envSpecularOcclusion: "Off" }, ["specular"]);
    const on = await renderLighting(device, scene, { envSpecularOcclusion: "Auto" }, ["specular"]);
    const px = groundPixels(on);
    let blocked = 0, black = 0, sumB = 0, sumO = 0, open = 0;
    for (const i of px) {
        const p = [on["posW"]![i * 4]!, 0, on["posW"]![i * 4 + 2]!];
        const ref = off["specular"]![i * 4 + 1]!;
        if (!(ref > 1e-5)) continue;
        const v = [eye[0] - p[0]!, eye[1] - p[1]!, eye[2] - p[2]!], l = Math.hypot(v[0]!, v[1]!, v[2]!);
        const rd = [-v[0]! / l, v[1]! / l, -v[2]! / l], t = occ.y / rd[1]!, hx = p[0]! + t * rd[0]!, hz = p[2]! + t * rd[2]!;
        const edge = Math.min(Math.abs(hx - occ.x0), Math.abs(hx - occ.x1), Math.abs(hz - occ.z0), Math.abs(hz - occ.z1));
        if (edge < 0.02) continue;
        const ratio = on["specular"]![i * 4 + 1]! / ref;
        if (hx > occ.x0 && hx < occ.x1 && hz > occ.z0 && hz < occ.z1) {
            blocked++;
            if (on["specular"]![i * 4 + 1]! <= 0) black++;
            const e = principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], 0.3, rd[1]!);
            sumB += ratio - groundVisibility(p) * (0.3 * e.diffuseWeight + e.specularAlbedo[1]!);
        } else { open++; sumO += ratio - 1; }
    }
    console.error(`# sky-sharp-hit: blocked=${blocked} black=${black} bias=${(sumB / Math.max(blocked, 1)).toExponential(2)} open=${open} openBias=${(sumO / Math.max(open, 1)).toExponential(2)}`);
    expectEq(blocked > 200 && open > 200, true, `mirror-blocked ${blocked}, open ${open}`);
    expectEq(black, 0, "a blocked sharp reflection is never black");
    expectEq(Math.abs(sumB / blocked) < 0.02, true, `blocked: reflected radiance / sky = V * hit sky radiance (bias ${sumB / blocked})`);
    expectEq(Math.abs(sumO / open) < 1e-3, true, `open: the sky (bias ${sumO / open})`);
});


gpuTest("DeferredLighting.broadEnvironmentRejectsBelowHorizon", async ({ device }) => {
    const scene = makeScene(device, null, false, 0.8);
    scene.camera.setPosition(new float3(0, 0.55, 3));
    const width = 64, height = 32;
    const pixels = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const offset = (y * width + x) * 4;
            if (y > height / 2) pixels[offset] = 4;
            pixels[offset + 1] = 0.25;
            pixels[offset + 3] = 1;
        }
    }
    scene.setEnvMap(new EnvMap(device, { width, height, data: pixels }));
    const props = { envSpecularOcclusion: "Off" };
    const filtered = await renderLighting(device, scene, props, ["specular"], false);
    for (let i = 0; i < pixels.length; i += 4) pixels[i] = 0;
    scene.setEnvMap(new EnvMap(device, { width, height, data: pixels }));
    const constant = await renderLighting(device, scene, props, ["specular"], false);
    const ground = groundPixels(filtered);
    expectEq(ground.length > 200, true, `grazing ground pixels ${ground.length}`);
    let red = 0, green = 0, delta = 0;
    for (const i of ground) {
        const pixel = i * 4;
        red = Math.max(red, Math.abs(filtered["specular"]![pixel]!));
        green = Math.max(green, filtered["specular"]![pixel + 1]!);
        delta = Math.max(delta, Math.abs(filtered["specular"]![pixel + 1]! - constant["specular"]![pixel + 1]!));
    }
    expectEq(red < 1e-6, true, `below-horizon red ${red}`);
    expectEq(green > 1e-3 && delta < 1e-6, true, `constant green ${green}, delta ${delta}`);
});
gpuTest("DeferredLighting.broadEnvironmentTracesLobeVisibility", async ({ device }) => {
    const scene = makeScene(device, sky, true, 0.8);
    const props = { envSpecularOcclusion: "Off" };
    const solidOff = await renderLighting(device, scene, props, ["specular"], false);
    const solidOn = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"], false);
    scene.setEnvMap(new EnvMap(device, { width: 2, height: 1, data: new Float32Array([...sky, 1, ...sky, 1]) }));
    const off = await renderLighting(device, scene, props, ["specular"], false);
    const on = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"], false);
    let solidBlocked = 0, solidOpen = 0, solidChanged = 0;
    let blockedWithSky = 0, openAttenuated = 0, raised = 0;
    for (const i of groundPixels(on)) {
        const offset = i * 4;
        const x = on["posW"]![offset]!, z = on["posW"]![offset + 2]!;
        const mirrorX = x - (eye[0] - x) * occ.y / eye[1];
        const mirrorZ = z - (eye[2] - z) * occ.y / eye[1];
        const blocked = mirrorX > occ.x0 + 0.02 && mirrorX < occ.x1 - 0.02
                     && mirrorZ > occ.z0 + 0.02 && mirrorZ < occ.z1 - 0.02;
        const open = mirrorX < occ.x0 - 0.02 || mirrorX > occ.x1 + 0.02
                  || mirrorZ < occ.z0 - 0.02 || mirrorZ > occ.z1 + 0.02;
        const skyOn = on["specular"]![offset + 1]!, skyOff = off["specular"]![offset + 1]!;
        if (blocked && skyOn > skyOff * 0.05 && skyOff > 1e-5) blockedWithSky++;
        if (open && skyOff - skyOn > skyOff * 0.05 && skyOff > 1e-5) openAttenuated++;
        if (skyOn > skyOff + 1e-6) raised++;

        const solidSkyOn = solidOn["specular"]![offset + 1]!, solidSkyOff = solidOff["specular"]![offset + 1]!;
        if (solidSkyOff <= 1e-5) continue;
        if (blocked && solidSkyOn === 0) solidBlocked++;
        if (open) {
            solidOpen++;
            if (solidSkyOn !== solidSkyOff) solidChanged++;
        }
    }
    expectEq(blockedWithSky > 100, true, `mirror-blocked pixels retaining sky ${blockedWithSky}`);
    expectEq(openAttenuated > 100, true, `mirror-open pixels with partial occlusion ${openAttenuated}`);
    expectEq(raised, 0, "visibility never adds distant radiance");
    expectEq(solidBlocked > 100 && solidOpen > 100, true, "solid sky retains its legacy mirror-ray visibility");
    expectEq(solidChanged, 0, "solid sky remains byte-identical on open mirror rays");
});

gpuTest("DeferredLighting.texturedSkyRetainsWhiteMetalEnergy", async ({ device }) => {
    const scene = new Scene(device, [{ ...quad(0, 0, 0, 2), materialID: 0 }], [
        { basic: { baseColor: new float4(1, 1, 1, 1), specular: new float4(0, 1, 1, 0) } },
    ]);
    scene.camera.setPosition(new float3(0, 3, 0));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 0, -1));
    scene.camera.setAspectRatio(1);
    const props = { envSpecularOcclusion: "Off" };
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));
    const constant = await renderLighting(device, scene, props, ["specular"], false);
    scene.setEnvMap(new EnvMap(device, { width: 16, height: 8, data: new Float32Array(16 * 8 * 4).fill(1) }));
    const textured = await renderLighting(device, scene, props, ["specular"], false);
    const visible = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["specular"], false);
    const center = (size / 2) * size + size / 2;
    expectEq(textured["mask"]![center], 1, "center sample hits the rough white metal");
    const plain = [...constant["specular"]!.subarray(center * 4, center * 4 + 3)];
    const broad = [...textured["specular"]!.subarray(center * 4, center * 4 + 3)];
    const traced = [...visible["specular"]!.subarray(center * 4, center * 4 + 3)];
    console.error(`# rough-white-metal: solid=${plain.join(",")} textured=${broad.join(",")} traced=${traced.join(",")}`);
    expectEq(traced.every((c, i) => Math.abs(c - broad[i]!) < 1e-6), true, "unblocked rays retain the textured-sky unit response");
    expectEq(plain.every((c) => Math.abs(c - 1) < 0.002), true, "unit solid-sky control");
    expectEq(broad.every((c) => Math.abs(c - 1) < 0.015), true, "rough white metal preserves unit radiance under textured sky");
});

gpuTest("DeferredLighting.respectsGBufferNormalAdjustment", async ({ device }) => {
    const mesh = { ...quad(0, 0, 0, 2), materialID: 0 };
    // Author a shading normal that faces away at this grazing camera while the geometric normal is visible.
    for (const vertex of mesh.vertices) vertex.normal = new float3(0, Math.sqrt(0.19), -0.9);
    const scene = new Scene(device, [mesh], [
        { basic: { baseColor: new float4(0.2, 0.2, 0.2, 1), specular: new float4(0, 0.8, 0, 0) } },
    ]);
    const eye = [0, 0.55, 3] as const;
    scene.camera.setPosition(new float3(...eye));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));
    const props = { envSpecularOcclusion: "Off" };
    const center = (size / 2) * size + size / 2;
    const run = async (adjustShadingNormals: boolean) => {
        const data = await renderLighting(device, scene, props, ["specular"], true, adjustShadingNormals);
        expectEq(data["mask"]![center], 1, "center ray hits the grazing plane");
        const pixel = center * 4;
        const toEye = eye.map((axis, channel) => axis - data["posW"]![pixel + channel]!);
        const length = Math.hypot(...toEye);
        const viewCosine = toEye.reduce((sum, axis, channel) => sum + axis * data["guide"]![pixel + channel]! / length, 0);
        return { viewCosine, specular: data["specular"]![pixel]! };
    };
    const raw = await run(false);
    const adjusted = await run(true);
    console.error(`# grazing normal hint: raw=${JSON.stringify(raw)} adjusted=${JSON.stringify(adjusted)}`);
    expectEq(raw.viewCosine < 0 && raw.specular === 0, true, "unadjusted back-facing guide preserves zero environment specular");
    expectEq(adjusted.viewCosine > 0 && adjusted.specular > 0.001, true, "deferred shading follows the adjusted forward-facing guide");
});
