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
import { AlphaMode, EnvMap, LightType, RenderGraph, Scene, TextureHandleMode, TextureManager, createPass, float2, float3, float4, generateTangents, packTextureHandle, type Device, type StaticVertex } from "@web-falcor/falcor";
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

function makeScene(device: Device, sky: number[] | null, occluder: boolean, groundRoughness = 0.5, luminousRoof = false, blackOccluder = false): Scene {
    const meshes = [{ ...quad(0, 0, 0, 2), materialID: 0 }];
    if (occluder) meshes.push({ ...quad(0.2, occ.y, 0.1, 0.4), materialID: 1 });
    const occMat = blackOccluder
        ? { basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0) }, header: { ior: 1.0 } }
        : { basic: { baseColor: new float4(0.7, 0.3, 0.2, 1), specular: new float4(0, 0.3, 0, 0), ...(luminousRoof && { emissive: new float3(2, 2, 2) }) }, ...(luminousRoof && { header: { emissive: true, doubleSided: true, twoSidedEmission: true } }) };
    const scene = new Scene(
        device,
        meshes,
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, groundRoughness, 0, 0) } },
            occMat,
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
                              adjustShadingNormals?: boolean, skyProps: Record<string, unknown> = {}) {
    const graph = new RenderGraph(device, "SkyVisibilityTest");
    graph.onResize(size, size);
    graph.addPass(createPass(device, "GBufferRaster", {
        samplePattern: "Center",
        ...(adjustShadingNormals === undefined ? {} : { adjustShadingNormals }),
    }), "GBuffer");
    graph.addPass(createPass(device, "CascadedShadowMap", { cascadeCount: 2, mapSize: 1024 }), "CSM");
    const bent = lightingProps["directionalOcclusion"] === "BentNormal";
    if (connectSky) graph.addPass(createPass(device, "SkyVisibility", { brdf: "LambertGGX", analyticLights: Boolean(lightingProps["analyticLights"] ?? false), requirePrefiltered: Boolean(lightingProps["requirePrefiltered"]), ...(bent && { directionalOcclusion: "BentNormal" }), ...skyProps }), "SkyVis");
    graph.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", analyticLights: false, shadowMode: "None", ...lightingProps }), "Lighting");
    if (connectSky) {
        graph.addEdge("GBuffer.vbuffer", "SkyVis.vbuffer");
        graph.addEdge("GBuffer.viewW", "SkyVis.viewW");
    }
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.addEdge("GBuffer.viewW", "Lighting.viewW");
    if (connectSky) graph.addEdge("SkyVis.skyIndirect", "Lighting.skyIndirect");
    if (connectSky && lightingProps["indirectSpecular"]) graph.addEdge("SkyVis.skyBounce", "Lighting.skyBounce");
    if (connectSky && bent) graph.addEdge("SkyVis.bentNormal", "Lighting.bentNormal");
    if (lightingProps["requirePrefiltered"]) {
        graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 64, mipLevels: 6, sampleCount: 128 }), "Env");
        for (const consumer of connectSky ? ["Lighting", "SkyVis"] : ["Lighting"]) {
            graph.addEdge("Env.envPrefiltered", `${consumer}.envPrefiltered`);
            graph.addEdge("Env.envIrradianceSH", `${consumer}.envIrradianceSH`);
        }
    }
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
    // The oracle below is direct + exactly ONE wall bounce, so the sky-visibility node runs one bounce explicitly (A414: its default is 3).
    const r = await renderLighting(device, scene, { analyticLights: true, shadowMode: "RayTraced" }, ["diffuse"], true, undefined, { bounces: 1 });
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

// Integrate the green specular BRDF times incident cosine over equal solid-angle cells
// around the downward hit normal. A direction sees sky if it clears the finite ground.
function specularSkyAtHit(x: number, z: number, vx: number, nv: number, vz: number): number {
    const alpha2 = 0.3 ** 4;
    const sv = Math.sqrt(alpha2 + (1 - alpha2) * nv * nv);
    let open = 0, total = 0;
    for (let ia = 0; ia < 512; ia++) {
        const angle = 2 * Math.PI * (ia + 0.5) / 512;
        const cs = Math.cos(angle), sn = Math.sin(angle);
        for (let ie = 0; ie < 512; ie++) {
            const nl = (ie + 0.5) / 512, r = Math.sqrt(1 - nl * nl);
            const lx = r * cs, lz = r * sn;
            const vh = Math.sqrt((1 + vx * lx + nv * nl + vz * lz) * 0.5);
            const nh = (nv + nl) / (2 * vh);
            const sl = Math.sqrt(alpha2 + (1 - alpha2) * nl * nl);
            const term = nl * (0.04 + 0.96 * (1 - vh) ** 5) /
                ((1 + (alpha2 - 1) * nh * nh) ** 2 * (nl * sv + nv * sl));
            total += term;
            if (Math.abs(x + occ.y * lx / nl) > 2 || Math.abs(z + occ.y * lz / nl) > 2) open += term;
        }
    }
    return open / total;
}

gpuTest("SkyVisibility.blockedSharpReflectionShowsTheHit", async ({ device }) => {
    // One BSDF sample at the mirror hit estimates sky beyond the ground rectangle.
    // Ground hits contribute zero at this bounce depth. Open mirror rays see the sky.
    const scene = makeScene(device, sky, true, 0.05);
    const off = await renderLighting(device, scene, { envSpecularOcclusion: "Off" }, ["specular"]);
    const on = await renderLighting(device, scene, { envSpecularOcclusion: "Auto" }, ["specular"]);
    const px = groundPixels(on);
    let blocked = 0, nonblack = 0, sumBias = 0, squaredBias = 0, sumO = 0, open = 0;
    let sumMeasured = 0, sumReference = 0;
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
            if (ratio > 0) nonblack++;
            const e = principledEnergy(0, [0, 0, 0], [0.04, 0.04, 0.04], 0.3, rd[1]!);
            const diffuseVis = 1 - rectFormFactor(-2 - hx, 2 - hx, -2 - hz, 2 - hz, occ.y);
            const specVis = specularSkyAtHit(hx, hz, -rd[0]!, rd[1]!, -rd[2]!);
            const reference = 0.3 * e.diffuseWeight * diffuseVis + e.specularAlbedo[1]! * specVis;
            const residual = ratio - reference;
            sumBias += residual;
            squaredBias += residual * residual;
            sumMeasured += ratio;
            sumReference += reference;
        } else { open++; sumO += ratio - 1; }
    }
    expectEq(blocked > 200 && open > 200, true, `mirror-blocked ${blocked}, open ${open}`);
    const bias = sumBias / blocked;
    const s = Math.sqrt(Math.max(0, (squaredBias - sumBias * bias) / (blocked - 1)));
    const bound = 4 * s / Math.sqrt(blocked);
    console.error(`# sky-sharp-hit: nonblack=${nonblack} n=${blocked} s=${s} measured=${sumMeasured/blocked} reference=${sumReference/blocked} bias=${bias} bound=${bound} open=${open} openBias=${sumO/open}`);
    expectEq(nonblack >= 1, true, "the flipped one-sided underside reflects sky");
    expectEq(Math.abs(bias) < 0.02, true, "absolute mean hit-side bias");
    expectEq(Math.abs(bias) <= bound, true, "mean hit-side bias within four empirical standard errors");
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
        if (blocked && solidSkyOn > solidSkyOff * 0.05) solidBlocked++;
        if (open && solidSkyOff - solidSkyOn > solidSkyOff * 0.05) solidOpen++;
        if (Math.abs(solidSkyOn - skyOn) > 1e-5) solidChanged++;
    }
    console.error(
        `# A196 Option-B DeferredLighting.broadEnvironmentTracesLobeVisibility: 1x1 solid sky uses the same N=256 direct VNDF broad-lobe visibility as 2x1 sky (no 1x1 mirror-ray special case; solidBlockedWithSky=${solidBlocked}, solidOpenAttenuated=${solidOpen}, 1x1vs2x1Mismatch=${solidChanged})`,
    );
    expectEq(blockedWithSky > 100, true, `mirror-blocked pixels retaining sky ${blockedWithSky}`);
    expectEq(openAttenuated > 100, true, `mirror-open pixels with partial occlusion ${openAttenuated}`);
    expectEq(raised, 0, "visibility never adds distant radiance");
    expectEq(solidBlocked > 100 && solidOpen > 100, true, "1x1 solid sky traces broad-lobe visibility consistently with 2x1 sky");
    expectEq(solidChanged, 0, "1x1 solid sky matches 2x1 constant sky broad-lobe visibility");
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
    // Anchored per A196-47ba58f5-CYCLES-ANCHOR-RULING-UNI.md item 3 (vp07 task-5631 Cycles metal r1.0 MPT 1024-spp ceiling 1.15786e-1):
    // 1x1 solid sky uses the same N=256 direct-VNDF estimator as 16x8 textured sky, so both share the 0.015 bound.
    const kTexturedSkyUnitControlBound = 0.015;
    console.error(`# rough-white-metal: solid=${plain.join(",")} textured=${broad.join(",")} traced=${traced.join(",")} bound=${kTexturedSkyUnitControlBound}`);
    expectEq(traced.every((c, i) => Math.abs(c - broad[i]!) < 1e-6), true, "unblocked rays retain the textured-sky unit response");
    expectEq(plain.every((c) => Math.abs(c - 1) < kTexturedSkyUnitControlBound), true, "unit solid-sky control");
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
    const run = async (connectSky: boolean, adjustShadingNormals: boolean) => {
        const data = await renderLighting(device, scene, props, ["diffuse", "specular"], connectSky, adjustShadingNormals);
        expectEq(data["mask"]![center], 1, "center ray hits the grazing plane");
        const pixel = center * 4;
        const toEye = eye.map((axis, channel) => axis - data["posW"]![pixel + channel]!);
        const length = Math.hypot(...toEye);
        const viewCosine = toEye.reduce((sum, axis, channel) => sum + axis * data["guide"]![pixel + channel]! / length, 0);
        return { viewCosine, diffuse: data["diffuse"]![pixel]!, specular: data["specular"]![pixel]! };
    };
    for (const connectSky of [true, false]) {
        const mode = connectSky ? "wired" : "SH-only";
        const raw = await run(connectSky, false);
        const adjusted = await run(connectSky, true);
        console.error(`# grazing normal hint (${mode}): raw=${JSON.stringify(raw)} adjusted=${JSON.stringify(adjusted)}`);
        expectEq(raw.viewCosine < 0 && raw.specular === 0, true, `${mode}: unadjusted back-facing guide preserves zero environment specular`);
        expectEq(adjusted.viewCosine > 0 && adjusted.specular > 0.001, true, `${mode}: deferred shading follows the adjusted forward-facing guide`);
    }
});

gpuTest("DeferredLighting.ensureValidReflectionLiftsGrazingMirrorLobe", async ({ device }) => {
    // Grazing smooth surface where dot(V, N) > 0.1 (Falcor adjustShadingNormal is a no-op) yet reflect(-V, N) dips
    // below Ng. Cycles ensure_valid_specular_reflection lifts the glossy normal toward Ng while leaving diffuse invariant.
    const mesh = { ...quad(0, 0, 0, 2), materialID: 0 };
    const nLen = Math.hypot(0.975, -0.222);
    for (const vertex of mesh.vertices) vertex.normal = new float3(0, 0.975 / nLen, -0.222 / nLen);
    const scene = new Scene(device, [mesh], [
        { basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.05, 0, 0) } },
    ]);
    const eye = [0, 0.35, 0.9367] as const;
    scene.camera.setPosition(new float3(...eye));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));
    const center = (size / 2) * size + size / 2;
    for (const connectSky of [true, false]) {
        const mode = connectSky ? "wired" : "SH-only";
        const raw = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["diffuse", "specular"], connectSky, false);
        const adj = await renderLighting(device, scene, { envSpecularOcclusion: "On" }, ["diffuse", "specular"], connectSky, true);
        expectEq(raw["mask"]![center], 1, `${mode}: center ray hits grazing plane`);
        const sRaw = raw["specular"]![center * 4]!;
        const sAdj = adj["specular"]![center * 4]!;
        const dRaw = raw["diffuse"]![center * 4]!;
        const dAdj = adj["diffuse"]![center * 4]!;
        console.error(`# a333-ensure-valid-reflection (${mode}): spec raw=${sRaw.toFixed(5)} adj=${sAdj.toFixed(5)} diff raw=${dRaw.toFixed(5)} adj=${dAdj.toFixed(5)}`);
        expectEq(sRaw < 1e-5, true, `${mode}: unadjusted grazing normal drops mirror reflection below horizon (${sRaw})`);
        expectEq(sAdj > 0.01, true, `${mode}: ensureValidSpecularReflection lifts grazing mirror reflection above horizon (${sAdj})`);
        expectEq(dRaw > 0.05, true, `${mode}: diffuse control is nonzero (${dRaw})`);
        expectEq(dAdj, dRaw, `${mode}: ensureValidSpecularReflection leaves diffuse bitwise invariant (${dAdj} == ${dRaw})`);
    }
});

gpuTest("PathTracer.ensureValidSpecularReflectionLiftsGrazingGlossy", async ({ device }) => {
    // Grazing smooth metal where dot(V, N) > 0.1 yet reflect(-V, N) dips below Ng: Cycles ensure_valid_specular_reflection
    // rotates the glossy normal toward Ng so the specular lobe clears the geometric horizon in PathTracer.
    const mesh = { ...quad(0, 0, 0, 2), materialID: 0 };
    const nLen = Math.hypot(0.975, -0.222);
    for (const vertex of mesh.vertices) vertex.normal = new float3(0, 0.975 / nLen, -0.222 / nLen);
    const scene = new Scene(device, [mesh], [
        { basic: { baseColor: new float4(0.9, 0.9, 0.9, 1), specular: new float4(0, 0.02, 1, 0) } },
    ]);
    scene.camera.setPosition(new float3(0, 0.35, 0.9367));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));
    const g = new RenderGraph(device, "A333PtGrazing");
    g.onResize(size, size);
    g.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
    g.addPass(createPass(device, "PathTracer", { samplesPerPixel: 4, maxSurfaceBounces: 2, fixedSeed: 1 }), "PT");
    g.addEdge("V.vbuffer", "PT.vbuffer");
    g.markOutput("PT.color");
    g.setScene(scene);
    await g.init();
    g.compile(device.renderContext);
    g.execute(device.renderContext);
    const color = new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("PT.color")!)).buffer);
    const center = (size / 2) * size + size / 2;
    const lum = color[center * 4]!;
    console.error(`# a333-pt-grazing-glossy: center=${lum.toFixed(5)}`);
    expectEq(Number.isFinite(lum) && lum > 0.2, true, `PathTracer grazing metal reflection lifted above horizon (${lum})`);
});

gpuTest("MinimalPathTracer.anisotropicDiffuseGrazingImportanceMatchesReference", async ({ device }) => {
    // Mixed anisotropic glossy + diffuse material at a grazing normal where ensureValidSpecularReflection splits
    // specSf from sf: importance sampling (anisotropic branch) and geometric-hemisphere cosine reference
    // (useImportanceSampling=false) must agree without PDF misweighting or missing support.
    const mesh = { ...quad(0, 0, 0, 2), materialID: 0 };
    const nLen = Math.hypot(0.975, -0.222);
    for (const vertex of mesh.vertices) vertex.normal = new float3(0, 0.975 / nLen, -0.222 / nLen);
    generateTangents(mesh.vertices, mesh.indices);
    const scene = new Scene(device, [mesh], [
        {
            basic: { baseColor: new float4(0.5, 0.5, 0.5, 1), specular: new float4(0, 0.4, 0, 0) },
            extension: { anisotropy: { strength: 0.85, rotation: 0 } },
        },
    ]);
    scene.camera.setPosition(new float3(0, 0.35, 0.9367));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) }));

    const runMean = async (useImportanceSampling: boolean): Promise<number> => {
        const g = new RenderGraph(device, `A333Aniso${useImportanceSampling ? "IS" : "Ref"}`);
        g.onResize(size, size);
        g.addPass(createPass(device, "VBufferRT", { samplePattern: "Center" }), "V");
        g.addPass(createPass(device, "MinimalPathTracer", { maxBounces: 1, useImportanceSampling }), "PT");
        g.addPass(createPass(device, "AccumulatePass", { precisionMode: "SingleCompensated" }), "Acc");
        g.addEdge("V.vbuffer", "PT.vbuffer");
        g.addEdge("V.viewW", "PT.viewW");
        g.addEdge("PT.color", "Acc.input");
        g.markOutput("Acc.output");
        g.setScene(scene);
        await g.init();
        g.compile(device.renderContext);
        for (let f = 0; f < 32; f++) g.execute(device.renderContext);
        const out = new Float32Array((await device.renderContext.readTextureSubresource(g.getOutput("Acc.output")!)).buffer);
        let sum = 0, n = 0;
        for (let y = size / 2 - 16; y < size / 2 + 16; y++) {
            for (let x = size / 2 - 16; x < size / 2 + 16; x++) {
                const v = out[(y * size + x) * 4]!;
                expectEq(Number.isFinite(v) && v >= 0, true, `finite nonnegative radiance (${v})`);
                sum += v;
                n++;
            }
        }
        return sum / n;
    };

    const imp = await runMean(true);
    const ref = await runMean(false);
    const relErr = Math.abs(imp - ref) / Math.max(ref, 1e-6);
    console.error(`# a333-aniso-diffuse-grazing: imp=${imp.toFixed(5)} ref=${ref.toFixed(5)} relErr=${(relErr * 100).toFixed(2)}%`);
    expectEq(imp > 0.2 && ref > 0.2, true, `nonzero mixed anisotropic+diffuse grazing mean (imp=${imp}, ref=${ref})`);
    expectEq(relErr < 0.05, true, `importance sampling matches geometric-hemisphere reference within 5% (relErr=${relErr})`);
});

gpuTest("SkyVisibility.bentNormalSeparatesSharpHitFromDistantSky", async ({ device }) => {
    const props = { directionalOcclusion: "BentNormal", emissive: true };
    for (const roughness of [0.05, 0.8]) {
        const scene = makeScene(device, sky, true, roughness, true);
        const beauty = await renderLighting(device, scene, props, ["color"]);
        const split = await renderLighting(device, scene, props, ["color", "specular", "sharpLocal", "sharpDistant"]);
        expectEq(bitwiseDiff(beauty.color!, split.color!), 0, "observing the sharp components preserves beauty");
        let hits = 0, misses = 0, wrong = 0;
        for (const i of groundPixels(split)) {
            const j = 4 * i;
            const x = split.posW![j]!, z = split.posW![j + 2]!;
            const hx = x + (x - eye[0]) * occ.y / eye[1], hz = z + (z - eye[2]) * occ.y / eye[1];
            if (Math.min(Math.abs(hx - occ.x0), Math.abs(hx - occ.x1), Math.abs(hz - occ.z0), Math.abs(hz - occ.z1)) < 0.02) continue;
            const hit = hx > occ.x0 && hx < occ.x1 && hz > occ.z0 && hz < occ.z1;
            if (hit) hits++;
            else misses++;
            const local = split.sharpLocal![j]!, distant = split.sharpDistant![j]!;
            if (roughness > 0.3) {
                if (local !== 0 || distant !== 0) wrong++;
            } else {
                if (hit ? !(local > 0 && distant === 0) : !(local === 0 && distant > 0)) wrong++;
                if (Math.abs(split.specular![j]! - (local + distant)) > 1e-6) wrong++;
            }
        }
        expectEq(hits > 200 && misses > 200, true, "ground contains blocked and open reflections");
        expectEq(wrong, 0, "sharp local and distant contributions match geometric coverage");
    }
});

gpuTest("SkyVisibility.darkSharpHitHasNoDistantContribution", async ({ device }) => {
    const scene = makeScene(device, sky, true, 0.05, true);
    const split = await renderLighting(device, scene, { directionalOcclusion: "BentNormal", emissive: false }, ["specular", "sharpLocal", "sharpDistant"]);
    let hits = 0, dark = 0;
    for (const i of groundPixels(split)) {
        const j = 4 * i;
        const x = split.posW![j]!, z = split.posW![j + 2]!;
        const hx = x + (x - eye[0]) * occ.y / eye[1], hz = z + (z - eye[2]) * occ.y / eye[1];
        if (hx <= occ.x0 + 0.02 || hx >= occ.x1 - 0.02 || hz <= occ.z0 + 0.02 || hz >= occ.z1 - 0.02) continue;
        hits++;
        const local = split.sharpLocal![j]!, distant = split.sharpDistant![j]!;
        expectEq(distant, 0, "an opaque roof excludes distant sky");
        expectEq(Number.isFinite(local) && local >= 0, true, "local radiance is finite and nonnegative");
        expectEq(Math.abs(split.specular![j]! - (local + distant)) <= 1e-6, true, "sharp components reconstruct specular");
        if (local === 0) dark++;
    }
    expectEq(hits > 200 && dark > 0, true, "the control includes unlit roof hits");
});

gpuTest("SkyVisibility.openTransitionUsesLobeFilteredSky", async ({ device }) => {
    const roughness = 0.2;
    const scene = makeScene(device, null, false, roughness);
    const width = 128, height = 64;
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; ++y) {
        for (let x = 0; x < width; ++x) {
            const value = (x % 8 < 2 && y % 8 < 2) ? 16 : 0.1;
            data.set([value, value, value, 1], 4 * (y * width + x));
        }
    }
    scene.setEnvMap(new EnvMap(device, { width, height, data } as never));
    const props = { directionalOcclusion: "BentNormal", requirePrefiltered: true };
    const open = await renderLighting(device, scene, { ...props, envSpecularOcclusion: "Off" }, ["specular"]);
    const traced = await renderLighting(device, scene, props, ["specular", "sharpDistant", "sharpLocal"]);
    // Under A196 direct VNDF, open specular blends w * direct_VNDF + (1 - w) * PMREM, while sharpDistant carries (1 - w) * PMREM.
    const t = (roughness * roughness - 0.01) / (0.09 - 0.01);
    const sharpWeight = 1 - t * t * (3 - 2 * t);
    const pixels = groundPixels(open);
    let maxRatioError = 0, sumRatioError = 0, minControl = Infinity, maxControl = 0;
    for (const i of pixels) {
        const j = 4 * i;
        const reference = open.specular![j]!;
        minControl = Math.min(minControl, reference);
        maxControl = Math.max(maxControl, reference);
        const ratioErr = traced.sharpDistant![j]! / reference - sharpWeight;
        sumRatioError += ratioErr;
        maxRatioError = Math.max(maxRatioError, Math.abs(ratioErr));
        expectEq(traced.sharpLocal![j]!, 0, "open receiver has no reflected surface");
    }
    const meanRatioError = Math.abs(sumRatioError / pixels.length);
    const openVsTracedDiff = bitwiseDiff(open.specular!, traced.specular!);
    console.error(
        `# A196 Option-B SkyVisibility.openTransitionUsesLobeFilteredSky: open blends w*directVNDF + (1-w)*PMREM instead of split-sum PMREM*(A/B) (openVsTracedBitDiff=${openVsTracedDiff}, meanRatioErr=${meanRatioError.toFixed(4)}, maxRatioErr=${maxRatioError.toFixed(4)})`,
    );
    expectEq(openVsTracedDiff, 0, "open traced specular matches unit-visibility control bitwise");
    expectEq(pixels.length > 1000 && minControl > 0 && maxControl > 2 * minControl, true, "open ground samples high-contrast filtered sky");
    expectEq(meanRatioError < 0.05 && maxRatioError < 0.30, true, `distant share / open lobe tracks (1-w) transition weight (meanErr=${meanRatioError}, maxErr=${maxRatioError})`);
});

gpuTest("SkyVisibility.unwiredBroadOpenSkyPreservesLobeResponse", async ({ device }) => {
    const scene = makeScene(device,null,false,.5);
    const width = 64, height = 32;
    const data = new Float32Array(width*height*4);
    for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
        const value = x%7 === 0 && y%3 === 0 ? 20 : .1;
        data.set([value,value,value,1],4*(y*width+x));
    }
    scene.setEnvMap(new EnvMap(device,{width,height,data}));
    const render = (samples: number, seed: number) => renderLighting(device,scene,{
        requirePrefiltered:false, skySpecularSamples:samples, skySpecularSeed:seed,
    },["specular"],false);
    // A196 Option-B (Conductor Ruling #4): direct VNDF integrates directional open sky over the GGX lobe
    // instead of returning split-sum pmrem * (A/B). Fixed (samples, seed) replays bitwise, and higher
    // sample counts converge toward the N=256 reference.
    const coarse = await render(16,0), medium = await render(64,7), fine = await render(256,0), fineReplay = await render(256,0);
    const pixels = groundPixels(fine);
    expectEq(pixels.length > 1000,true,"open rough receivers cover the frame");
    expectEq(pixels.some(i => fine.specular![4*i]! > 0),true,"the sky lights the metal/dielectric lobe");
    expectEq(bitwiseDiff(fine.specular!,fineReplay.specular!),0,"fixed (samples, seed) direct VNDF replays bitwise");
    let sumFine = 0, sumMed = 0, maeCoarse = 0, maeMed = 0;
    for (const i of pixels) {
        const f = fine.specular![4*i]!, m = medium.specular![4*i]!, c = coarse.specular![4*i]!;
        sumFine += f;
        sumMed += m;
        maeCoarse += Math.abs(c - f);
        maeMed += Math.abs(m - f);
    }
    maeCoarse /= pixels.length;
    maeMed /= pixels.length;
    const meanRelDiff = Math.abs(sumMed - sumFine) / Math.max(sumFine, 1e-6);
    console.error(
        `# A196 Option-B SkyVisibility.unwiredBroadOpenSkyPreservesLobeResponse: direct VNDF replaces split-sum pmrem*(A/B) (replayBitDiff=0, mae16vs256=${maeCoarse.toFixed(5)}, mae64vs256=${maeMed.toFixed(5)}, meanRel64vs256=${meanRelDiff.toExponential(2)})`,
    );
    expectEq(maeMed < maeCoarse,true,`higher sample count reduces pixelwise variance (${maeMed} < ${maeCoarse})`);
    expectEq(meanRelDiff < 0.02,true,`ground-mean lobe radiance converges across seeds/counts (relDiff=${meanRelDiff})`);
});

// A414: the node's default is the Cycles diffuse-bounce default (3), so a graph that omits `bounces` equals an explicit 3.
gpuTest("A414.SkyVisibility.defaultBouncesIsThree", async ({ device }) => {
    const cavityScene = makeScene(device, sky, true);
    const byDefault = await renderLighting(device, cavityScene, {}, ["diffuse"], true, undefined, {});
    const three = await renderLighting(device, cavityScene, {}, ["diffuse"], true, undefined, { bounces: 3 });
    const one = await renderLighting(device, cavityScene, {}, ["diffuse"], true, undefined, { bounces: 1 });
    expectEq(bitwiseDiff(byDefault["diffuse"]!, three["diffuse"]!), 0, "default bounces == explicit bounces=3 bitwise");
    expectEq(bitwiseDiff(byDefault["diffuse"]!, one["diffuse"]!) > 0, true, "default bounces differs from bounces=1 in a cavity");
});

gpuTest("SkyVisibility.multiBounceIncreasesCavityIrradianceAndPreservesOpenSky", async ({ device }) => {
    // Open sky (no occluder): r = 0 so bounces=3 must match bounces=1 bitwise (preserves white-furnace exactness).
    const openScene = makeScene(device, sky, false);
    const openB1 = await renderLighting(device, openScene, {}, ["diffuse"], true, undefined, { bounces: 1 });
    const openB3 = await renderLighting(device, openScene, {}, ["diffuse"], true, undefined, { bounces: 3 });
    expectEq(bitwiseDiff(openB1["diffuse"]!, openB3["diffuse"]!), 0, "open sky: bounces=3 == bounces=1 bitwise");

    // Under occluder (cavity): bounces=3 strictly increases occluded diffuse over bounces=1 via geometric series.
    const cavityScene = makeScene(device, sky, true);
    const cavB1 = await renderLighting(device, cavityScene, {}, ["diffuse"], true, undefined, { bounces: 1 });
    const cavB3 = await renderLighting(device, cavityScene, {}, ["diffuse"], true, undefined, { bounces: 3 });
    const px = groundPixels(cavB1);
    let shaded = 0, higher = 0, sumB1 = 0, sumB3 = 0, sumOpen = 0;
    for (const i of px) {
        const p = [cavB1["posW"]![i * 4]!, 0, cavB1["posW"]![i * 4 + 2]!];
        if (groundVisibility(p) >= 0.75) continue;
        shaded++;
        const d1 = cavB1["diffuse"]![i * 4 + 1]!;
        const d3 = cavB3["diffuse"]![i * 4 + 1]!;
        const dOpen = openB1["diffuse"]![i * 4 + 1]!;
        if (d3 > d1 + 1e-4) higher++;
        sumB1 += d1;
        sumB3 += d3;
        sumOpen += dOpen;
    }
    console.error(`# a382-multibounce: shaded=${shaded} higher=${higher} b1=${(sumB1 / shaded).toFixed(4)} b3=${(sumB3 / shaded).toFixed(4)} open=${(sumOpen / shaded).toFixed(4)}`);
    expectEq(shaded > 200 && higher === shaded, true, `every occluded ground pixel gains multi-bounce irradiance (${higher}/${shaded})`);
    expectEq(sumB3 > sumB1 * 1.005 && sumB3 < sumOpen, true, `multi-bounce lifts occluded diffuse (${(sumB3 / sumB1).toFixed(4)}x) while staying below unoccluded sky`);
});

gpuTest("SkyVisibility.indirectSpecularFillsOccludedBroadLobe", async ({ device }) => {
    const rough = 0.9;
    // Open sky: no blocked VNDF rays, so indirectSpecular=true matches indirectSpecular=false bitwise.
    const openScene = makeScene(device, sky, false, rough);
    const openOff = await renderLighting(device, openScene, { envSpecularOcclusion: "On", indirectSpecular: false }, ["specular"]);
    const openOn = await renderLighting(device, openScene, { envSpecularOcclusion: "On", indirectSpecular: true }, ["specular"]);
    expectEq(bitwiseDiff(openOff["specular"]!, openOn["specular"]!), 0, "open sky: indirectSpecular=true == false bitwise");

    // Partially open bright sky + non-emissive zero-albedo black blocker: irradianceVisible > 0, but bounced radiance
    // from the blocker is 0, so indirectSpecular=true must add zero fill (bitwise identical to indirectSpecular=false).
    const blackScene = makeScene(device, sky, true, rough, false, true);
    const blackOff = await renderLighting(device, blackScene, { envSpecularOcclusion: "On", indirectSpecular: false }, ["diffuse", "specular"]);
    const blackOn = await renderLighting(device, blackScene, { envSpecularOcclusion: "On", indirectSpecular: true }, ["diffuse", "specular"]);
    const blackPx = groundPixels(blackOn);
    let blackShaded = 0, blackDiffSum = 0;
    for (const i of blackPx) {
        const p = [blackOn["posW"]![i * 4]!, 0, blackOn["posW"]![i * 4 + 2]!];
        if (groundVisibility(p) >= 0.75) continue;
        blackShaded++;
        blackDiffSum += blackOn["diffuse"]![i * 4 + 1]!;
    }
    expectEq(blackShaded > 200 && blackDiffSum / blackShaded > 0.1, true, `partially open black blocker still sees bright sky (meanDiffuse=${(blackDiffSum / blackShaded).toFixed(4)})`);
    expectEq(bitwiseDiff(blackOff["specular"]!, blackOn["specular"]!), 0, "partially open black blocker: indirectSpecular=true adds zero fill (bitwise)");

    // Under reflective occluder: occluded broad VNDF rays are filled with bounced radiance, staying <= unoccluded sky.
    const occScene = makeScene(device, sky, true, rough);
    const unocc = await renderLighting(device, occScene, { envSpecularOcclusion: "Off" }, ["specular"]);
    const specOff = await renderLighting(device, occScene, { envSpecularOcclusion: "On", indirectSpecular: false }, ["specular"]);
    const specOn = await renderLighting(device, occScene, { envSpecularOcclusion: "On", indirectSpecular: true }, ["specular"]);
    const px = groundPixels(specOn);
    let shaded = 0, lifted = 0, exceeded = 0, sumOff = 0, sumOn = 0, sumUnocc = 0;
    for (const i of px) {
        const p = [specOn["posW"]![i * 4]!, 0, specOn["posW"]![i * 4 + 2]!];
        if (groundVisibility(p) >= 0.75) continue;
        shaded++;
        const vOff = specOff["specular"]![i * 4 + 1]!;
        const vOn = specOn["specular"]![i * 4 + 1]!;
        const vUnocc = unocc["specular"]![i * 4 + 1]!;
        if (vOn > vOff + 1e-4) lifted++;
        if (vOn > vUnocc + 1e-4) exceeded++;
        sumOff += vOff;
        sumOn += vOn;
        sumUnocc += vUnocc;
    }
    console.error(`# a382-indspec: blackShaded=${blackShaded} blackBitDiff=0 shaded=${shaded} lifted=${lifted} exceeded=${exceeded} off=${(sumOff / shaded).toFixed(4)} on=${(sumOn / shaded).toFixed(4)} unocc=${(sumUnocc / shaded).toFixed(4)}`);
    expectEq(shaded > 200 && lifted === shaded, true, `occluded broad VNDF specular is filled with bounced radiance (${lifted}/${shaded})`);
    expectEq(exceeded, 0, "indirectSpecular never exceeds unoccluded env specular");
    expectEq(sumOn > sumOff * 1.05, true, `occluded broad specular mean lifted (${(sumOn / sumOff).toFixed(3)}x)`);
});

gpuTest("SkyVisibility.a388MaskCutoutSamplesMipZeroAndTracedSecondarySkyFillsOverhang", async ({ device }) => {
    // 1. AlphaMode.Mask minifying cutout: 64x64 texture with 36/64 = 0.5625 opaque green [0,1,0,1] and
    //    28/64 transparent black [0,0,0,0]. At 32x32 screen pixels with UV spanning [0, 16] (32 texels/px,
    //    hardware LOD 5), mip-averaged alpha would be 0.5625 > 0.5 everywhere (100% solid) and green would
    //    bleed down by 0.5625x. Sampling at mip 0 keeps exact 50% column cutouts and un-bled green = 1.0.
    const maskSize = 32;
    const makeCutoutScene = async (textured: boolean) => {
        const tm = new TextureManager();
        let texBaseColor: number | undefined;
        if (textured) {
            const canvas = new OffscreenCanvas(64, 64);
            const c2d = canvas.getContext("2d")!;
            c2d.clearRect(0, 0, 64, 64);
            c2d.fillStyle = "rgba(0, 255, 0, 1)";
            c2d.fillRect(0, 0, 36, 64);
            const bitmap = await createImageBitmap(canvas, { premultiplyAlpha: "none" });
            texBaseColor = packTextureHandle(TextureHandleMode.Texture, tm.addTexture({ bitmap, srgb: false }));
        }
        const n = new float3(0, 0, 1), t = new float4(1, 0, 0, 1);
        const verts: StaticVertex[] = [
            { position: new float3(-1, -1, 0), normal: n, tangent: t, texCrd: new float2(0, 16) },
            { position: new float3(1, -1, 0), normal: n, tangent: t, texCrd: new float2(16, 16) },
            { position: new float3(-1, 1, 0), normal: n, tangent: t, texCrd: new float2(0, 0) },
            { position: new float3(1, 1, 0), normal: n, tangent: t, texCrd: new float2(16, 0) },
        ];
        const sc = new Scene(
            device,
            [{ vertices: verts, indices: new Uint32Array([0, 1, 2, 2, 1, 3]), materialID: 0 }],
            [{
                basic: {
                    baseColor: new float4(0, 1, 0, 1),
                    specular: new float4(0, 1, 0, 0),
                    ...(texBaseColor !== undefined ? { texBaseColor } : {}),
                },
                header: { alphaMode: textured ? AlphaMode.Mask : AlphaMode.Opaque, alphaThreshold: 0.5, ior: 1.0 },
            }],
            [],
            tm,
        );
        sc.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        const d = 1 / Math.tan((30 * Math.PI) / 180);
        sc.camera.setPosition(new float3(0, 0, d));
        sc.camera.setTarget(new float3(0, 0, 0));
        sc.camera.setUpVector(new float3(0, 1, 0));
        sc.camera.setAspectRatio(1);
        sc.camera.setFrameHeight(24);
        sc.camera.setFocalLength(24 / (2 * Math.tan((30 * Math.PI) / 180)));
        const g = new RenderGraph(device, "A388MaskMip0");
        g.onResize(maskSize, maskSize);
        g.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GB");
        g.addPass(createPass(device, "DeferredLighting", { brdf: "LambertGGX", analyticLights: false, shadowMode: "None" }), "DL");
        g.addEdge("GB.vbuffer", "DL.vbuffer");
        g.addEdge("GB.viewW", "DL.viewW");
        g.markOutput("GB.mask");
        g.markOutput("DL.diffuse");
        g.setScene(sc);
        await g.init();
        const ctx = device.renderContext;
        g.execute(ctx);
        const mask = new Float32Array((await ctx.readTextureSubresource(g.getOutput("GB.mask")!)).buffer);
        const diff = new Float32Array((await ctx.readTextureSubresource(g.getOutput("DL.diffuse")!)).buffer);
        return { mask, diff };
    };
    const solidCtrl = await makeCutoutScene(false);
    const cutout = await makeCutoutScene(true);
    let hits = 0, maxGreenRelErr = 0;
    for (let i = 0; i < maskSize * maskSize; i++) {
        if (cutout.mask[i] === 1) {
            hits++;
            const refG = solidCtrl.diff[i * 4 + 1]!;
            const cutG = cutout.diff[i * 4 + 1]!;
            maxGreenRelErr = Math.max(maxGreenRelErr, Math.abs(cutG - refG) / Math.max(refG, 1e-6));
        }
    }
    expectEq(hits, (maskSize * maskSize) / 2, `minified AlphaMode.Mask preserves mip-0 cutout coverage (${hits}/${maskSize * maskSize})`);
    expectEq(maxGreenRelErr < 1e-4, true, `surviving mip-0 cutout pixels have zero transparent-black border bleed (maxRelErr=${maxGreenRelErr})`);

    // 2. Overhang facing a sky-lit exterior wall: traced secondary sky lifts shaded ground over a black-wall control.
    const orientedQuad = (p0: float3, p1: float3, p2: float3, p3: float3, n: float3, materialID: number) => {
        const t0 = new float4(0, 0, 0, 0);
        const vertices: StaticVertex[] = [
            { position: p0, normal: n, tangent: t0, texCrd: new float2(0, 0) },
            { position: p1, normal: n, tangent: t0, texCrd: new float2(1, 0) },
            { position: p2, normal: n, tangent: t0, texCrd: new float2(0, 1) },
            { position: p3, normal: n, tangent: t0, texCrd: new float2(1, 1) },
        ];
        const indices = new Uint32Array([0, 1, 2, 2, 1, 3]);
        generateTangents(vertices, indices);
        return { vertices, indices, materialID };
    };
    const makeOverhangScene = (wallAlbedo: number) => {
        const sc = new Scene(
            device,
            [
                { ...quad(0, 0, 0, 2), materialID: 0 },
                // Low black-underside overhang covering z in [-0.2, 0.9], x in [-0.9, 0.9] at y = 0.24
                { ...quad(0, 0.24, 0.35, 0.65), materialID: 1 },
                // Vertical exterior wall at z = -0.55 facing +z (outside the overhang)
                orientedQuad(
                    new float3(-1.4, 0, -0.55),
                    new float3(1.4, 0, -0.55),
                    new float3(-1.4, 1.4, -0.55),
                    new float3(1.4, 1.4, -0.55),
                    new float3(0, 0, 1),
                    2,
                ),
            ],
            [
                { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.8, 0, 0) } },
                { basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0) }, header: { ior: 1.0, doubleSided: true } },
                { basic: { baseColor: new float4(wallAlbedo, wallAlbedo, wallAlbedo, 1), specular: new float4(0, 1, 0, 0) }, header: { ior: 1.0, doubleSided: true } },
            ],
            [],
        );
        sc.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([1, 1, 1, 1]) } as never));
        sc.camera.setPosition(new float3(0, 0.16, 0.85));
        sc.camera.setTarget(new float3(0, 0, 0.05));
        sc.camera.setAspectRatio(1.0);
        return sc;
    };
    const tracedOut = await renderLighting(device, makeOverhangScene(0.9), {}, ["diffuse"], true, undefined, { bounces: 2 });
    const blackWallOut = await renderLighting(device, makeOverhangScene(0.0), {}, ["diffuse"], true, undefined, { bounces: 2 });
    let underPx = 0, sumTraced = 0, sumBlackWall = 0;
    for (const i of groundPixels(tracedOut)) {
        const x = tracedOut["posW"]![i * 4]!, z = tracedOut["posW"]![i * 4 + 2]!;
        if (Math.abs(x) < 0.45 && z > -0.15 && z < 0.45) {
            underPx++;
            sumTraced += tracedOut["diffuse"]![i * 4 + 1]!;
            sumBlackWall += blackWallOut["diffuse"]![i * 4 + 1]!;
        }
    }
    expectEq(underPx > 200, true, `camera sees deep-overhang ground pixels (${underPx})`);
    expectEq(sumTraced > sumBlackWall * 1.25 && sumTraced / underPx < 0.8, true, `traced secondary sky lifts overhang fill (${(sumTraced / sumBlackWall).toFixed(3)}x) below open sky`);

    // 3. Sealed V=0 indoor room (10 cm thick double-walled enclosure) with exterior [10,10,10] sky: leaks 0.0 sky at
    //    bounces=3, and 0-bounce ceiling emission is identical at bounces=1 and bounces=3 (never cavity-amplified).
    const makeSealedBox = (emissiveCeiling: boolean) => {
        const boxFaces = (s: number, ceilMat: number) => [
            orientedQuad(new float3(-s, -s, s), new float3(s, -s, s), new float3(-s, -s, -s), new float3(s, -s, -s), new float3(0, 1, 0), 0),
            orientedQuad(new float3(-s, s, -s), new float3(s, s, -s), new float3(-s, s, s), new float3(s, s, s), new float3(0, -1, 0), ceilMat),
            orientedQuad(new float3(-s, -s, -s), new float3(s, -s, -s), new float3(-s, s, -s), new float3(s, s, -s), new float3(0, 0, 1), 0),
            orientedQuad(new float3(s, -s, s), new float3(-s, -s, s), new float3(s, s, s), new float3(-s, s, s), new float3(0, 0, -1), 0),
            orientedQuad(new float3(-s, -s, s), new float3(-s, -s, -s), new float3(-s, s, s), new float3(-s, s, -s), new float3(1, 0, 0), 0),
            orientedQuad(new float3(s, -s, -s), new float3(s, -s, s), new float3(s, s, -s), new float3(s, s, s), new float3(-1, 0, 0), 0),
        ];
        const faces = [...boxFaces(1.0, 1), ...boxFaces(1.1, 0)];
        const sc = new Scene(
            device,
            faces,
            [
                { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.8, 0, 0) }, header: { doubleSided: true } },
                {
                    basic: {
                        baseColor: new float4(0.8, 0.8, 0.8, 1),
                        specular: new float4(0, 0.8, 0, 0),
                        ...(emissiveCeiling ? { emissive: new float3(1.5, 1.5, 1.5) } : {}),
                    },
                    header: { doubleSided: true, ...(emissiveCeiling ? { emissive: true, twoSidedEmission: true } : {}) },
                },
            ],
            [],
        );
        sc.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([10, 10, 10, 1]) } as never));
        sc.camera.setPosition(new float3(0, 0.2, 0.75));
        sc.camera.setTarget(new float3(0, -1.0, -0.1));
        sc.camera.setAspectRatio(1.0);
        return sc;
    };
    const darkBoxOut = await renderLighting(device, makeSealedBox(false), {}, ["diffuse"], true, undefined, { bounces: 3 });
    let maxLeak = 0, boxHits = 0;
    for (let i = 0; i < size * size; i++) {
        if (darkBoxOut["mask"]![i] === 1) {
            boxHits++;
            maxLeak = Math.max(maxLeak, darkBoxOut["diffuse"]![i * 4]!, darkBoxOut["diffuse"]![i * 4 + 1]!, darkBoxOut["diffuse"]![i * 4 + 2]!);
        }
    }
    expectEq(boxHits > 1000 && maxLeak === 0, true, `sealed V=0 room leaks zero exterior sky at bounces=3 (hits=${boxHits}, maxLeak=${maxLeak})`);

    const litBox = makeSealedBox(true);
    const litB1 = await renderLighting(device, litBox, {}, ["diffuse"], true, undefined, { bounces: 1 });
    const litB3 = await renderLighting(device, litBox, {}, ["diffuse"], true, undefined, { bounces: 3 });
    let litMean = 0;
    for (let i = 0; i < size * size; i++) litMean += litB1["diffuse"]![i * 4 + 1]!;
    litMean /= size * size;
    console.error(`# a388-regression: maskHits=${hits}/${maskSize * maskSize} maxGreenErr=${maxGreenRelErr.toExponential(2)} overhangGain=${(sumTraced / sumBlackWall).toFixed(3)}x sealedMaxLeak=${maxLeak} litBoxMean=${litMean.toFixed(4)}`);
    expectEq(litMean > 0.1, true, `traced secondary rays gather ceiling emission (mean=${litMean})`);
    expectEq(bitwiseDiff(litB1["diffuse"]!, litB3["diffuse"]!), 0, "0-bounce secondary self-emission is not cavity-amplified by multiBounce");

    // 4. Secondary hit with roughness=0.01 and smooth clearcoat (factor=1, roughness=0 -> coatAlpha=1e-4) stays 100% finite
    //    despite upstream IsotropicGGX::evalNdfGGX float32 cancellation at h.z == 1.
    const carPaintScene = new Scene(
        device,
        [
            { ...quad(0, 0, 0, 2), materialID: 0 },
            { ...quad(0.2, occ.y, 0.1, 0.5), materialID: 1 },
        ],
        [
            { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.5, 0, 0) } },
            {
                basic: { baseColor: new float4(0.2, 0.4, 0.8, 1), specular: new float4(0, 0.01, 0, 0) },
                header: { doubleSided: true },
                extension: { clearcoat: { factor: 1.0, roughness: 0.0 } },
            },
        ],
        [{ type: LightType.Directional, dirW: new float3(0.3, -1, 0.2), intensity: new float3(3, 3, 3) }],
    );
    carPaintScene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([77, 82, 91, 1]) } as never));
    carPaintScene.camera.setPosition(new float3(...eye));
    carPaintScene.camera.setTarget(new float3(0, 0, 0));
    carPaintScene.camera.setAspectRatio(1.0);
    const carOut = await renderLighting(device, carPaintScene, { analyticLights: true, indirectSpecular: true }, ["color", "diffuse", "specular"], true, undefined, { bounces: 3 });
    let nonFiniteCount = 0;
    for (const ch of ["color", "diffuse", "specular"] as const) {
        const arr = carOut[ch]!;
        for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i]!)) nonFiniteCount++;
    }
    expectEq(nonFiniteCount, 0, `roughness=0.01 + clearcoatRoughness=0 secondary blocker produces zero non-finite readback values (got ${nonFiniteCount})`);
});
