/**
 * A1c (always on since the 12-01 landing; the stack/6 flag backFaceShadingNormal is gone): back faces against the
 * Blender/Cycles rule. Every test here runs the default DeferredLighting and fails on main ee985a26 (A1c off there).
 *
 * Oracle: Cycles 4.4.3 `kernel/geom/shader_data.h` (shader_setup_from_ray) reverses N and Ng on every geometric back face
 * (dot(Ng, wi) < 0), with no exception for interpolated normals that already face the viewer. Reflection then only sees
 * the oriented-Ng hemisphere. DEV fixture a1cquads vs Blender COMPAT (NEMO 8969738,
 * reports/v2r/2026-11-30-engine-lighting/a1cmech/A1C-MECHANISM-20261130.md):
 *  - quads whose normals agree with the winding shade the same from both sides (Q0/Q2: 0.82 lit);
 *  - quads whose normals oppose the winding are black from both sides (Q1/Q3: 0.004-0.006).
 * One panel per render, double-sided grey, roughness 0.6. Winding +1 = counter-clockwise seen from +Z.
 */
import { EnvMap, LightType, Scene, TextureManager, float2, float3, float4, type Device, type SceneMaterialDesc } from "@web-falcor/falcor";
import { buildGltfMaterials, type GltfMaterialInput } from "../../../packages/falcor/src/Scene/Importer/GltfMaterialTextures.js";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph } from "./fx-helpers.js";
import { readOutput } from "./gltf-finite-read.js";

const kSize = 64;
const kCenter = ((kSize / 2) * kSize + kSize / 2) * 4;
const kGrey: GltfMaterialInput = { pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 0.6 }, doubleSided: true };
const luminance = (c: readonly number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!;

/** A 2x2 panel in z = 0. winding +1: front face +Z; -1: front face -Z. nz: the authored vertex normal's z. */
function panel(winding: 1 | -1, nz: 1 | -1) {
    return {
        materialID: 0,
        vertices: [new float3(-1, -1, 0), new float3(1, -1, 0), new float3(1, 1, 0), new float3(-1, 1, 0)].map((position, index) => ({
            position,
            normal: new float3(0, 0, nz),
            tangent: new float4(1, 0, 0, 1),
            texCrd: new float2(index === 1 || index === 2 ? 1 : 0, index >= 2 ? 1 : 0),
        })),
        indices: new Uint32Array(winding > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]),
    };
}

type View = { winding: 1 | -1; nz: 1 | -1; side: 1 | -1; sun: number; sky: number; skyVisibility?: boolean };

/** Production DeferredLighting (LambertGGX, ShadowMap), linear Light.color. Camera on `side` (+Z or -Z), sun from that side. */
async function render(device: Device, materials: SceneMaterialDesc[], manager: TextureManager, v: View, all = false): Promise<number[]> {
    const sun = { type: LightType.Directional, dirW: new float3(0.2, -0.3, -v.side), intensity: new float3(v.sun, v.sun, v.sun) };
    const scene = new Scene(device, [panel(v.winding, v.nz)], materials, [sun], manager);
    scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([v.sky, v.sky, v.sky, 1]) } as never));
    scene.camera.setPosition(new float3(0.5, 1, 3 * v.side));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setAspectRatio(1);
    const passes: [string, string, Record<string, unknown>?][] = [
        ["CascadedShadowMap", "CSM"],
        ...(v.skyVisibility ? ([["SkyVisibility", "SkyVis", { brdf: "LambertGGX" }]] as [string, string, Record<string, unknown>][]) : []),
        ["DeferredLighting", "Light", { brdf: "LambertGGX", shadowMode: "ShadowMap", envSpecularOcclusion: "Auto" }],
    ];
    const edges: [string, string][] = [
        ["G.vbuffer", "Light.vbuffer"],
        ["G.viewW", "Light.viewW"],
        ["CSM.shadowMap", "Light.shadowMap"],
        ...(v.skyVisibility
            ? ([
                  ["G.vbuffer", "SkyVis.vbuffer"],
                  ["G.viewW", "SkyVis.viewW"],
                  ["SkyVis.skyIndirect", "Light.skyIndirect"],
              ] as [string, string][])
            : []),
    ];
    const graph = buildGraph(device, scene, passes, edges, ["Light.color"], kSize, kSize);
    graph.execute(device.renderContext);
    const color = await readOutput(device, graph, "Light.color");
    return all ? Array.from(color) : [color[kCenter]!, color[kCenter + 1]!, color[kCenter + 2]!];
}

async function greyMaterials() {
    const manager = new TextureManager();
    return { manager, materials: await buildGltfMaterials([kGrey], [], manager) };
}

gpuTest("A1cQuads.consistentBackFaceShadesLikeFront", async ({ device }) => {
    // Q2 (winding and normals -Z) seen from +Z is a geometric back face whose normal agrees with the winding: with the
    // default DeferredLighting it shades exactly like Q0 (winding and normals +Z) seen from the front, sun and sky as for
    // Q0. Fails on main ee985a26 (A1c off: the -Z normal gets no direct light).
    const { manager, materials } = await greyMaterials();
    // Both with the SH ambient and with the SkyVisibility module (the same rule must hold for the env transport).
    for (const skyVisibility of [false, true])
        for (const [sun, sky] of [[3, 0.5], [3, 0]] as const) {
            const front = await render(device, materials, manager, { winding: 1, nz: 1, side: 1, sun, sky, skyVisibility });
            const back = await render(device, materials, manager, { winding: -1, nz: -1, side: 1, sun, sky, skyVisibility });
            const tag = `skyVisibility ${skyVisibility} sun ${sun} sky ${sky}`;
            expectEq(luminance(front) > 0.05, true, `${tag}: lit Q0 front ${front} is not dark`);
            expectEq(Math.abs(luminance(back) - luminance(front)) <= 1e-3 + 1e-3 * luminance(front), true, `${tag}: Q2 back face ${back} shades like Q0 front ${front}`);
        }
});

gpuTest("A1cQuads.inconsistentNormalsGetNoDirectLight", async ({ device }) => {
    // Sun only (sky 0). Q1 (winding -Z, normals +Z) seen from +Z and Q3 (winding +Z, normals -Z) seen from -Z are back
    // faces; Cycles reverses their normals to face away from the viewer and the sun on the viewer's side gives nothing.
    // Fails on main ee985a26 (A1c off: the viewer-facing interpolated normal is lit as a front face).
    const { manager, materials } = await greyMaterials();
    const lit = luminance(await render(device, materials, manager, { winding: 1, nz: 1, side: 1, sun: 3, sky: 0 }));
    expectEq(lit > 0.05, true, `lit Q0 front ${lit} is not dark`);
    for (const [label, v] of [["Q1 from +Z", { winding: -1, nz: 1, side: 1 }], ["Q3 from -Z", { winding: 1, nz: -1, side: -1 }]] as const) {
        const c = await render(device, materials, manager, { ...v, sun: 3, sky: 0 });
        expectEq(luminance(c) <= 0.05 * lit, true, `${label}: ${c} must be black (<= 5 % of lit ${lit})`);
    }
});

gpuTest("A1cQuads.inconsistentNormalsAreBlackUnderTheSky", async ({ device }) => {
    // Uniform sky only (sun 0), both views of both inconsistent quads. Cycles gives 0.004-0.006 (DEV a1cquads); every
    // build up to stack/6-rc5 gives the full sky, because the env-SH ambient ignores the oriented face normal.
    // The SkyVisibility module samples around the flipped shading normal and rejects directions below the oriented
    // geometric face normal; this is the Cycles rule without a quad-specific ambient branch.
    const { manager, materials } = await greyMaterials();
    const lit = luminance(await render(device, materials, manager, { winding: 1, nz: 1, side: 1, sun: 0, sky: 0.5, skyVisibility: true }));
    expectEq(lit > 0.05, true, `sky-lit Q0 front ${lit} is not dark`);
    for (const winding of [1, -1] as const)
        for (const side of [1, -1] as const) {
            const c = await render(device, materials, manager, { winding, nz: winding === 1 ? -1 : 1, side, sun: 0, sky: 0.5, skyVisibility: true });
            expectEq(luminance(c) <= 0.05 * lit, true, `winding ${winding} side ${side}: ${c} must be black under the sky (<= 5 % of ${lit})`);
        }
});

gpuTest("A1cQuads.inconsistentMetalReflectsNoSky", async ({ device }) => {
    // 4aa52002, always on: the env specular lobe obeys the view hemisphere, as the direct GGX lobe and Cycles do. Smooth
    // metal (no diffuse), uniform sky only, the default DeferredLighting (SkyVisibility off). The inconsistent quads' flipped
    // normals face away from the viewer and reflect no sky (Cycles: black). Fails on main ee985a26 (A1c off: the
    // viewer-facing normal mirrors the sky) and on the flip without 4aa52002 (envBRDFApprox's grazing F90 at NoV = 0).
    const manager = new TextureManager();
    const metal: GltfMaterialInput = { pbrMetallicRoughness: { baseColorFactor: [0.9, 0.9, 0.9, 1], metallicFactor: 1, roughnessFactor: 0.3 }, doubleSided: true };
    const materials = await buildGltfMaterials([metal], [], manager);
    const lit = luminance(await render(device, materials, manager, { winding: 1, nz: 1, side: 1, sun: 0, sky: 0.5 }));
    expectEq(lit > 0.05, true, `sky-lit metal Q0 front ${lit} is not dark`);
    for (const [label, v] of [["Q1 from +Z", { winding: -1, nz: 1, side: 1 }], ["Q3 from -Z", { winding: 1, nz: -1, side: -1 }]] as const) {
        const c = await render(device, materials, manager, { ...v, sun: 0, sky: 0.5 });
        expectEq(luminance(c) <= 0.05 * lit, true, `${label}: metal ${c} must reflect no sky (<= 5 % of ${lit})`);
    }
});

gpuTest("A1cQuads.repeatsBitwise", async ({ device }) => {
    // A fresh graph repeats bitwise (cold1 = cold2), whole frame, for all four quads from both sides.
    const { manager, materials } = await greyMaterials();
    for (const [winding, nz] of [[1, 1], [-1, 1], [-1, -1], [1, -1]] as const)
        for (const side of [1, -1] as const) {
            const v = { winding, nz, side, sun: 3, sky: 0.5 } as const;
            const first = await render(device, materials, manager, v, true);
            const again = await render(device, materials, manager, v, true);
            const same = (a: number[], b: number[]) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
            expectEq(same(first, again), true, `winding ${winding} nz ${nz} side ${side}: cold1 == cold2`);
        }
});
