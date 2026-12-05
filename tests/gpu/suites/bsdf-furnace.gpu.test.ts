/**
 * A211 (P0-4 phase 2): white furnace for the unified StandardMaterial BSDF that the path tracer samples.
 *
 * White metals and white dielectrics (baseColor 1, opaque) must reflect all energy at every roughness, including
 * the delta (roughness 0) lobes: the Cycles Principled energy terms (multiscatter GGX, diffuse under the dielectric
 * layer weighted by 1 - E) close the gap single-scatter GGX leaves at high roughness. The estimator is the BSDF's own
 * importance sampler, E[sample().weight] = albedo, so it also exercises the lobe selection. Every non-delta sample's
 * weight must equal eval(wo) / evalPdf(wo) (sample/eval/pdf consistency).
 */

import { Buffer, ComputePass, MemoryType, ResourceBindFlags, initScripting, runSceneScript } from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";

const kRoughness = [0, 0.1, 0.25, 0.5, 0.75, 1];
const kCosThetas = [0.2, 0.5, 0.8, 1];
/** Threads per job: numthreads of WebFalcor/Debug/BsdfFurnace.cs.slang. */
const kThreads = 256;
const kSamplesPerThread = 512;
/** Furnace bound (A211 gate): within 2% of the incident energy. */
const kMaxFurnaceError = 0.02;


/** One quad per material; metals then dielectrics, in kRoughness order. */
function sceneScript(): string {
    const lines = ["quad = TriangleMesh.createQuad(float2(1.0, 1.0))"];
    for (const [kind, metallic] of [["metal", 1], ["dielectric", 0]] as const) {
        for (const [i, r] of kRoughness.entries()) {
            const name = `${kind}_${i}`;
            lines.push(
                `m = StandardMaterial('${name}')`,
                "m.baseColor = float4(1.0, 1.0, 1.0, 1.0)",
                `m.metallic = ${metallic}.0`,
                `m.roughness = ${r}`,
                "mesh = sceneBuilder.addTriangleMesh(quad, m)",
                `sceneBuilder.addMeshInstance(sceneBuilder.addNode('${name}', Transform()), mesh)`,
            );
        }
    }
    return lines.join("\n") + "\n";
}

gpuTest("BsdfFurnace.whiteOpaqueConservesEnergy", async ({ device }) => {
    await initScripting("/node_modules/pyodide");
    const scene = await runSceneScript(device, sceneScript(), "");
    const names: string[] = [];
    for (const kind of ["metal", "dielectric"]) for (let i = 0; i < kRoughness.length; i++) names.push(`${kind}_${i}`);
    expectEq(scene.getMaterialCount(), names.length, "one material per case");
    const byName = new Map(Array.from({ length: names.length }, (_, i) => [scene.getMaterial(i).name, i] as const));
    const ids = names.map((n) => byName.get(n)!);
    expectEq(ids.every((id) => id !== undefined), true, "every case's material is in the scene");

    const pass = ComputePass.create(device, { path: "WebFalcor/Debug/BsdfFurnace.cs.slang", csEntry: "main", defines: scene.getSceneDefines() });
    const storage = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
    const jobs = ids.length * kCosThetas.length;
    const cosBuf = new Buffer(device, { size: kCosThetas.length * 4, structSize: 4, bindFlags: storage, memoryType: MemoryType.DeviceLocal });
    cosBuf.setBlob(new Float32Array(kCosThetas));
    const resultBuf = new Buffer(device, { size: jobs * kThreads * 16, structSize: 16, bindFlags: storage, memoryType: MemoryType.DeviceLocal });
    const root = pass.getRootVar();
    scene.bindShaderData(root);
    const cb = root["CB"] as Record<string, unknown>;
    [cb["gMaterialCount"], cb["gCosCount"], cb["gSamples"]] = [ids.length, kCosThetas.length, kSamplesPerThread];
    [root["gCosThetas"], root["gResults"]] = [cosBuf, resultBuf];
    pass.execute(device.renderContext, kThreads, jobs);
    const r = new Float32Array((await device.renderContext.readBuffer(resultBuf)).buffer);

    let worstFurnace = 0;
    let worstConsistency = 0;
    for (let m = 0; m < ids.length; m++) {
        const id = ids[m]!;
        for (let c = 0; c < kCosThetas.length; c++) {
            const job = id * kCosThetas.length + c;
            const mean = [0, 0, 0];
            let consistency = 0;
            for (let t = 0; t < kThreads; t++) {
                const o = (job * kThreads + t) * 4;
                for (let k = 0; k < 3; k++) mean[k]! += r[o + k]! / kThreads;
                consistency = Math.max(consistency, r[o + 3]!);
            }
            const err = Math.max(...mean.map((v) => Math.abs(v - 1)));
            worstFurnace = Math.max(worstFurnace, err);
            worstConsistency = Math.max(worstConsistency, consistency);
            console.error(`# furnace ${names[m]} roughness=${kRoughness[m % kRoughness.length]} cos=${kCosThetas[c]} albedo=(${mean.map((v) => v.toFixed(4)).join(", ")}) err=${(err * 100).toFixed(2)}% sample-vs-eval=${consistency.toExponential(2)}`);
            expectEq(err < kMaxFurnaceError, true, `${names[m]} cos=${kCosThetas[c]}: white furnace within 2% (albedo ${mean.map((v) => v.toFixed(4)).join(", ")})`);
        }
    }
    console.error(`# furnace worst ${(worstFurnace * 100).toFixed(2)}%, worst sample-vs-eval ${worstConsistency.toExponential(2)}`);
    expectEq(worstConsistency < 1e-3, true, `sample() weight == eval / evalPdf for every non-delta sample (worst ${worstConsistency.toExponential(2)})`);
    cosBuf.destroy();
    resultBuf.destroy();
    scene.destroy();
});
