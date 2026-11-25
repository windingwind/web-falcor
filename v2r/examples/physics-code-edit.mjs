/** Submit editable TypeScript and Slang through the existing V2R plugin endpoint and validate them on raw state. */
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { call } from "./physics-replay.mjs";

function hostCode(name, oversized) {
    return `
import { ComputePass, RenderPass, RenderPassReflection, ResourceBindFlags, registerRenderPass } from "@web-falcor/falcor";

const sourceURL = new URL("./${name}.cs.slang", import.meta.url);
const response = await fetch(sourceURL);
if (!response.ok) throw new Error("Could not fetch the stage's Slang source.");
const source = await response.text();

class ParticleStage extends RenderPass {
    kernel;
    reflect(compileData) {
        const reflected = new RenderPassReflection();
        const bytes = compileData.connectedResources?.getField("input")?.width ?? 48;
        const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
        reflected.addInput("input", "Particle state").rawBuffer(bytes).bindFlags(flags);
        reflected.addOutput("output", "Modified particle state").rawBuffer(${oversized ? "32 * 1024 * 1024" : "bytes"}).bindFlags(flags);
        return reflected;
    }
    execute(context, data) {
        const input = data.getBuffer("input");
        const output = data.getBuffer("output");
        if (input.size !== output.size) throw new Error("Stage buffer sizes differ.");
        if (!this.kernel) {
            this.device.programManager.addShaderFiles({ ["V2R/${name}.cs.slang"]: source });
            this.kernel = ComputePass.create(this.device, { path: "V2R/${name}.cs.slang", csEntry: "main" });
        }
        const root = this.kernel.getRootVar();
        root["gInput"] = input;
        root["gOutput"] = output;
        this.kernel.execute(context, input.size / 48);
    }
}
registerRenderPass("${name}", (device) => new ParticleStage(device));
`;
}

function shaderCode(scale) {
    return `
struct Particle { float4 current; float4 previous; float4 velocity; };
StructuredBuffer<Particle> gInput;
RWStructuredBuffer<Particle> gOutput;

[numthreads(1, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID)
{
    Particle particle = gInput[thread.x];
    particle.current.z += ${scale}f * particle.current.x;
    particle.previous.z += ${scale}f * particle.previous.x;
    particle.velocity.z += ${scale}f * particle.velocity.x;
    gOutput[thread.x] = particle;
}
`;
}

async function upload(name, slang, oversized = false) {
    const api = process.env.V2R_API ?? "http://127.0.0.1:8765";
    const response = await fetch(new URL("/pass", api), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, ts: hostCode(name, oversized), slang }),
    });
    const result = await response.json();
    if (!response.ok || result.error || !result.out?.renderPasses?.includes(name))
        throw new Error(JSON.stringify(result));
}

function graph(stage) {
    return {
        passes: [
            { id: "Water", type: "SPHLiquid", params: { width: 3, height: 4, depth: 3 } },
            { id: "Edit", type: stage },
            { id: "Surface", type: "LiquidSurface", params: { x: 8, y: 8, z: 8 } },
        ],
        edges: ["Water.particles -> Edit.input", "Edit.output -> Surface.particles"],
        outputs: ["Water.particles", "Edit.output", "Surface.vertices"],
    };
}
const check = {
    finalStep: 19,
    fps: 60,
    actions: [
        { pass: "Water", step: 7, value: { kind: "gate" } },
        { pass: "Water", step: 9, value: { kind: "viscosity", value: 8 } },
    ],
};
await call("init");
await upload("D39ShearA", shaderCode(0.18));
await upload("D39ShearB", shaderCode(-0.18));
await upload("D39InvalidSlang", "not a valid Slang program");
await upload("D39OversizedStage", shaderCode(0.18), true);
const a = await call("checkPhysics", graph("D39ShearA"), check);
const b = await call("checkPhysics", graph("D39ShearB"), check);
assert.equal(a.replayExact && b.replayExact, true);
assert.equal(a.sha256["Water.particles"], b.sha256["Water.particles"]);
assert.notEqual(a.sha256["Edit.output"], b.sha256["Edit.output"]);
assert.notEqual(a.sha256["Surface.vertices"], b.sha256["Surface.vertices"]);
await assert.rejects(call("checkPhysics", graph("D39InvalidSlang"), check), /compile|slang|error/i);
const oversize = graph("D39OversizedStage");
oversize.passes.pop();
oversize.edges.pop();
oversize.outputs.pop();
await assert.rejects(call("checkPhysics", oversize, check), /buffer budget/);
const artifact = { a, b, invalidShaderRejected: true, oversizedBufferRejected: true };
if (process.argv[2]) await writeFile(process.argv[2], JSON.stringify(artifact, null, 2) + "\n");
console.log(JSON.stringify(artifact, null, 2));
