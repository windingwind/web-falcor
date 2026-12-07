import {
    ComputePass,
    Properties,
    RenderData,
    RenderGraph,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    createPass,
    readFrameClockState,
    registerRenderPass,
    runSceneModule,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";
import "@web-falcor/render-passes";
import { buildGraph as buildSampleGraph } from "../../../v2r/examples/d146-sample-project/graph.js";
import { extractGraphTopology, verifyParamsOnlyTopology } from "../../../v2r/project/scope.js";
import { gpuTest } from "../harness/registry.js";
import { readOutput } from "./gltf-finite-read.js";

const kTintRippleShader = /* slang */ `
cbuffer CB {
    uint2 dim;
    float timeSec;
    float amplitude;
    float3 tint;
};
Texture2D<float4> src;
RWTexture2D<float4> dst;

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dim.x || tid.y >= dim.y) return;
    float2 uv = (float2(tid.xy) + 0.5) / float2(dim);
    float4 c = src[tid.xy];
    float wave = 0.5 + 0.5 * sin(uv.x * 18.0 + timeSec * 6.0);
    float3 mixed = lerp(c.rgb, c.rgb * tint, clamp(amplitude * wave, 0.0, 1.0));
    dst[tid.xy] = float4(mixed, c.a);
}
`;

/** Custom pass demonstrating the `graph_and_passes` scope: reads FrameClock.clock + src, validates properties. */
class D146TintRipple extends RenderPass {
    private mAmplitude = 0.6;
    private mTint: [number, number, number] = [1.4, 0.7, 0.35];
    private mPass: ComputePass | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const known = new Set(["amplitude", "tint"]);
        for (const [k] of props.entries()) {
            if (!known.has(k)) throw new Error(`D146TintRipple: unknown property '${k}'`);
        }
        const amp = props.get("amplitude", this.mAmplitude);
        if (typeof amp !== "number" || !Number.isFinite(amp) || amp < 0 || amp > 1) {
            throw new Error(`D146TintRipple: amplitude must be in [0, 1]`);
        }
        this.mAmplitude = amp;
        const tint = props.get("tint", this.mTint);
        if (!Array.isArray(tint) || tint.length !== 3 || tint.some((v) => typeof v !== "number" || !Number.isFinite(v))) {
            throw new Error(`D146TintRipple: tint must be a finite float3`);
        }
        this.mTint = [tint[0]!, tint[1]!, tint[2]!];
    }

    override getProperties(): Properties {
        return new Properties({ amplitude: this.mAmplitude, tint: [...this.mTint] });
    }

    override reflect(cd: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = cd.defaultTexDims;
        r.addInput("src", "input colour").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("clock", "FrameClock state").bindFlags(ResourceBindFlags.ShaderResource);
        r.addOutput("dst", "tinted ripple output")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const src = rd.getTexture("src");
        const dst = rd.getTexture("dst");
        if (!src || !dst) return;
        const clockState = readFrameClockState(rd, "clock", "D146TintRipple");
        const timeSec = clockState ? clockState.presentationTime : 0;
        const pass = (this.mPass ??= ComputePass.create(this.device, {
            modules: [{ sources: [{ string: kTintRippleShader, path: "D146/TintRipple.cs.slang" }] }],
        }));
        const root = pass.getRootVar();
        root["CB"]["dim"] = [dst.width, dst.height];
        root["CB"]["timeSec"] = timeSec;
        root["CB"]["amplitude"] = this.mAmplitude;
        root["CB"]["tint"] = this.mTint;
        root["src"] = src;
        root["dst"] = dst;
        pass.execute(ctx, dst.width, dst.height);
    }
}

registerRenderPass("D146TintRipple", (d, p) => new D146TintRipple(d, p), {
    desc: "D146 sample custom pass driven by FrameClock.clock.",
});

function diffL1(a: Float32Array, b: Float32Array): number {
    let s = 0;
    for (let i = 0; i < a.length; i += 4) {
        s += Math.abs(a[i]! - b[i]!) + Math.abs(a[i + 1]! - b[i + 1]!) + Math.abs(a[i + 2]! - b[i + 2]!);
    }
    return s / Math.max(1, (a.length / 4) * 3);
}

function assertFiniteAndNonBlack(buf: Float32Array, label: string): void {
    let sum = 0;
    for (let i = 0; i < buf.length; i += 4) {
        const r = buf[i]!, g = buf[i + 1]!, b = buf[i + 2]!;
        if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
            throw new Error(`${label}: non-finite pixel at ${i / 4}`);
        }
        sum += r + g + b;
    }
    if (!(sum / (buf.length / 4) > 0.01)) {
        throw new Error(`${label}: rendered image is unexpectedly black`);
    }
}

gpuTest("A432.d146SampleProjectRunsEndToEndAcrossAllScopes", async ({ device }) => {
    const size = 64;
    const sceneUrl = "/v2r/examples/d146-sample-project/scene/studio_box.scene.js";
    const scene = await runSceneModule(device, sceneUrl);

    const runGraph = async (g: RenderGraph, outputPort: string): Promise<Float32Array> => {
        g.setScene(scene);
        g.execute(device.getRenderContext());
        const out = await readOutput(device, g, outputPort, size, size);
        g.releaseResources(device.getRenderContext());
        return out;
    };

    // 1. Baseline sample graph (FrameClock + CameraEdit + LightEdit + MaterialEdit + GBuffer + DeferredLighting + ToneMapper + ColorBalance)
    const baseGraph = buildSampleGraph({ device, scene, width: size, height: size, frameIndex: 0, frameRate: 24 });
    const baseTopo = extractGraphTopology(baseGraph);
    const baseImg = await runGraph(baseGraph, "Grade.dst");
    assertFiniteAndNonBlack(baseImg, "baseline");

    // 2. Scope `params_only`: edit LightEdit + MaterialEdit + ToneMapper + ColorBalance parameters only (verified topology-invariant)
    const paramGraph = buildSampleGraph({ device, scene, width: size, height: size, frameIndex: 0, frameRate: 24 });
    paramGraph.getPass("KeyLight")!.setProperties(new Properties({ intensity: 160, colorTemperatureK: 2800 }));
    paramGraph.getPass("HeroMat")!.setProperties(new Properties({ baseColor: [0.15, 0.9, 0.25] }));
    paramGraph.getPass("TM")!.setProperties(new Properties({ exposureCompensation: 2.0 }));
    paramGraph.getPass("Grade")!.setProperties(new Properties({ saturation: 1.8, temperature: 0.45 }));
    const topoCheck = verifyParamsOnlyTopology(baseTopo, extractGraphTopology(paramGraph));
    if (!topoCheck.ok) {
        throw new Error(`params_only topology check unexpectedly failed: ${topoCheck.errors.join("; ")}`);
    }
    const paramImg = await runGraph(paramGraph, "Grade.dst");
    assertFiniteAndNonBlack(paramImg, "params_only");
    const dParam = diffL1(baseImg, paramImg);
    if (!(dParam > 0.01)) {
        throw new Error(`Expected params_only edit to visibly change output (diffL1=${dParam.toFixed(5)})`);
    }

    // 3. Scope `graph`: add and wire an engine node (Outline) into the visible graph
    const graphEdit = buildSampleGraph({ device, scene, width: size, height: size, frameIndex: 0, frameRate: 24 });
    graphEdit.addPass(createPass(device, "Outline", { opacity: 1.0, thickness: 2.0, threshold: 0.08 }), "Edge");
    graphEdit.addEdge("Grade.dst", "Edge.src");
    graphEdit.addEdge("G.linearZ", "Edge.depth");
    graphEdit.addEdge("G.normW", "Edge.normal");
    graphEdit.markOutput("Edge.dst");
    const graphImg = await runGraph(graphEdit, "Edge.dst");
    assertFiniteAndNonBlack(graphImg, "graph");
    const dGraph = diffL1(baseImg, graphImg);
    if (!(dGraph > 0.005)) {
        throw new Error(`Expected graph edit (Outline) to visibly change output (diffL1=${dGraph.toFixed(5)})`);
    }

    // 4. Scope `graph_and_passes`: wire custom RenderPass driven by FrameClock.clock into the visible graph
    const buildCustomGraph = (frameIndex: number) => {
        const g = buildSampleGraph({ device, scene, width: size, height: size, frameIndex, frameRate: 24 });
        g.addPass(createPass(device, "D146TintRipple", { amplitude: 0.85, tint: [1.5, 0.5, 0.25] }), "Custom");
        g.addEdge("Grade.dst", "Custom.src");
        g.addEdge("Clock.clock", "Custom.clock");
        g.markOutput("Custom.dst");
        return g;
    };
    const customT0 = await runGraph(buildCustomGraph(0), "Custom.dst");
    const customT12 = await runGraph(buildCustomGraph(12), "Custom.dst");
    assertFiniteAndNonBlack(customT0, "graph_and_passes t=0");
    assertFiniteAndNonBlack(customT12, "graph_and_passes t=12");

    const dCustom = diffL1(baseImg, customT0);
    if (!(dCustom > 0.01)) {
        throw new Error(`Expected graph_and_passes custom pass to visibly change output (diffL1=${dCustom.toFixed(5)})`);
    }
    const dTime = diffL1(customT0, customT12);
    if (!(dTime > 0.01)) {
        throw new Error(`Expected FrameClock.clock edge to drive custom pass time variation (diffL1=${dTime.toFixed(5)})`);
    }
});
