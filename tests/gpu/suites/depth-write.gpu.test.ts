/**
 * DepthWrite against the G-buffer depth on the stylize test scene (floor and two boxes, GBufferRaster at pixel
 * centres): each source rebuilds GBufferRaster's depth buffer, the NDC source bit for bit and the view-depth and
 * V-buffer sources within a stated bound. Background pixels hold the documented clear values, a raster pass that
 * depth-tests against the written depth sees the same occlusion as against the G-buffer depth, fresh graphs repeat
 * bit for bit and invalid properties are rejected atomically.
 */
import {
    ComparisonFunc,
    CullMode,
    DepthStencilState,
    DepthStencilStateDesc,
    Fbo,
    Properties,
    RasterPass,
    RasterizerState,
    RasterizerStateDesc,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    createPass,
    type Device,
    type Scene,
    type ShaderVar,
    type Texture,
} from "@web-falcor/falcor";
import {
    DepthWriteSource,
    depthProjectionFromCamera,
    kBackgroundNdcDepth,
    kBackgroundViewDepth,
    ndcFromViewDepth,
    resolveViewDepth,
    viewDepthFromNdc,
    type DepthProjection,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, camInfo, kSize, log, makeScene, read, type V3 } from "./stylize-helpers.js";
import { buildGraph } from "./fx-helpers.js";

// float32 machine epsilon (2^-23).
const kFloatEpsilon = 2 ** -23;
// GPU against the float32 CPU reference of the same formula: the GPU may fuse the multiply-add and WGSL allows
// 2.5 ULP for a division, so a few float32 steps (relative for view depth, absolute for NDC depth in [0, 1)).
const kReferenceTolerance = 4 * kFloatEpsilon;
// Rebuilt depth (from view depth or from the V-buffer) against the rasterised depth, in NDC units: the rasteriser
// interpolates z / w across the triangle in screen space from rounded vertex positions, the rebuild projects one
// interpolated point. 2e-6 is about 30 float32 steps near 1, a view-depth error of about 1e-4 relative at 5 m.
const kRebuiltNdcTolerance = 2e-6;
// View depth rebuilt from NDC depth or from the V-buffer against the view depth of G.posW, relative: NDC depth
// carries about d / near x 1e-7 relative precision (8e-6 at 8 m with the default near plane of 0.1).
const kViewDepthTolerance = 2e-5;
// The camera of the background test looks at the horizon, so the upper part of the frame is sky.
const kHorizonCamera: { pos: V3; target: V3 } = { pos: [0, 0.8, 4.5], target: [0, 0.9, 0] };
const kSources: readonly DepthWriteSource[] = [DepthWriteSource.LinearViewDepth, DepthWriteSource.NdcDepth, DepthWriteSource.VBuffer];

/** The G-buffer of a scene: position, depth and the view depth of every covered pixel (0 on background). */
interface GBufferFrame {
    readonly posW: Float32Array;
    readonly depth: Float32Array;
    readonly viewDepth: Float32Array;
    readonly projection: DepthProjection;
}

/** The outputs of a DepthWrite graph, with the G-buffer depth of the same frame. */
interface DepthWriteFrame {
    readonly depth: Float32Array;
    readonly depthLinear: Float32Array;
    readonly depthNdc: Float32Array;
    readonly gbufferDepth: Float32Array;
    readonly graph: RenderGraph;
}

function sourceName(source: DepthWriteSource): string {
    return DepthWriteSource[source]!;
}

function isCovered(frame: GBufferFrame, pixel: number): boolean {
    return frame.posW[pixel * 4 + 3] !== 0;
}

/** Renders the G-buffer once and derives the view depth (distance along the camera forward axis) from posW. */
async function renderGBuffer(device: Device, scene: Scene): Promise<GBufferFrame> {
    const graph = buildGraph(device, scene, [], [], ["G.depth"], kSize, kSize);
    graph.execute(device.renderContext);
    const posW = await read(device, graph.getOutput("G.posW")!);
    const depth = await read(device, graph.getOutput("G.depth")!);
    const camera = camInfo(scene);
    const viewDepth = new Float32Array(kSize * kSize);
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (posW[pixel * 4 + 3] === 0) continue;
        let distance = 0;
        for (let axis = 0; axis < 3; axis++) distance += (posW[pixel * 4 + axis]! - camera.pos[axis]!) * camera.fwd[axis]!;
        viewDepth[pixel] = distance;
    }
    return { posW, depth, viewDepth, projection: depthProjectionFromCamera(scene.camera) };
}

function uploadR32Float(device: Device, data: Float32Array): Texture {
    return device.createTexture2D(kSize, kSize, ResourceFormat.R32Float, 1, 1, data, ResourceBindFlags.ShaderResource);
}

/** A graph GBufferRaster -> DepthWrite for `source`; LinearViewDepth reads `viewDepth` (uploaded) instead of a G-buffer field. */
function buildDepthWriteGraph(device: Device, scene: Scene, source: DepthWriteSource, viewDepth?: Texture): RenderGraph {
    const edges: [string, string][] = [];
    const inputs: Record<string, Texture> = {};
    if (source === DepthWriteSource.NdcDepth) edges.push(["G.depth", "D.ndcDepth"]);
    if (source === DepthWriteSource.VBuffer) edges.push(["G.vbuffer", "D.vbuffer"]);
    if (source === DepthWriteSource.LinearViewDepth) inputs["D.viewDepth"] = viewDepth!;
    return buildGraph(
        device,
        scene,
        [["DepthWrite", "D", { source: sourceName(source) }]],
        edges,
        ["D.depth", "D.depthLinear", "D.depthNdc", "G.depth"],
        kSize,
        kSize,
        inputs,
    );
}

async function readDepthWriteFrame(device: Device, graph: RenderGraph): Promise<DepthWriteFrame> {
    return {
        depth: await read(device, graph.getOutput("D.depth")!),
        depthLinear: await read(device, graph.getOutput("D.depthLinear")!),
        depthNdc: await read(device, graph.getOutput("D.depthNdc")!),
        gbufferDepth: await read(device, graph.getOutput("G.depth")!),
        graph,
    };
}

/** Builds, executes and reads a DepthWrite graph; LinearViewDepth gets the G-buffer frame's view depth. */
async function renderDepthWrite(device: Device, scene: Scene, source: DepthWriteSource, frame: GBufferFrame): Promise<DepthWriteFrame> {
    const viewDepth = source === DepthWriteSource.LinearViewDepth ? uploadR32Float(device, frame.viewDepth) : undefined;
    const graph = buildDepthWriteGraph(device, scene, source, viewDepth);
    graph.execute(device.renderContext);
    return readDepthWriteFrame(device, graph);
}

/** |actual - expected| relative to |expected|. */
function relativeError(actual: number, expected: number): number {
    return Math.abs(actual - expected) / Math.abs(expected);
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

/** Background pixels of the G-buffer (depth 1) must be background in every output, and nothing else. */
function countBackgroundMismatches(output: DepthWriteFrame): { background: number; mismatches: number } {
    let background = 0;
    let mismatches = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        const gbufferBackground = output.gbufferDepth[pixel] === kBackgroundNdcDepth;
        if (gbufferBackground) background++;
        const outputBackground =
            output.depth[pixel] === kBackgroundNdcDepth &&
            output.depthNdc[pixel] === kBackgroundNdcDepth &&
            output.depthLinear[pixel] === kBackgroundViewDepth;
        const outputCovered = output.depth[pixel]! < kBackgroundNdcDepth && Number.isFinite(output.depthLinear[pixel]);
        if (gbufferBackground ? !outputBackground : !outputCovered) mismatches++;
    }
    return { background, mismatches };
}

gpuTest("DepthWrite.ndcSourcePassesGBufferDepthThroughBitwise", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const output = await renderDepthWrite(device, scene, DepthWriteSource.NdcDepth, frame);
    expectEq(bitwiseEqual(output.depth, frame.depth), true, "depth = G.depth bit for bit");
    expectEq(bitwiseEqual(output.depthNdc, frame.depth), true, "depthNdc = G.depth bit for bit");

    let covered = 0;
    let referenceError = 0;
    let positionError = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isCovered(frame, pixel)) continue;
        covered++;
        const viewDepth = output.depthLinear[pixel]!;
        referenceError = Math.max(referenceError, relativeError(viewDepth, viewDepthFromNdc(frame.depth[pixel]!, frame.projection)));
        positionError = Math.max(positionError, relativeError(viewDepth, frame.viewDepth[pixel]!));
    }
    const { background, mismatches } = countBackgroundMismatches(output);
    log(
        `NdcDepth: ${covered} covered, ${background} background px; depthLinear vs CPU ${referenceError.toExponential(2)}, vs posW ${positionError.toExponential(2)} (relative)`,
    );
    expectEq(covered > 0.3 * kSize * kSize, true, "the scene covers the frame");
    expectEq(referenceError <= kReferenceTolerance, true, `depthLinear = m23 / (z + m22) within ${kReferenceTolerance}`);
    expectEq(positionError <= kViewDepthTolerance, true, `depthLinear = view depth of G.posW within ${kViewDepthTolerance}`);
    expectEq(mismatches, 0, "background exactly where G.depth is 1");
});

gpuTest("DepthWrite.linearSourceMatchesGBufferDepth", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const output = await renderDepthWrite(device, scene, DepthWriteSource.LinearViewDepth, frame);

    let passThroughMismatches = 0;
    let referenceError = 0;
    let gbufferError = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isCovered(frame, pixel)) continue;
        const viewDepth = frame.viewDepth[pixel]!;
        if (!Object.is(output.depthLinear[pixel], viewDepth)) passThroughMismatches++;
        referenceError = Math.max(referenceError, Math.abs(output.depth[pixel]! - ndcFromViewDepth(viewDepth, frame.projection)));
        gbufferError = Math.max(gbufferError, Math.abs(output.depth[pixel]! - frame.depth[pixel]!));
    }
    const { mismatches } = countBackgroundMismatches(output);
    log(`LinearViewDepth: depth vs CPU ${referenceError.toExponential(2)}, vs G.depth ${gbufferError.toExponential(2)} (NDC units)`);
    expectEq(passThroughMismatches, 0, "depthLinear = input view depth bit for bit");
    expectEq(referenceError <= kReferenceTolerance, true, `depth = (m23 - m22 d) / d within ${kReferenceTolerance}`);
    expectEq(gbufferError <= kRebuiltNdcTolerance, true, `depth = G.depth within ${kRebuiltNdcTolerance}`);
    expectEq(bitwiseEqual(output.depthNdc, output.depth), true, "depthNdc = depth bit for bit");
    expectEq(mismatches, 0, "background exactly where G.depth is 1");
});

gpuTest("DepthWrite.linearSourceHandlesRangeAndInvalidValues", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const projection = frame.projection;
    const near = projection.nearZ;
    // One special value per pixel of the first row; the rest of the frame keeps the scene's view depth.
    const specials = [0.05, near, 0, -1, Number.NaN, Number.POSITIVE_INFINITY, 2000, 999, 1e-30, 3.5];
    const input = new Float32Array(frame.viewDepth);
    specials.forEach((value, pixel) => (input[pixel] = value));
    const graph = buildDepthWriteGraph(device, scene, DepthWriteSource.LinearViewDepth, uploadR32Float(device, input));
    graph.execute(device.renderContext);
    const output = await readDepthWriteFrame(device, graph);

    let wrong = 0;
    specials.forEach((value, pixel) => {
        const expected = resolveViewDepth(Math.fround(value), projection);
        const depth = output.depth[pixel]!;
        const viewDepth = output.depthLinear[pixel]!;
        const depthClose = Math.abs(depth - expected.ndcDepth) <= kReferenceTolerance;
        const viewDepthSame = Object.is(viewDepth, expected.viewDepth);
        if (!depthClose || !viewDepthSame || !Object.is(output.depthNdc[pixel], depth)) {
            wrong++;
            log(
                `input ${value}: depth ${depth} (expected ${expected.ndcDepth}), depthLinear ${viewDepth} (expected ${expected.viewDepth})`,
            );
        }
    });
    expectEq(wrong, 0, "near clamp, far and invalid values follow resolveViewDepth()");
    // The documented rules, spelled out: in front of the near plane clamps, beyond the far plane and invalid is background.
    expectEq(
        output.depth[0] === 0 && output.depthLinear[0] === near,
        true,
        "0.05 (in front of the near plane) clamps to depth 0, depthLinear = near",
    );
    for (const pixel of [2, 3, 4, 5, 6]) {
        const background = output.depth[pixel] === kBackgroundNdcDepth && output.depthLinear[pixel] === kBackgroundViewDepth;
        expectEq(background, true, `input ${specials[pixel]} is background`);
    }
});

gpuTest("DepthWrite.vbufferSourceMatchesGBufferDepth", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const output = await renderDepthWrite(device, scene, DepthWriteSource.VBuffer, frame);

    let gbufferError = 0;
    let viewDepthError = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (!isCovered(frame, pixel)) continue;
        gbufferError = Math.max(gbufferError, Math.abs(output.depth[pixel]! - frame.depth[pixel]!));
        viewDepthError = Math.max(viewDepthError, relativeError(output.depthLinear[pixel]!, frame.viewDepth[pixel]!));
    }
    const { mismatches } = countBackgroundMismatches(output);
    log(
        `VBuffer: depth vs G.depth ${gbufferError.toExponential(2)} (NDC units), depthLinear vs posW ${viewDepthError.toExponential(2)} (relative)`,
    );
    expectEq(gbufferError <= kRebuiltNdcTolerance, true, `depth = G.depth within ${kRebuiltNdcTolerance}`);
    expectEq(viewDepthError <= kViewDepthTolerance, true, `depthLinear = view depth of G.posW within ${kViewDepthTolerance}`);
    expectEq(bitwiseEqual(output.depthNdc, output.depth), true, "depthNdc = depth bit for bit");
    expectEq(mismatches, 0, "background exactly where G.depth is 1");
});

gpuTest("DepthWrite.backgroundHoldsClearValues", async ({ device }) => {
    const scene = makeScene(device, null, kHorizonCamera);
    const frame = await renderGBuffer(device, scene);
    for (const source of kSources) {
        const output = await renderDepthWrite(device, scene, source, frame);
        const { background, mismatches } = countBackgroundMismatches(output);
        log(`${sourceName(source)}: ${background} background px`);
        expectEq(
            background > 0.2 * kSize * kSize && background < 0.8 * kSize * kSize,
            true,
            `${sourceName(source)}: frame has sky and geometry`,
        );
        expectEq(mismatches, 0, `${sourceName(source)}: depth 1, depthNdc 1, depthLinear +inf exactly on background`);
    }

    // Without a scene there is no camera: every output is background.
    const graph = new RenderGraph(device, "DepthWriteWithoutScene");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "DepthWrite", { source: "VBuffer" }), "D");
    for (const output of ["D.depth", "D.depthLinear", "D.depthNdc"]) graph.markOutput(output);
    graph.execute(device.renderContext);
    const depth = await read(device, graph.getOutput("D.depth")!);
    const depthLinear = await read(device, graph.getOutput("D.depthLinear")!);
    const depthNdc = await read(device, graph.getOutput("D.depthNdc")!);
    expectEq(
        depth.every((value) => value === kBackgroundNdcDepth),
        true,
        "no scene: depth 1",
    );
    expectEq(
        depthNdc.every((value) => value === kBackgroundNdcDepth),
        true,
        "no scene: depthNdc 1",
    );
    expectEq(
        depthLinear.every((value) => value === kBackgroundViewDepth),
        true,
        "no scene: depthLinear +inf",
    );
});

/** A full-screen triangle at a constant NDC depth, drawn with depth test Less and no depth write (OcclusionTest.3d.slang). */
class DepthProbe {
    private readonly mPass: RasterPass;
    private readonly mTarget: Texture;

    constructor(private readonly mDevice: Device) {
        this.mPass = RasterPass.create(mDevice, { path: "WebFalcor/OcclusionTest.3d.slang" });
        this.mPass.state.setRasterizerState(RasterizerState.create(new RasterizerStateDesc().setCullMode(CullMode.None)));
        this.mPass.state.setDepthStencilState(
            DepthStencilState.create(new DepthStencilStateDesc().setDepthFunc(ComparisonFunc.Less).setDepthWriteMask(false)),
        );
        this.mTarget = mDevice.createTexture2D(
            kSize,
            kSize,
            ResourceFormat.RGBA8Unorm,
            1,
            1,
            undefined,
            ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource,
        );
    }

    /** Per pixel, 1 where the probe at `probeDepth` passes the depth test against `depthBuffer`. */
    async visibility(depthBuffer: Texture, probeDepth: number): Promise<Uint8Array> {
        const context = this.mDevice.renderContext;
        context.clearTexture(this.mTarget, [0, 0, 0, 0]);
        const fbo = new Fbo();
        fbo.attachColorTarget(this.mTarget, 0);
        fbo.attachDepthStencilTarget(depthBuffer);
        (this.mPass.getRootVar()["CB"] as ShaderVar)["gDepth"] = probeDepth;
        this.mPass.draw(context, fbo, 3);
        const raw = await context.readTextureSubresource(this.mTarget);
        const visible = new Uint8Array(kSize * kSize);
        // The probe writes green (0, 1, 0, 1).
        for (let pixel = 0; pixel < kSize * kSize; pixel++) visible[pixel] = raw[pixel * 4 + 1]! > 0 ? 1 : 0;
        return visible;
    }
}

gpuTest("DepthWrite.depthTestMatchesGBufferDepth", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const covered = [...frame.depth].filter((depth) => depth < kBackgroundNdcDepth).sort((a, b) => a - b);
    // Probe planes at depth quantiles of the scene, so each one cuts through the geometry.
    const probeDepths = [0.1, 0.3, 0.5, 0.7, 0.9].map((quantile) => covered[Math.floor(quantile * covered.length)]!);
    const probe = new DepthProbe(device);

    for (const source of kSources) {
        const output = await renderDepthWrite(device, scene, source, frame);
        const gbufferDepth = output.graph.getOutput("G.depth")!;
        const writtenDepth = output.graph.getOutput("D.depth")!;
        // The NDC source is the G-buffer depth bit for bit; the rebuilt sources may differ inside their bound.
        const band = source === DepthWriteSource.NdcDepth ? 0 : kRebuiltNdcTolerance;
        let differing = 0;
        let outsideBand = 0;
        let visible = 0;
        for (const probeDepth of probeDepths) {
            const expected = await probe.visibility(gbufferDepth, probeDepth);
            const actual = await probe.visibility(writtenDepth, probeDepth);
            for (let pixel = 0; pixel < kSize * kSize; pixel++) {
                visible += expected[pixel]!;
                if (expected[pixel] === actual[pixel]) continue;
                differing++;
                if (Math.abs(output.gbufferDepth[pixel]! - probeDepth) > band) outsideBand++;
            }
        }
        log(
            `${sourceName(source)}: probes at ${probeDepths.map((depth) => depth.toFixed(6)).join(", ")}; ${visible} visible, ${differing} differ (all within ${band} of the probe)`,
        );
        expectEq(visible > 0 && visible < probeDepths.length * kSize * kSize, true, `${sourceName(source)}: probes are partly occluded`);
        expectEq(outsideBand, 0, `${sourceName(source)}: same depth-test result as against G.depth`);
        if (source === DepthWriteSource.NdcDepth) expectEq(differing, 0, "NdcDepth: identical depth-test result");
    }
});

gpuTest("DepthWrite.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    for (const source of kSources) {
        const first = await renderDepthWrite(device, scene, source, frame);
        const second = await renderDepthWrite(device, scene, source, frame);
        first.graph.execute(device.renderContext);
        const repeated = await readDepthWriteFrame(device, first.graph);
        for (const [name, a, b, c] of [
            ["depth", first.depth, second.depth, repeated.depth],
            ["depthLinear", first.depthLinear, second.depthLinear, repeated.depthLinear],
            ["depthNdc", first.depthNdc, second.depthNdc, repeated.depthNdc],
        ] as const) {
            expectEq(bitwiseEqual(a, b), true, `${sourceName(source)}: ${name} of two fresh graphs bit for bit`);
            expectEq(bitwiseEqual(a, c), true, `${sourceName(source)}: ${name} of a second execute bit for bit`);
        }
    }
});

gpuTest("DepthWrite.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = makeScene(device);
    const frame = await renderGBuffer(device, scene);
    const before = await renderDepthWrite(device, scene, DepthWriteSource.VBuffer, frame);
    const pass = before.graph.getPass("D")!;
    const properties = JSON.stringify(pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { source: "ReversedZ" },
        { source: 1 },
        { source: "vbuffer" },
        { source: null },
        { clearDepth: 0 },
        // A valid change in the same update must not be applied either.
        { source: "NdcDepth", depthBias: 0.001 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, `state unchanged after ${JSON.stringify(update)}`);
    }
    before.graph.execute(device.renderContext);
    const after = await readDepthWriteFrame(device, before.graph);
    expectEq(bitwiseEqual(after.depth, before.depth) && bitwiseEqual(after.depthLinear, before.depthLinear), true, "output unchanged");
    pass.setProperties(pass.getProperties());
    expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "properties round-trip");

    // A source whose input is not connected fails loudly instead of writing stale depth.
    pass.setProperties(new Properties({ source: "LinearViewDepth" }));
    let message = "";
    try {
        before.graph.execute(device.renderContext);
    } catch (error) {
        message = (error as Error).message;
    }
    expectEq(message.includes("'viewDepth' input, which is not connected"), true, `missing input reported (${message})`);
});

// TODO(diagnostic, removed before review): dump the WGSL of depth-output variants.
gpuTest("DepthWrite.zzDiagnosticWgsl", async ({ device }) => {
    const { ShaderType } = await import("@web-falcor/falcor");
    const variants: Record<string, string> = {
        structField: "Texture2D<float> gT; struct PsOut { float depth : SV_Depth; }; PsOut main(float4 p : SV_Position) { PsOut o; o.depth = gT[uint2(p.xy)]; return o; }",
        outParam: "Texture2D<float> gT; void main(float4 p : SV_Position, out float depth : SV_Depth) { depth = gT[uint2(p.xy)]; }",
        upperCase: "Texture2D<float> gT; float main(float4 p : SV_Position) : SV_DEPTH { return gT[uint2(p.xy)]; }",
    };
    for (const [name, code] of Object.entries(variants)) {
        try {
            const program = device.programManager.createProgram(
                { modules: [{ name: `DepthVariant_${name}`, sources: [{ string: code, path: `DepthVariant_${name}.slang` }] }], entryPoints: [{ name: "main", type: ShaderType.Pixel }] },
            );
            log(`${name} WGSL:\n${program.getActiveVersion().getKernel("main", ShaderType.Pixel).wgsl}`);
        } catch (error) {
            log(`${name} failed: ${(error as Error).message}`);
        }
    }
});
