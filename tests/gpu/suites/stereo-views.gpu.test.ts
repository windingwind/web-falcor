/**
 * StereoViews tests. Geometric checks render G-buffer world positions per eye (setViewGraph), so every expectation is
 * computable on the CPU: per-eye projection matrices against the shared-window construction, rendered positions
 * against those matrices, the disparity of points at known depths against StereoRig's formulas (Parallel: baseline *
 * focal / depth), and ray-generated (GBufferRT) eyes against rasterized ones under the off-axis shift. Lit checks use the
 * default eye graph on the stylization scene: zero IPD against a mono render bit for bit, output formats against the
 * RGBA32Float output, determinism (fresh graphs, cold vs consecutive) and atomic property rejection.
 */
import {
    EnvMap,
    LightType,
    Properties,
    RenderGraph,
    ResourceFormat,
    Scene,
    createPass,
    float16ToFloat32,
    float2,
    float3,
    float4,
    mulMatVec,
    type Camera,
    type Device,
    type Texture,
    type ViewGraphBuilder,
} from "@web-falcor/falcor";
import {
    StereoEye,
    StereoProjection,
    type StereoViews,
    onAxisDisparityPixels,
    stereoLensOf,
    type StereoRigSettings,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { buildGraph, coldVsConsecutive, kPoseX, setPose, warmUp } from "./fx-helpers.js";
import { bitwiseEqual, log, makeScene, read, type V3 } from "./stylize-helpers.js";

const kEyeWidth = 256;
const kEyeHeight = 144;
const kSky: V3 = [0.3, 0.35, 0.45];
// An HDR sky for the format test, so that the RGBA8Unorm output has values to clamp.
const kBrightSky: V3 = [1.5, 2, 4];
// A wide baseline makes disparities of several pixels at this resolution (0.2 m at 1.25 m and 4 m: 6 to 20 pixels).
const kWideRig: StereoRigSettings = { interpupillaryDistance: 0.2, convergenceDistance: 2, projection: StereoProjection.OffAxis };

// Depth-plane scene: the camera at kRigOrigin looks down -z; a wall at kWallDepth and a card at kCardDepth that covers
// the upper image rows around the rig axis, so one row crosses the axis on each surface.
const kRigOrigin: V3 = [0, 1, 0];
const kWallDepth = 4;
const kCardDepth = 1.25;
// Rows sampled for the card (above the image centre) and the wall (below it, never behind the card).
const kCardRow = 40;
const kWallRow = 110;

// Sub-pixel crossing columns from rasterized positions, whose hardware attribute interpolation is good to a few
// 1e-5 m here (vp11 measures disparity errors up to 3.1e-3 pixels); ToeIn's linear interpolation between
// neighbouring pixels adds less than 1e-4.
const kDisparityTolerancePixels = 1e-2;
// Projected rendered positions land on pixel centres to the same interpolation precision (vp11: 1.6e-3 pixels).
const kPixelCentreTolerance = 5e-3;
// Ray-generated and rasterized positions: float32 ray-triangle intersection against interpolation (sub-millimetre),
// with a few silhouette pixels allowed to flip.
const kRayRasterTolerance = 1e-3;
const kMaxFlippedPixelShare = 0.005;
// Half-float outputs are converted once; WebGPU lets the store round either way (vp11 rounds towards zero, up to
// 0.996 ulp), so the allowance is one ulp of half precision (10 mantissa bits), relative to the value.
const kHalfUlpRelative = 2 ** -10;
// Unorm outputs: WebGPU allows a 0.6 ulp conversion error (vp11: up to 0.56).
const kUnormToleranceSteps = 0.6;

/** A rectangle facing +z (towards the camera) at depth `z`, spanning [x0, x1] x [y0, y1]. */
function frontFacingRectangle(x0: number, x1: number, y0: number, y1: number, z: number, materialID: number) {
    const corners: V3[] = [
        [x0, y0, z],
        [x1, y0, z],
        [x1, y1, z],
        [x0, y1, z],
    ];
    const texCoords = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((position, i) => ({
            position: new float3(...position),
            normal: new float3(0, 0, 1),
            tangent: new float4(1, 0, 0, 1),
            texCrd: texCoords[i]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

/** The wall and the card, camera at the rig origin looking down -z with the eye aspect ratio. */
function makeDepthPlaneScene(device: Device): Scene {
    const wall = frontFacingRectangle(-8, 8, -4, 6, kRigOrigin[2] - kWallDepth, 0);
    const card = frontFacingRectangle(-0.4, 0.4, 1.05, 1.8, kRigOrigin[2] - kCardDepth, 1);
    const materials = [
        [0.5, 0.5, 0.5],
        [0.75, 0.25, 0.125],
    ].map((albedo) => ({ basic: { baseColor: new float4(albedo[0]!, albedo[1]!, albedo[2]!, 1), specular: new float4(0, 0.6, 0, 0) } }));
    const scene = new Scene(device, [wall, card], materials, [
        { type: LightType.Directional, dirW: new float3(0.3, -1, -0.5), intensity: new float3(2, 2, 2) },
    ]);
    scene.camera.setPosition(new float3(...kRigOrigin));
    scene.camera.setTarget(new float3(kRigOrigin[0], kRigOrigin[1], kRigOrigin[2] - 5));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(kEyeWidth / kEyeHeight);
    return scene;
}

/** Eye graph of the geometric tests: a center-sampled G-buffer (raster or ray-generated) whose posW is the eye output. */
function positionEyeGraph(gbufferType: "GBufferRaster" | "GBufferRT"): ViewGraphBuilder {
    return (device, view) => {
        const graph = new RenderGraph(device, `StereoTest:${gbufferType}:${view.name}`);
        graph.addPass(createPass(device, gbufferType, { samplePattern: "Center" }), "G");
        return graph;
    };
}

let graphCount = 0;

const kAllOutputs: readonly string[] = ["S.sideBySide", "S.left", "S.right"];

/** A graph with only the StereoViews pass "S" at the eye resolution, `outputs` marked (default: all three). */
function stereoGraph(
    device: Device,
    scene: Scene,
    properties: Record<string, unknown>,
    eyeGraph: ViewGraphBuilder | null = null,
    width = kEyeWidth,
    height = kEyeHeight,
    outputs: readonly string[] = kAllOutputs,
): { graph: RenderGraph; pass: StereoViews } {
    const graph = new RenderGraph(device, `StereoViewsTest${++graphCount}`);
    graph.onResize(width, height);
    const pass = createPass(device, "StereoViews", properties) as StereoViews;
    if (eyeGraph) pass.setViewGraph(eyeGraph, "G.posW");
    graph.addPass(pass, "S");
    for (const output of outputs) graph.markOutput(output);
    graph.setScene(scene);
    return { graph, pass };
}

/** Executes the graph once and reads [sideBySide, left, right] as float32 (RGBA32Float outputs). */
async function renderStereo(device: Device, graph: RenderGraph): Promise<Float32Array[]> {
    graph.execute(device.renderContext);
    const images: Float32Array[] = [];
    for (const output of ["S.sideBySide", "S.left", "S.right"]) images.push(await read(device, graph.getOutput(output)!));
    return images;
}

/**
 * Column (pixel units, pixel i centred at i + 0.5) where world x crosses `crossingX` along `row`, interpolated between
 * the two neighbouring pixels on the same surface; null when the row does not cross it.
 */
function crossingColumn(positions: Float32Array, width: number, row: number, crossingX: number): number | null {
    for (let x = 0; x + 1 < width; x++) {
        const a = (row * width + x) * 4;
        const b = a + 4;
        if (positions[a + 3] === 0 || positions[b + 3] === 0) continue;
        if (Math.abs(positions[a + 2]! - positions[b + 2]!) > 1e-3) continue; // a depth edge, not one surface
        const [xa, xb] = [positions[a]! - crossingX, positions[b]! - crossingX];
        if (xa <= 0 && xb > 0) return x + 0.5 + -xa / (xb - xa);
    }
    return null;
}

/** Bit patterns of every matrix and vector the GPU sees of a camera. */
function cameraBits(camera: Camera): string {
    const data = camera.getData();
    const matrices = [data.viewMat, data.projMat, data.viewProjMat, data.viewProjMatNoJitter, data.prevViewProjMatNoJitter];
    const vectors = [data.posW, data.cameraU, data.cameraV, data.cameraW, data.target, data.up];
    return [
        ...matrices.map((matrix) => [...new Uint32Array(matrix.data.buffer, matrix.data.byteOffset, 16)].join(",")),
        ...vectors.map((vector) => vector.toArray().join(",")),
        `${data.jitterX},${data.jitterY},${camera.historyEpoch}`,
    ].join("|");
}

gpuTest(
    "StereoViews.eyeProjectionMatrices: off-axis eyes use the shared-window frusta, render through them, main camera untouched",
    async ({ device }) => {
        const scene = makeDepthPlaneScene(device);
        const { graph, pass } = stereoGraph(device, scene, { ...kWideRig, projection: "OffAxis" }, positionEyeGraph("GBufferRaster"));
        const mainBefore = cameraBits(scene.camera);
        const [, left, right] = await renderStereo(device, graph);
        expectEq(cameraBits(scene.camera), mainBefore, "main camera state after the stereo render");

        const main = scene.camera;
        const tanHalfFovX = Math.tan(main.getFovY() / 2) * main.getAspectRatio();
        const halfSeparation = kWideRig.interpupillaryDistance / 2;
        for (const [eye, positions] of [
            [StereoEye.Left, left!],
            [StereoEye.Right, right!],
        ] as const) {
            const camera = pass.eyes!.getViewCamera(eye);
            // Shared window [-C tan, C tan] at the convergence distance C, seen from the eye at side * IPD/2:
            // glFrustum's third-column entry (r + l) / (r - l).
            const side = eye === StereoEye.Left ? -1 : 1;
            const windowLeft = -kWideRig.convergenceDistance * tanHalfFovX - side * halfSeparation;
            const windowRight = kWideRig.convergenceDistance * tanHalfFovX - side * halfSeparation;
            const expectedColumn = (windowRight + windowLeft) / (windowRight - windowLeft);
            const projection = camera.getProjMatrix();
            if (!(Math.abs(projection.get(0, 2) - expectedColumn) < 1e-7)) {
                throw new Error(`eye ${StereoEye[eye]}: projection (0, 2) is ${projection.get(0, 2)}, expected ${expectedColumn}`);
            }
            expectEq(projection.get(0, 0), main.getProjMatrix().get(0, 0), `eye ${StereoEye[eye]} horizontal scale`);
            const position = camera.getPosition();
            expectEq(
                [position.x, position.y, position.z],
                [kRigOrigin[0] + side * halfSeparation, kRigOrigin[1], kRigOrigin[2]],
                "eye position",
            );

            // Every rendered position projects back onto its own pixel centre through the eye's view-projection.
            let worst = 0;
            let covered = 0;
            for (let y = 0; y < kEyeHeight; y++) {
                for (let x = 0; x < kEyeWidth; x++) {
                    const i = (y * kEyeWidth + x) * 4;
                    if (positions[i + 3] === 0) continue;
                    covered++;
                    const clip = mulMatVec(camera.getViewProjMatrix(), new float4(positions[i]!, positions[i + 1]!, positions[i + 2]!, 1));
                    const column = ((clip.x / clip.w + 1) / 2) * kEyeWidth;
                    const row = ((1 - clip.y / clip.w) / 2) * kEyeHeight;
                    worst = Math.max(worst, Math.abs(column - (x + 0.5)), Math.abs(row - (y + 0.5)));
                }
            }
            log(`eye ${StereoEye[eye]}: projection (0, 2) = ${projection.get(0, 2)}, ${covered} px, worst pixel-centre error ${worst}`);
            if (covered !== kEyeWidth * kEyeHeight)
                throw new Error(`eye ${StereoEye[eye]}: the wall should cover every pixel (${covered})`);
            if (!(worst < kPixelCentreTolerance)) throw new Error(`eye ${StereoEye[eye]}: pixel-centre error ${worst}`);
        }
    },
);

gpuTest(
    "StereoViews.disparityAtKnownDepth: points on the rig axis at 1.25 m and 4 m show the rig formula's disparity",
    async ({ device }) => {
        const scene = makeDepthPlaneScene(device);
        const lens = stereoLensOf(scene.camera);
        for (const projection of [StereoProjection.Parallel, StereoProjection.OffAxis, StereoProjection.ToeIn]) {
            const rig: StereoRigSettings = { ...kWideRig, projection };
            const { graph } = stereoGraph(
                device,
                scene,
                { ...rig, projection: StereoProjection[projection] },
                positionEyeGraph("GBufferRaster"),
            );
            const [, left, right] = await renderStereo(device, graph);
            for (const [row, depth] of [
                [kCardRow, kCardDepth],
                [kWallRow, kWallDepth],
            ] as const) {
                const leftColumn = crossingColumn(left!, kEyeWidth, row, kRigOrigin[0]);
                const rightColumn = crossingColumn(right!, kEyeWidth, row, kRigOrigin[0]);
                if (leftColumn === null || rightColumn === null)
                    throw new Error(`${StereoProjection[projection]}: row ${row} does not cross the rig axis`);
                const measured = leftColumn - rightColumn;
                const expected = onAxisDisparityPixels(rig, lens, kEyeWidth, depth);
                log(
                    `${StereoProjection[projection]} depth ${depth}: disparity ${measured.toFixed(5)} px, expected ${expected.toFixed(5)} px`,
                );
                if (!(Math.abs(measured - expected) < kDisparityTolerancePixels)) {
                    throw new Error(`${StereoProjection[projection]} depth ${depth}: disparity ${measured}, expected ${expected}`);
                }
            }
        }
        // Parallel is the textbook baseline * focal / depth.
        const focalPixels = kEyeWidth / (2 * Math.tan(scene.camera.getFovY() / 2) * scene.camera.getAspectRatio());
        const parallel = onAxisDisparityPixels({ ...kWideRig, projection: StereoProjection.Parallel }, lens, kEyeWidth, kWallDepth);
        if (!(Math.abs(parallel - (kWideRig.interpupillaryDistance * focalPixels) / kWallDepth) < 1e-9))
            throw new Error("Parallel formula");
    },
);

gpuTest("StereoViews.rayGeneratedEyesAgree: GBufferRT eyes match rasterized eyes under the off-axis shift", async ({ device }) => {
    const scene = makeDepthPlaneScene(device);
    const properties = { ...kWideRig, projection: "OffAxis" };
    const [, rasterLeft, rasterRight] = await renderStereo(
        device,
        stereoGraph(device, scene, properties, positionEyeGraph("GBufferRaster")).graph,
    );
    const [, rayLeft, rayRight] = await renderStereo(device, stereoGraph(device, scene, properties, positionEyeGraph("GBufferRT")).graph);
    for (const [name, raster, ray] of [
        ["left", rasterLeft!, rayLeft!],
        ["right", rasterRight!, rayRight!],
    ] as const) {
        let worst = 0;
        let flipped = 0;
        for (let pixel = 0; pixel < kEyeWidth * kEyeHeight; pixel++) {
            const coveredRaster = raster[pixel * 4 + 3] !== 0;
            const coveredRay = ray[pixel * 4 + 3] !== 0;
            if (coveredRaster !== coveredRay) flipped++;
            if (!coveredRaster || !coveredRay) continue;
            const depthEdge = Math.abs(raster[pixel * 4 + 2]! - ray[pixel * 4 + 2]!) > 0.1;
            if (depthEdge) {
                flipped++;
                continue;
            }
            for (let axis = 0; axis < 3; axis++) worst = Math.max(worst, Math.abs(raster[pixel * 4 + axis]! - ray[pixel * 4 + axis]!));
        }
        const flippedShare = flipped / (kEyeWidth * kEyeHeight);
        log(`${name}: worst position difference ${worst} m, silhouette flips ${flippedShare}`);
        if (!(worst < kRayRasterTolerance) || !(flippedShare < kMaxFlippedPixelShare)) {
            throw new Error(`${name}: ray-generated eye differs from the rasterized one (${worst} m, ${flippedShare} flipped)`);
        }
    }
});

/** The stylization scene, camera axis-aligned between the boxes (derived eye poses are then bitwise the camera's). */
function makeLitScene(device: Device, sky: V3 = kSky): Scene {
    const scene = makeScene(device, sky, { pos: [0.1, 0.9, 3.2], target: [0.1, 0.9, -1.8] });
    scene.camera.setAspectRatio(kEyeWidth / kEyeHeight);
    return scene;
}

/** The default eye graph, built here as a standalone mono graph. */
function monoLitGraph(device: Device, scene: Scene): RenderGraph {
    const graph = new RenderGraph(device, "StereoViewsMono");
    graph.onResize(kEyeWidth, kEyeHeight);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "GBuffer");
    graph.addPass(createPass(device, "EnvPrefilterPass", { resolution: 256, mipLevels: 6, sampleCount: 256, updatePolicy: "OnChange" }), "Env");
    graph.addPass(createPass(device, "SkyVisibility", { directionalOcclusion: "BentNormal", brdf: "Material", rngMode: "WorldSpace" }), "Sky");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced", skyLighting: "SkyVisibility" }), "Lighting");
    graph.addEdge("Env.envPrefiltered", "Sky.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Sky.envIrradianceSH");
    graph.addEdge("Env.envPrefiltered", "Lighting.envPrefiltered");
    graph.addEdge("Env.envIrradianceSH", "Lighting.envIrradianceSH");
    graph.addEdge("GBuffer.vbuffer", "Sky.vbuffer");
    graph.addEdge("Sky.skyIndirect", "Lighting.skyIndirect");
    graph.addEdge("GBuffer.vbuffer", "Lighting.vbuffer");
    graph.markOutput("Lighting.color");
    graph.setScene(scene);
    return graph;
}

/** The left half (eye 0) or right half (eye 1) of a side-by-side RGBA image. */
function sideBySideHalf(image: Float32Array, eye: StereoEye): Float32Array {
    const half = new Float32Array(kEyeWidth * kEyeHeight * 4);
    for (let y = 0; y < kEyeHeight; y++) {
        const source = (y * 2 * kEyeWidth + eye * kEyeWidth) * 4;
        half.set(image.subarray(source, source + kEyeWidth * 4), y * kEyeWidth * 4);
    }
    return half;
}

gpuTest("StereoViews.zeroIpdMatchesMono: at zero IPD both eyes and both halves equal a mono render bit for bit", async ({ device }) => {
    const scene = makeLitScene(device);
    await warmUp(device, scene);
    for (const projection of ["OffAxis", "ToeIn", "Parallel"]) {
        const [sideBySide, left, right] = await renderStereo(
            device,
            stereoGraph(device, scene, { interpupillaryDistance: 0, projection }).graph,
        );
        const mono = monoLitGraph(device, scene);
        mono.execute(device.renderContext);
        const reference = await read(device, mono.getOutput("Lighting.color")!);
        let lit = 0;
        for (let i = 0; i < reference.length; i += 4) if (reference[i]! + reference[i + 1]! + reference[i + 2]! > 0) lit++;
        if (lit < 0.5 * kEyeWidth * kEyeHeight) throw new Error(`mono render mostly black (${lit} px)`);
        expectEq(bitwiseEqual(left!, reference), true, `${projection}: left eye equals mono`);
        expectEq(bitwiseEqual(right!, reference), true, `${projection}: right eye equals mono`);
        expectEq(bitwiseEqual(sideBySideHalf(sideBySide!, StereoEye.Left), reference), true, `${projection}: left half equals mono`);
        expectEq(bitwiseEqual(sideBySideHalf(sideBySide!, StereoEye.Right), reference), true, `${projection}: right half equals mono`);
    }
});

// A lat-long env map whose colour changes with both angles (16 x 8 texels), so every sky pixel looks up its own direction.
const kGradientEnvMapSize: readonly [number, number] = [16, 8];

/** An HDR env map with a smooth colour gradient in longitude (red), latitude (green) and both (blue). */
function gradientEnvMap(device: Device): EnvMap {
    const [width, height] = kGradientEnvMapSize;
    const data = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [u, v] = [(x + 0.5) / width, (y + 0.5) / height];
            data.set([0.2 + 1.5 * u, 0.2 + 1.5 * v, 0.2 + 1.5 * u * (1 - v), 1], (y * width + x) * 4);
        }
    }
    return new EnvMap(device, { width, height, data } as never);
}

gpuTest(
    "StereoViews.zeroIpdMatchesMonoWithEnvMap: with a varying env map, IPD 0 equals mono bit for bit, sky included",
    async ({ device }) => {
        const scene = makeLitScene(device);
        scene.setEnvMap(gradientEnvMap(device));
        await warmUp(device, scene);
        const [sideBySide, left, right] = await renderStereo(device, stereoGraph(device, scene, { interpupillaryDistance: 0 }).graph);
        const mono = monoLitGraph(device, scene);
        mono.markOutput("GBuffer.posW");
        mono.execute(device.renderContext);
        const reference = await read(device, mono.getOutput("Lighting.color")!);
        const positions = await read(device, mono.getOutput("GBuffer.posW")!);

        // The sky (no geometry) must cover a good part of the frame and show the gradient, not one flat colour.
        const skyColours = new Set<string>();
        let skyPixels = 0;
        for (let pixel = 0; pixel < kEyeWidth * kEyeHeight; pixel++) {
            if (positions[pixel * 4 + 3] !== 0) continue;
            skyPixels++;
            skyColours.add(`${reference[pixel * 4]},${reference[pixel * 4 + 1]},${reference[pixel * 4 + 2]}`);
        }
        log(`mono: ${skyPixels} sky pixels with ${skyColours.size} distinct colours`);
        if (skyPixels < 0.2 * kEyeWidth * kEyeHeight) throw new Error(`too little sky in the mono frame (${skyPixels} px)`);
        if (skyColours.size < 100) throw new Error(`the sky is not the env map gradient (${skyColours.size} distinct colours)`);

        let differing = 0;
        for (let i = 0; i < reference.length; i++) if (left![i] !== reference[i]) differing++;
        log(`left eye vs mono: ${differing} differing components`);
        expectEq(bitwiseEqual(left!, reference), true, "left eye equals mono (sky included)");
        expectEq(bitwiseEqual(right!, reference), true, "right eye equals mono (sky included)");
        expectEq(bitwiseEqual(sideBySideHalf(sideBySide!, StereoEye.Left), reference), true, "left half equals mono");
        expectEq(bitwiseEqual(sideBySideHalf(sideBySide!, StereoEye.Right), reference), true, "right half equals mono");
    },
);

gpuTest("StereoViews.partialOutputs: only sideBySide, or only left, connected renders without validation errors", async ({ device }) => {
    const scene = makeLitScene(device);
    await warmUp(device, scene);
    const rig = { ...kWideRig, projection: "OffAxis" };
    const [fullSideBySide, fullLeft] = await renderStereo(device, stereoGraph(device, scene, rig).graph);
    // Unconnected per-eye outputs get placeholders; one texture on two writable storage bindings would fail validation.
    for (const [outputs, expected] of [
        [["S.sideBySide"], [fullSideBySide!]],
        [["S.left"], [fullLeft!]],
    ] as const) {
        const { graph, pass } = stereoGraph(device, scene, rig, null, kEyeWidth, kEyeHeight, outputs);
        device.gpuDevice.pushErrorScope("validation");
        graph.execute(device.renderContext);
        device.renderContext.submit();
        const error = await device.gpuDevice.popErrorScope();
        expectEq(error?.message ?? null, null, `validation error with only ${outputs.join(", ")} connected`);
        expectEq(graph.getOutput("S.right") ?? null, null, `right output allocated with only ${outputs.join(", ")} connected`);
        for (const [index, output] of outputs.entries()) {
            const image = await read(device, graph.getOutput(output)!);
            expectEq(bitwiseEqual(image, expected[index]!), true, `${output} equals the fully connected render`);
        }
        pass.dispose(device.renderContext);
    }
});

/** Raw readback of a texture, decoded to floats from RGBA16Float or RGBA8Unorm. */
async function readDecoded(device: Device, texture: Texture): Promise<Float32Array> {
    const raw = await device.renderContext.readTextureSubresource(texture);
    if (texture.format === ResourceFormat.RGBA16Float) {
        const halves = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
        return Float32Array.from(halves, (half) => float16ToFloat32(half));
    }
    if (texture.format === ResourceFormat.RGBA8Unorm) return Float32Array.from(raw, (byte) => byte / 255);
    throw new Error(`unexpected format ${ResourceFormat[texture.format]}`);
}

gpuTest(
    "StereoViews.outputFormats: half and unorm outputs are the RGBA32Float eyes converted once, side by side matches per eye",
    async ({ device }) => {
        const scene = makeLitScene(device, kBrightSky);
        await warmUp(device, scene);
        const rig = { ...kWideRig, projection: "OffAxis" };
        const [fullSideBySide, fullLeft, fullRight] = await renderStereo(device, stereoGraph(device, scene, rig).graph);
        expectEq(bitwiseEqual(sideBySideHalf(fullSideBySide!, StereoEye.Left), fullLeft!), true, "left half equals the left output");
        expectEq(bitwiseEqual(sideBySideHalf(fullSideBySide!, StereoEye.Right), fullRight!), true, "right half equals the right output");
        let aboveOne = 0;
        for (const value of fullSideBySide!) if (value > 1) aboveOne++;
        log(`RGBA32Float side by side: ${aboveOne} components above 1 (clamped in RGBA8Unorm)`);
        if (aboveOne === 0) throw new Error("the bright sky should put HDR values into the image");

        for (const outputFormat of ["RGBA16Float", "RGBA8Unorm"]) {
            const { graph } = stereoGraph(device, scene, { ...rig, outputFormat });
            graph.execute(device.renderContext);
            for (const [output, reference] of [
                ["S.sideBySide", fullSideBySide!],
                ["S.left", fullLeft!],
                ["S.right", fullRight!],
            ] as const) {
                const decoded = await readDecoded(device, graph.getOutput(output)!);
                let worst = 0;
                for (let i = 0; i < reference.length; i++) {
                    const value = reference[i]!;
                    const error =
                        outputFormat === "RGBA16Float"
                            ? Math.abs(decoded[i]! - value) / Math.max(Math.abs(value), 2 ** -14) / kHalfUlpRelative
                            : (Math.abs(decoded[i]! - Math.min(Math.max(value, 0), 1)) * 255) / kUnormToleranceSteps;
                    worst = Math.max(worst, error);
                }
                log(`${outputFormat} ${output}: worst error ${worst.toFixed(3)} of the allowance`);
                if (!(worst <= 1)) throw new Error(`${outputFormat} ${output}: conversion error ${worst} of the allowance`);
            }
        }
    },
);

gpuTest("StereoViews.freshGraphsBitwise: two fresh graphs render the same pair bit for bit", async ({ device }) => {
    const scene = makeLitScene(device);
    await warmUp(device, scene);
    const rig = { ...kWideRig, projection: "OffAxis" };
    const firstGraph = stereoGraph(device, scene, rig);
    const first = await renderStereo(device, firstGraph.graph);
    const second = await renderStereo(device, stereoGraph(device, scene, rig).graph);
    first.forEach((image, index) => expectEq(bitwiseEqual(image, second[index]!), true, `output ${index} of fresh graphs`));
    // Memory the pass owns with the default eye graph, for the card's cost line.
    const bytesPerEyePixel = firstGraph.pass.allocatedBytes / (2 * kEyeWidth * kEyeHeight);
    log(`default eye graph: ${firstGraph.pass.allocatedBytes} bytes owned, ${bytesPerEyePixel} bytes per eye pixel`);
});

gpuTest("StereoViews.coldVsConsecutive: a stereo shot after other shots equals a cold render of it", async ({ device }) => {
    const scene = makeScene(device, kSky);
    const make = (): RenderGraph =>
        buildGraph(
            device,
            scene,
            [["StereoViews", "S", { interpupillaryDistance: 0.15, projection: "OffAxis" }]],
            [],
            ["S.sideBySide", "S.left"],
            64,
            64,
        );
    const results = await coldVsConsecutive(device, scene, make, ["S.sideBySide", "S.left"], ["camera-reset", "prime", "explicit"]);
    for (const result of results) {
        log(`${result.method}: ${result.equalFrames}/${result.frames} frames equal (cold drift ${result.coldDrift})`);
        expectEq(result.equalFrames, result.frames, `${result.method}: frames equal to the cold render`);
    }
});

gpuTest(
    "StereoViews.invalidPropertiesRejectedAtomically: a bad update throws and changes neither properties nor images",
    async ({ device }) => {
        const scene = makeScene(device, kSky);
        setPose(scene, kPoseX);
        await warmUp(device, scene);
        const { graph, pass } = stereoGraph(device, scene, { interpupillaryDistance: 0.1, projection: "ToeIn" }, null, 64, 64);
        const before = await renderStereo(device, graph);
        const properties = JSON.stringify(pass.getProperties().toJSON());
        const invalidUpdates: Record<string, unknown>[] = [
            { interpupillaryDistance: 0.3, convergenceDistance: -1 },
            { interpupillaryDistance: 0.3, projection: "Anaglyph" },
            { convergenceDistance: 5, outputFormat: "RGBA8UnormSrgb" },
            { interpupillaryDistance: Number.NaN },
            { viewBudgetMiB: 2.5 },
            { interpupillaryDistance: 0.3, separation: 0.3 },
        ];
        for (const update of invalidUpdates) {
            let threw = false;
            try {
                pass.setProperties(new Properties(update as never));
            } catch {
                threw = true;
            }
            expectEq(threw, true, `update ${JSON.stringify(update)} rejected`);
            expectEq(JSON.stringify(pass.getProperties().toJSON()), properties, "properties after a rejected update");
        }
        const after = await renderStereo(device, graph);
        before.forEach((image, index) => expectEq(bitwiseEqual(image, after[index]!), true, `output ${index} after rejected updates`));
    },
);

gpuTest("StereoViews.eyePipelinePresetsAndWorldSeededZeroIpd", async ({ device }) => {
    // A404 (G72): PathTraced and RasterFull presets render cleanly; at IPD = 0 with rngMode = "WorldSpace",
    // left and right eyes are bit-identical and finite.
    const scene = makeLitScene(device);
    scene.setEnvMap(gradientEnvMap(device));
    await warmUp(device, scene);
    for (const eyePipeline of ["RasterLit", "RasterFull", "PathTraced"] as const) {
        const { graph } = stereoGraph(
            device,
            scene,
            { interpupillaryDistance: 0, eyePipeline, rngMode: "WorldSpace" },
            null,
            64,
            64,
        );
        const [sideBySide, left, right] = await renderStereo(device, graph);
        expectEq(left!.every(Number.isFinite), true, `${eyePipeline}: left finite`);
        expectEq(left!.some((v, idx) => idx % 4 < 3 && v > 0.01), true, `${eyePipeline}: left nonzero`);
        expectEq(bitwiseEqual(left!, right!), true, `${eyePipeline}: IPD=0 WorldSpace left == right bitwise`);
        expectEq(sideBySide!.length, 64 * 64 * 2 * 4, `${eyePipeline}: sideBySide dimensions`);
    }
});

gpuTest("StereoViews.worldSeededRngReducesBinocularSpeckle", async ({ device }) => {
    // A404 (G72): on an off-convergence diffuse wall with exact integer disparity d = 4 pixels (Parallel projection),
    // pixel (x, y) in the left eye and pixel (x - 4, y) in the right eye see the exact same 3D surface point.
    // ScreenSpace RNG hashes different pixel coordinates (100% uncorrelated noise), whereas WorldSpace RNG hashes
    // the quantized 3D world position + primitive ID around the rig midpoint, sharply reducing inter-ocular RMSE.
    const w = 64, h = 64;
    const depth = 4.0;
    const wall = frontFacingRectangle(-6, 6, -6, 6, -depth, 0);
    const mat = { basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 1.0, 0, 0) } };
    const scene = new Scene(device, [wall], [mat]);
    scene.setEnvMap(gradientEnvMap(device));
    scene.camera.setPosition(new float3(0, 0, 0));
    scene.camera.setTarget(new float3(0, 0, -depth));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
    const focalPixels = w / (2 * Math.tan(scene.camera.getFovY() / 2) * scene.camera.getAspectRatio());
    const disparityPx = 4;
    const ipd = (disparityPx * depth) / focalPixels;
    await warmUp(device, scene);

    const { graph: screenG } = stereoGraph(
        device,
        scene,
        { interpupillaryDistance: ipd, projection: "Parallel", eyePipeline: "PathTraced", rngMode: "ScreenSpace" },
        null,
        w,
        h,
    );
    const { graph: worldG } = stereoGraph(
        device,
        scene,
        { interpupillaryDistance: ipd, projection: "Parallel", eyePipeline: "PathTraced", rngMode: "WorldSpace", worldRngQuantizeScale: 1.5 },
        null,
        w,
        h,
    );
    const [, screenL, screenR] = await renderStereo(device, screenG);
    const [, worldL, worldR] = await renderStereo(device, worldG);

    let screenDiffSq = 0, worldDiffSq = 0, count = 0;
    for (let y = 12; y < h - 12; y++) {
        for (let x = 12 + disparityPx; x < w - 12; x++) {
            const jL = (y * w + x) * 4;
            const jR = (y * w + (x - disparityPx)) * 4;
            for (let c = 0; c < 3; c++) {
                const ds = screenL![jL + c]! - screenR![jR + c]!;
                const dw = worldL![jL + c]! - worldR![jR + c]!;
                screenDiffSq += ds * ds;
                worldDiffSq += dw * dw;
            }
            count += 3;
        }
    }
    const screenRmse = Math.sqrt(screenDiffSq / count);
    const worldRmse = Math.sqrt(worldDiffSq / count);
    log(`a404-stereo-speckle: d=${disparityPx}px screenRmse=${screenRmse.toFixed(5)} worldRmse=${worldRmse.toFixed(5)} reduction=${((1 - worldRmse / screenRmse) * 100).toFixed(1)}%`);
    expectEq(worldL!.every(Number.isFinite) && worldR!.every(Number.isFinite), true, "WorldSpace stereo outputs finite");
    expectEq(screenRmse > 0.05, true, `ScreenSpace has measurable inter-ocular noise (${screenRmse})`);
    expectEq(worldRmse < screenRmse * 0.5, true, `WorldSpace reduces off-convergence inter-ocular RMSE by >50% (${worldRmse} < ${screenRmse * 0.5})`);
});
