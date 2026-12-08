/**
 * GlassRefraction tests on synthetic scenes. GBufferRaster provides the V-buffer; every other input is uploaded, so the
 * expectations follow from optics alone (GlassOptics.ts, float64).
 *
 * Screen-space tests (backgroundSource ScreenSpace, reflectionSource EnvMap: the batch-6 behaviour, unchanged): an
 * opaque ground plane at y = 0 and a horizontal glass sheet at y = kSlabTop (one quad, the slab's top face) whose
 * material is set per test:
 *  - the background of a glass pixel lies on the ground where the unrefracted view ray meets it, which is what a
 *    glass-free G-buffer would hold; the test computes it from G.posW and uploads it as backgroundPosW;
 *  - the background image is a checker of that ground position, so a wrong sample position shows as a wrong colour;
 *  - a slab of thickness kSlabTop resting on the ground displaces the ray by the parallel-slab shift, so the expected
 *    sample position is the projection of the ground point plus that shift.
 *
 * Ray-traced tests (the defaults, `seeThrough*`): the backdrop is made of emissive stripes and the scene has no light
 * and no env map, so every traced hit returns exactly its stripe's emission and the expected colour of a glass pixel
 * follows from the CPU ray through the slab; a mirror test reflects an emissive panel in a dense pane.
 */
import {
    EnvMap,
    GltfImporter,
    LightType,
    MaterialType,
    Properties,
    RenderGraph,
    ResourceBindFlags,
    ResourceFormat,
    Scene,
    createPass,
    float2,
    float3,
    float4,
    type Device,
    type RenderPass,
    type Texture,
} from "@web-falcor/falcor";
import {
    GlassRefraction,
    fresnelDielectric,
    refractDirection,
    roughnessBlurTaps,
    slabLateralShift,
    type GlassVector3,
} from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { coldVsConsecutive } from "./fx-helpers.js";
import { bitwiseEqual, camInfo, kSize, log, read } from "./stylize-helpers.js";

// The glass sheet is the top of a slab resting on the ground: its thickness is its height.
const kSlabTop = 0.3;
const kGlassHalfSize = 1.2;
const kGroundHalfSize = 6;
const kGlassIor = 1.5;
const kCheckerCell = 0.2;
const kCheckerLight: GlassVector3 = [0.9, 0.6, 0.2];
const kCheckerDark: GlassVector3 = [0.1, 0.2, 0.5];
const kSkyColor: GlassVector3 = [0.3, 0.5, 0.9];
// The lit frame under test is irrelevant at full transmission (weight 1 replaces it); it only has to be recognisable.
const kOpaqueColor: GlassVector3 = [0.05, 0.07, 0.09];
const kSlabCamera = { position: [0, 2.0, 2.4] as GlassVector3, target: [0, 0, -0.3] as GlassVector3 };
// float32 projection of points ~3 m away and the V-buffer rebuild of the hit vs G.posW: ~1e-4 px measured scale.
const kPixelTolerance = 5e-3;
// Colour: the position tolerance times the steepest bilinear checker slope (0.8 per px), plus float32 rounding.
const kColorTolerance = 5e-3;
const kFresnelTolerance = 1e-4;
const kBlurTolerance = 1e-4;

/** The glass material of a test. Roughness and IoR go through float16 in the material data: keep them exact in f16. */
interface GlassMaterial {
    readonly ior: number;
    readonly roughness: number;
    readonly tint: GlassVector3;
    readonly absorption: GlassVector3;
    readonly thinSurface?: boolean;
}

const kClearGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [1, 1, 1], absorption: [0, 0, 0] };
const kTintedGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [0.9, 0.95, 1], absorption: [0.5, 0.25, 0] };

/** A quad from four corners; the winding must agree with `normal` (counter-clockwise seen from the front). */
function quad(corners: GlassVector3[], materialID: number, normal: GlassVector3 = [0, 1, 0]) {
    const uv = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((corner, i) => ({
            position: new float3(...corner),
            normal: new float3(...normal),
            tangent: new float4(1, 0, 0, 1),
            texCrd: uv[i]!,
        })),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        materialID,
    };
}

function horizontalQuad(height: number, halfSize: number, materialID: number) {
    const h = halfSize;
    return quad(
        [
            [-h, height, h],
            [h, height, h],
            [h, height, -h],
            [-h, height, -h],
        ],
        materialID,
    );
}

/** Ground (material 0) and glass sheet (material 1); optionally a constant sky and a directional light. */
function glassScene(device: Device, glass: GlassMaterial, camera = kSlabCamera, lit = false): Scene {
    const materials = [
        { name: "ground", basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.6, 0, 0) } },
        {
            name: "glass",
            header: { materialType: MaterialType.Standard, ior: glass.ior, thinSurface: glass.thinSurface ?? false },
            basic: {
                baseColor: new float4(1, 1, 1, 1),
                specular: new float4(0, glass.roughness, 0, 0),
                specularTransmission: 1,
                transmission: new float3(...glass.tint),
                volumeAbsorption: new float3(...glass.absorption),
            },
        },
    ];
    const meshes = [horizontalQuad(0, kGroundHalfSize, 0), horizontalQuad(kSlabTop, kGlassHalfSize, 1)];
    const lights = lit ? [{ type: LightType.Directional, dirW: new float3(0.4, -1, 0.3), intensity: new float3(3, 3, 3) }] : [];
    const scene = new Scene(device, meshes, materials, lights);
    if (lit) scene.setEnvMap(new EnvMap(device, { width: 1, height: 1, data: new Float32Array([...kSkyColor, 1]) } as never));
    setCamera(scene, camera);
    return scene;
}

function setCamera(scene: Scene, camera: { position: GlassVector3; target: GlassVector3 }): void {
    scene.camera.setPosition(new float3(...camera.position));
    scene.camera.setTarget(new float3(...camera.target));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
}

/** Uploaded inputs of one frame (RGBA32Float, kSize x kSize). */
interface GlassInputs {
    readonly color: Float32Array;
    readonly background?: Float32Array;
    readonly backgroundPosW?: Float32Array;
    readonly reflection?: Float32Array;
}

/** Readbacks of one frame. */
interface GlassFrame {
    readonly dst: Float32Array;
    readonly transmission: Float32Array;
    readonly refractedPixel: Float32Array;
    readonly posW: Float32Array;
}

/** GBufferRaster "G" feeding the pass under test; the remaining inputs are uploaded per frame. */
class GlassFixture {
    readonly graph: RenderGraph;
    readonly pass: GlassRefraction;
    private mInputs: Texture[] = [];

    constructor(
        private readonly mDevice: Device,
        scene: Scene,
        properties: Record<string, unknown> = {},
    ) {
        this.pass = new GlassRefraction(mDevice, new Properties(properties as never));
        this.graph = new RenderGraph(mDevice, "GlassRefractionTest");
        this.graph.onResize(kSize, kSize);
        this.graph.addPass(createGBuffer(mDevice), "G");
        this.graph.addPass(this.pass, "Glass");
        this.graph.addEdge("G.vbuffer", "Glass.vbuffer");
        for (const output of ["Glass.dst", "Glass.transmission", "Glass.refractedPixel", "G.posW"]) this.graph.markOutput(output);
        this.graph.setScene(scene);
    }

    async render(inputs: GlassInputs): Promise<GlassFrame> {
        this.releaseInputs();
        for (const [name, data] of Object.entries(inputs) as [string, Float32Array | undefined][]) {
            if (!data) continue;
            const texture = this.mDevice.createTexture2D(
                kSize,
                kSize,
                ResourceFormat.RGBA32Float,
                1,
                1,
                data,
                ResourceBindFlags.ShaderResource,
            );
            this.mInputs.push(texture);
            this.graph.setInput(`Glass.${name}`, texture);
        }
        this.graph.execute(this.mDevice.renderContext);
        return {
            dst: await read(this.mDevice, this.graph.getOutput("Glass.dst")!),
            transmission: await read(this.mDevice, this.graph.getOutput("Glass.transmission")!),
            refractedPixel: await read(this.mDevice, this.graph.getOutput("Glass.refractedPixel")!),
            posW: await read(this.mDevice, this.graph.getOutput("G.posW")!),
        };
    }

    private releaseInputs(): void {
        this.mDevice.renderContext.submit();
        for (const texture of this.mInputs) texture.destroy();
        this.mInputs = [];
    }
}

/** GBufferRaster sampling pixel centres, so G.posW and the pass see the same surface point. */
function createGBuffer(device: Device): RenderPass {
    return createPass(device, "GBufferRaster", { samplePattern: "Center" });
}

/** The scene layout of a frame, computed once from G.posW and the glass mask. */
interface SceneLayout {
    readonly camera: ReturnType<typeof camInfo>;
    readonly glassPixels: number[];
    /** Background (glass-free) world position per pixel, w = 0 for sky. */
    readonly backgroundPosW: Float32Array;
    /** Checker colour of the background position per pixel. */
    readonly background: Float32Array;
}

function uniformImage(color: GlassVector3): Float32Array {
    const image = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < kSize * kSize; i++) image.set([...color, 1], i * 4);
    return image;
}

function checkerColor(x: number, z: number): GlassVector3 {
    const parity = (Math.floor(x / kCheckerCell) + Math.floor(z / kCheckerCell)) & 1;
    return parity ? kCheckerLight : kCheckerDark;
}

function normalize(v: GlassVector3): GlassVector3 {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
}

/** Unit view ray from the camera through a world position. */
function viewRay(camera: SceneLayout["camera"], position: ArrayLike<number>): GlassVector3 {
    return normalize([position[0]! - camera.pos[0], position[1]! - camera.pos[1], position[2]! - camera.pos[2]]);
}

/** Lays out the frame: which pixels are glass (from a first render) and the glass-free background behind them. */
async function layoutScene(fixture: GlassFixture, scene: Scene): Promise<SceneLayout> {
    const frame = await fixture.render({ color: uniformImage(kOpaqueColor) });
    const camera = camInfo(scene);
    const glassPixels: number[] = [];
    const backgroundPosW = new Float32Array(kSize * kSize * 4);
    const background = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < kSize * kSize; i++) {
        const position = frame.posW.subarray(i * 4, i * 4 + 4);
        if (position[3] === 0) {
            background.set([...kSkyColor, 1], i * 4);
            continue;
        }
        let ground: GlassVector3 = [position[0]!, position[1]!, position[2]!];
        if (frame.transmission[i]! > 0) {
            glassPixels.push(i);
            const ray = viewRay(camera, position);
            const distance = position[1]! / -ray[1];
            ground = [position[0]! + ray[0] * distance, 0, position[2]! + ray[2] * distance];
        }
        backgroundPosW.set([...ground, 1], i * 4);
        background.set([...checkerColor(ground[0], ground[2]), 1], i * 4);
    }
    return { camera, glassPixels, backgroundPosW, background };
}

/** Continuous pixel position of a world point (pixel x covers [x, x + 1)), as the shader projects it. */
function projectToPixel(camera: SceneLayout["camera"], point: GlassVector3): [number, number] {
    const clip = camera.viewProjRows.map((row) => row[0]! * point[0] + row[1]! * point[1] + row[2]! * point[2] + row[3]!);
    const ndcX = clip[0]! / clip[3]!;
    const ndcY = clip[1]! / clip[3]!;
    return [(0.5 + 0.5 * ndcX) * kSize, (0.5 - 0.5 * ndcY) * kSize];
}

/** Bilinear value of an RGBA image at a continuous pixel position, clamped to the edge (the shader's lookup). */
function bilinear(image: Float32Array, x: number, y: number): GlassVector3 {
    const clampedX = Math.min(Math.max(x, 0.5), kSize - 0.5) - 0.5;
    const clampedY = Math.min(Math.max(y, 0.5), kSize - 0.5) - 0.5;
    const x0 = Math.floor(clampedX);
    const y0 = Math.floor(clampedY);
    const fx = clampedX - x0;
    const fy = clampedY - y0;
    const texel = (px: number, py: number, channel: number): number =>
        image[(Math.min(Math.max(py, 0), kSize - 1) * kSize + Math.min(Math.max(px, 0), kSize - 1)) * 4 + channel]!;
    const result: GlassVector3 = [0, 0, 0];
    for (let channel = 0; channel < 3; channel++) {
        const top = texel(x0, y0, channel) * (1 - fx) + texel(x0 + 1, y0, channel) * fx;
        const bottom = texel(x0, y0 + 1, channel) * (1 - fx) + texel(x0 + 1, y0 + 1, channel) * fx;
        result[channel] = top * (1 - fy) + bottom * fy;
    }
    return result;
}

function pixelCenter(index: number): [number, number] {
    return [(index % kSize) + 0.5, Math.floor(index / kSize) + 0.5];
}

function rgbAt(image: Float32Array, index: number): GlassVector3 {
    return [image[index * 4]!, image[index * 4 + 1]!, image[index * 4 + 2]!];
}

function maxDifference(a: GlassVector3, b: readonly [number, number, number]): number {
    return Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]));
}

/** True when the rgba of pixel `index` is bitwise equal in two images. */
function pixelBitwiseEqual(a: Float32Array, b: Float32Array, index: number): boolean {
    const wordsA = new Uint32Array(a.buffer, a.byteOffset + index * 16, 4);
    const wordsB = new Uint32Array(b.buffer, b.byteOffset + index * 16, 4);
    return wordsA.every((word, channel) => word === wordsB[channel]);
}

/** Pixels outside `glassPixels` whose dst differs from color in any bit. */
function changedOpaquePixels(dst: Float32Array, color: Float32Array, glassPixels: number[]): number {
    const glass = new Set(glassPixels);
    let changed = 0;
    for (let i = 0; i < kSize * kSize; i++) if (!glass.has(i) && !pixelBitwiseEqual(dst, color, i)) changed++;
    return changed;
}

function throws(action: () => void): boolean {
    try {
        action();
        return false;
    } catch {
        return true;
    }
}

const kMinimumGlassPixels = 500;
// The batch-6 screen-space behaviour: the background and reflection come from the uploaded inputs and the env map.
const kScreenSpace = { backgroundSource: "ScreenSpace", reflectionSource: "EnvMap" } as const;

gpuTest("GlassRefraction.slabOffsetMatchesSnell", async ({ device }) => {
    const scene = glassScene(device, kTintedGlass);
    const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    expectEq(layout.glassPixels.length >= kMinimumGlassPixels, true, `glass covers enough pixels (${layout.glassPixels.length})`);
    const color = uniformImage(kOpaqueColor);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });

    let checked = 0;
    let maxPositionError = 0;
    let maxColorError = 0;
    let colorFailures = 0;
    let shiftSum = 0;
    const normal: GlassVector3 = [0, 1, 0];
    for (const index of layout.glassPixels) {
        const position = frame.posW.subarray(index * 4, index * 4 + 3);
        const incident = viewRay(layout.camera, position);
        const cosIncident = -incident[1];
        const refraction = refractDirection(incident, normal, 1 / kTintedGlass.ior);
        const shift = slabLateralShift(incident, refraction, cosIncident, kSlabTop);
        const ground = layout.backgroundPosW.subarray(index * 4, index * 4 + 3);
        const groundPoint: GlassVector3 = [ground[0]!, ground[1]!, ground[2]!];
        const original = projectToPixel(layout.camera, groundPoint);
        const displaced = projectToPixel(layout.camera, [groundPoint[0] + shift[0], groundPoint[1] + shift[1], groundPoint[2] + shift[2]]);
        const [centerX, centerY] = pixelCenter(index);
        const expectedX = centerX + displaced[0] - original[0];
        const expectedY = centerY + displaced[1] - original[1];
        // Positions the clamp moves are covered by the clamp rule, not by Snell.
        if (expectedX < 0.5 || expectedY < 0.5 || expectedX > kSize - 0.5 || expectedY > kSize - 0.5) continue;
        checked++;
        shiftSum += Math.hypot(expectedX - centerX, expectedY - centerY);
        const positionError = Math.hypot(frame.refractedPixel[index * 2]! - expectedX, frame.refractedPixel[index * 2 + 1]! - expectedY);
        maxPositionError = Math.max(maxPositionError, positionError);

        const fresnel = fresnelDielectric(cosIncident, 1 / kTintedGlass.ior);
        const pathLength = kSlabTop / refraction.cosTransmitted;
        const behind = bilinear(layout.background, expectedX, expectedY);
        // Two-interface Fresnel for a thick slab (entry + exit, equal by reciprocity for parallel faces).
        const twoInterfaceTransmittance = (1 - fresnel) * (1 - fresnel);
        const expected = [0, 1, 2].map(
            (c) => twoInterfaceTransmittance * kTintedGlass.tint[c]! * Math.exp(-kTintedGlass.absorption[c]! * pathLength) * behind[c]!,
        ) as GlassVector3;
        const colorError = maxDifference(rgbAt(frame.dst, index), expected);
        maxColorError = Math.max(maxColorError, colorError);
        if (!(colorError <= kColorTolerance)) colorFailures++;
    }
    const meanShift = shiftSum / Math.max(checked, 1);
    log(
        `GlassRefraction slab: ${checked} glass px, mean shift ${meanShift.toFixed(2)} px, max position error ${maxPositionError.toExponential(2)} px`,
    );
    log(`GlassRefraction slab: max colour error ${maxColorError.toExponential(2)}, ${colorFailures} px above ${kColorTolerance}`);
    expectEq(checked >= kMinimumGlassPixels, true, "enough on-screen refracted samples");
    expectEq(meanShift > 2, true, `the refraction visibly displaces the background (mean ${meanShift} px)`);
    expectEq(maxPositionError <= kPixelTolerance, true, `refracted sample position within ${kPixelTolerance} px (max ${maxPositionError})`);
    expectEq(colorFailures, 0, "colour = Fresnel-weighted, tinted, absorbed background at the refracted position");
    expectEq(changedOpaquePixels(frame.dst, color, layout.glassPixels), 0, "pixels without glass are untouched bit for bit");
});

gpuTest("GlassRefraction.fresnelMatchesDielectricFormula", async ({ device }) => {
    // Reflection input white and background black: a glass pixel shows its Fresnel reflectance.
    const poses = {
        normal: { position: [0, 3.0, 0.3] as GlassVector3, target: [0, 0, 0] as GlassVector3 },
        grazing: { position: [0, 0.45, 2.0] as GlassVector3, target: [0, 0.3, -1.0] as GlassVector3 },
    };
    const extremes: { pose: string; cosIncident: number; gpu: number; cpu: number }[] = [];
    for (const [pose, camera] of Object.entries(poses)) {
        const scene = glassScene(device, kClearGlass, camera);
        const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Thin" });
        const layout = await layoutScene(fixture, scene);
        const frame = await fixture.render({
            color: uniformImage(kOpaqueColor),
            background: uniformImage([0, 0, 0]),
            reflection: uniformImage([1, 1, 1]),
        });
        expectEq(layout.glassPixels.length >= kMinimumGlassPixels, true, `${pose}: glass covers enough pixels`);
        let maxError = 0;
        let extreme = { cosIncident: pose === "normal" ? -1 : 2, gpu: 0, cpu: 0 };
        for (const index of layout.glassPixels) {
            const cosIncident = -viewRay(layout.camera, frame.posW.subarray(index * 4, index * 4 + 3))[1];
            const cpu = fresnelDielectric(cosIncident, 1 / kGlassIor);
            const gpu = frame.dst[index * 4]!;
            maxError = Math.max(maxError, Math.abs(gpu - cpu));
            const moreExtreme = pose === "normal" ? cosIncident > extreme.cosIncident : cosIncident < extreme.cosIncident;
            if (moreExtreme) extreme = { cosIncident, gpu, cpu };
        }
        log(`GlassRefraction Fresnel ${pose}: max |F_gpu - F_cpu| ${maxError.toExponential(2)} over ${layout.glassPixels.length} px`);
        log(
            `GlassRefraction Fresnel ${pose}: cos i ${extreme.cosIncident.toFixed(4)}: F gpu ${extreme.gpu.toFixed(5)}, cpu ${extreme.cpu.toFixed(5)}`,
        );
        expectEq(maxError <= kFresnelTolerance, true, `${pose}: F within ${kFresnelTolerance} of the exact formula (max ${maxError})`);
        extremes.push({ pose, ...extreme });
    }
    const [normal, grazing] = extremes;
    const ratioGpu = grazing!.gpu / normal!.gpu;
    const ratioCpu = grazing!.cpu / normal!.cpu;
    log(`GlassRefraction Fresnel grazing / normal: gpu ${ratioGpu.toFixed(3)}, cpu ${ratioCpu.toFixed(3)}`);
    expectEq(normal!.cosIncident > 0.95 && grazing!.cosIncident < 0.15, true, "the poses reach near-normal and grazing incidence");
    expectEq(Math.abs(ratioGpu - ratioCpu) <= 1e-2 * ratioCpu, true, "grazing / normal reflectance ratio matches");
});

gpuTest("GlassRefraction.unitIorPassesBackgroundThrough", async ({ device }) => {
    // Index-matched, smooth, untinted glass is invisible: the background comes through bit for bit, even as a slab.
    const scene = glassScene(device, { ...kClearGlass, ior: 1 });
    const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    const color = uniformImage(kOpaqueColor);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });
    let different = 0;
    for (const index of layout.glassPixels) if (!pixelBitwiseEqual(frame.dst, layout.background, index)) different++;
    log(`GlassRefraction IoR 1: ${different} of ${layout.glassPixels.length} glass px differ from the background`);
    expectEq(layout.glassPixels.length >= kMinimumGlassPixels, true, "glass covers enough pixels");
    expectEq(different, 0, "glass pixels = background bit for bit");
    expectEq(changedOpaquePixels(frame.dst, color, layout.glassPixels), 0, "other pixels = color bit for bit");
});

gpuTest("GlassRefraction.opaquePixelsUntouchedAndZeroStrengthBypasses", async ({ device }) => {
    const scene = glassScene(device, kTintedGlass);
    // A colour with values no shading would produce (negative, huge, tiny) so any arithmetic on it would show.
    const color = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < color.length; i++) color[i] = [-0.75, 12345.678, 1e-30, 0.333][i % 4]! * (1 + (i % 7));
    const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });
    expectEq(changedOpaquePixels(frame.dst, color, layout.glassPixels), 0, "pixels without glass are untouched bit for bit");
    expectEq(
        layout.glassPixels.some((index) => !pixelBitwiseEqual(frame.dst, color, index)),
        true,
        "glass pixels change (control)",
    );

    const bypass = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop, strength: 0 });
    const bypassed = await bypass.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });
    expectEq(bitwiseEqual(bypassed.dst, color), true, "strength 0: dst = color bit for bit");
    expectEq(
        bypassed.transmission.every((weight) => weight === 0),
        true,
        "strength 0: no pixel is blended",
    );
});

gpuTest("GlassRefraction.roughnessBlurMatchesKernel", async ({ device }) => {
    // Index-matched rough thin glass: no Fresnel, no shift, only the Gaussian of sigma = roughness * roughnessBlur.
    const roughness = 0.5;
    const roughnessBlur = 6;
    const scene = glassScene(device, { ...kClearGlass, ior: 1, roughness });
    const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Thin", roughnessBlur });
    const layout = await layoutScene(fixture, scene);
    const frame = await fixture.render({ color: uniformImage(kOpaqueColor), background: layout.background });
    const taps = roughnessBlurTaps(roughness * roughnessBlur);
    let maxError = 0;
    let blurred = 0;
    for (const index of layout.glassPixels) {
        const [x, y] = pixelCenter(index);
        let expected: GlassVector3 = [0, 0, 0];
        for (const tap of taps) {
            const value = bilinear(layout.background, x + tap.offsetX, y + tap.offsetY);
            expected = [expected[0] + tap.weight * value[0], expected[1] + tap.weight * value[1], expected[2] + tap.weight * value[2]];
        }
        maxError = Math.max(maxError, maxDifference(rgbAt(frame.dst, index), expected));
        if (maxDifference(rgbAt(frame.dst, index), rgbAt(layout.background, index)) > 0.05) blurred++;
    }
    log(
        `GlassRefraction blur sigma ${roughness * roughnessBlur} px: max error ${maxError.toExponential(2)}, ${blurred} px visibly blurred`,
    );
    expectEq(maxError <= kBlurTolerance, true, `blur matches the CPU kernel within ${kBlurTolerance} (max ${maxError})`);
    expectEq(blurred > 0.1 * layout.glassPixels.length, true, "the blur visibly softens the checker edges");
});

gpuTest("GlassRefraction.freshGraphsRepeatBitwise", async ({ device }) => {
    const scene = glassScene(device, { ...kTintedGlass, roughness: 0.25 });
    const properties = { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 4 };
    const first = new GlassFixture(device, scene, properties);
    const layout = await layoutScene(first, scene);
    const inputs = { color: uniformImage(kOpaqueColor), background: layout.background, backgroundPosW: layout.backgroundPosW };
    const a = await first.render(inputs);
    const again = await first.render(inputs);
    const b = await new GlassFixture(device, scene, properties).render(inputs);
    for (const [name, other] of [
        ["second execute", again],
        ["fresh graph", b],
    ] as const) {
        expectEq(bitwiseEqual(a.dst, other.dst), true, `${name}: dst bit for bit`);
        expectEq(bitwiseEqual(a.refractedPixel, other.refractedPixel), true, `${name}: refractedPixel bit for bit`);
        expectEq(bitwiseEqual(a.transmission, other.transmission), true, `${name}: transmission bit for bit`);
    }
});

gpuTest("GlassRefraction.coldVsConsecutive", async ({ device }) => {
    // Full raster chain: DeferredLighting shades the frame, GlassRefraction refracts it (background = the same frame).
    const scene = glassScene(device, { ...kTintedGlass, roughness: 0.25 }, kSlabCamera, true);
    const outputs = ["Glass.dst", "Glass.refractedPixel"];
    const makeGraph = () => {
        const graph = new RenderGraph(device, "GlassRefractionCold");
        graph.onResize(kSize, kSize);
        graph.addPass(createGBuffer(device), "G");
        graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "L");
        graph.addPass(
            new GlassRefraction(device, new Properties({ ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 4 })),
            "Glass",
        );
        graph.addEdge("G.vbuffer", "L.vbuffer");
        graph.addPass(createPass(device, "SkyVisibility", {}), "Sky");
        graph.addEdge("G.vbuffer", "Sky.vbuffer");
        graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
        graph.addEdge("G.vbuffer", "Glass.vbuffer");
        graph.addEdge("L.color", "Glass.color");
        for (const output of [...outputs, "G.posW"]) graph.markOutput(output);
        graph.setScene(scene);
        return graph;
    };
    const results = await coldVsConsecutive(device, scene, makeGraph, outputs, ["camera-reset", "none"]);
    for (const result of results) {
        log(`GlassRefraction cold vs consecutive [${result.method}]: ${result.equalFrames}/${result.frames} frames bitwise equal`);
        expectEq(result.equalFrames, result.frames, `stateless: cold = consecutive (${result.method})`);
    }
});

gpuTest("GlassRefraction.invalidPropertiesRejectedAtomically", async ({ device }) => {
    const scene = glassScene(device, kTintedGlass);
    const fixture = new GlassFixture(device, scene, { ...kScreenSpace, thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 3 });
    const layout = await layoutScene(fixture, scene);
    const inputs = { color: uniformImage(kOpaqueColor), background: layout.background, backgroundPosW: layout.backgroundPosW };
    const before = await fixture.render(inputs);
    const properties = JSON.stringify(fixture.pass.getProperties().toJSON());
    const invalidUpdates: Record<string, unknown>[] = [
        { thicknessModel: "Solid" },
        { thicknessModel: 2 },
        { thickness: -0.1 },
        { thickness: 101 },
        { backgroundDistance: 0 },
        { roughnessBlur: 65 },
        { roughnessBlur: Number.NaN },
        { backgroundSource: "Raster" },
        { backgroundSource: 0 },
        { reflectionSource: "Screen" },
        { roughRays: 0 },
        { roughRays: 17 },
        { roughRays: 2.5 },
        { shadowsThroughGlass: 1 },
        { skyVisibility: "On" },
        { offscreen: "Mirror" },
        { envReflection: 1 },
        { strength: 1.5 },
        { ior: 1.33 },
        // A valid change in the same update must not be applied either.
        { thickness: 0.01, strength: -1 },
    ];
    for (const update of invalidUpdates) {
        expectEq(
            throws(() => fixture.pass.setProperties(new Properties(update as never))),
            true,
            `rejects ${JSON.stringify(update)}`,
        );
        expectEq(JSON.stringify(fixture.pass.getProperties().toJSON()), properties, `state unchanged after ${JSON.stringify(update)}`);
    }
    const after = await fixture.render(inputs);
    expectEq(bitwiseEqual(before.dst, after.dst), true, "output unchanged after the rejected updates");
    fixture.pass.setProperties(fixture.pass.getProperties());
    expectEq(JSON.stringify(fixture.pass.getProperties().toJSON()), properties, "getProperties round-trips through setProperties");
});

// ---------------------------------------------------------------------------------------------------------------------
// Ray-traced background and reflection (the defaults).

// Emissive backdrop stripes on the ground, parallel to z: stripe k covers x in [kStripeStart + k w, kStripeStart + (k + 1) w).
const kStripeWidth = 0.25;
const kStripeStart = -3;
const kStripeCount = 24;
// Colours, tint and absorption are exact in float16 (the material data stores them so), so the expectation is exact.
const kStripeColors: readonly GlassVector3[] = [
    [0.875, 0.3125, 0.125],
    [0.125, 0.75, 0.25],
    [0.25, 0.3125, 0.9375],
];
const kSeeThroughGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [0.875, 0.9375, 1], absorption: [0.5, 0.25, 0] };
// The slab under the sheet at y = kSlabTop is thinner than its height above the ground, so the ray leaves the slab's
// back face (y = 0.1) before it meets the backdrop and the test sees the shift of the exit ray, not a hit inside.
const kSeeThroughThickness = 0.2;
// Hits whose CPU x lies this close to a stripe border are not colour-checked: float32 traversal vs float64 (~1e-5).
const kStripeBorderMargin = 1e-3;
// Position of the projected backdrop hit: float32 traversal and projection of points ~3 m away, ~1e-4 px.
const kTracedPixelTolerance = 1e-2;
// Colour of exactly known emission through float32 Fresnel and Beer-Lambert.
const kTracedColorTolerance = 1e-4;
// Mirror test: a dense pane (IoR 2.5, F0 = 0.18; exact in float16) at y = 0 reflects an emissive panel facing down.
const kMirrorIor = 2.5;
const kPanelHeight = 1.0;
const kPanelMin: [number, number] = [-0.5, -1.4];
const kPanelMax: [number, number] = [0.5, -0.5];
const kPanelEmission: GlassVector3 = [2.0, 1.5, 0.5];
const kMinimumMirrorPixels = 200;

function stripeIndex(x: number): number {
    return Math.floor((x - kStripeStart) / kStripeWidth);
}

/** Ground of emissive stripes (materials 0-2, black base colour) under a glass sheet at kSlabTop (material 3), or `glassMesh`. */
function stripeScene(
    device: Device,
    glass: GlassMaterial,
    glassMesh?: ReturnType<typeof quad>,
    blend?: (materialID: number) => ReturnType<typeof quad>,
    blendMaterial?: Record<string, unknown>,
): Scene {
    const materials: Record<string, unknown>[] = kStripeColors.map((color, i) => ({
        name: `stripe${i}`,
        header: { emissive: true },
        basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0), emissive: new float3(...color) },
    }));
    materials.push(glassMaterialDesc(glass));
    const meshes = [];
    for (let k = 0; k < kStripeCount; k++) {
        const x0 = kStripeStart + k * kStripeWidth;
        const x1 = x0 + kStripeWidth;
        const z = kGroundHalfSize;
        meshes.push(
            quad(
                [
                    [x0, 0, z],
                    [x1, 0, z],
                    [x1, 0, -z],
                    [x0, 0, -z],
                ],
                k % kStripeColors.length,
            ),
        );
    }
    meshes.push(glassMesh ?? horizontalQuad(kSlabTop, kGlassHalfSize, kStripeColors.length));
    if (blend) {
        // glTF BLEND, base colour alpha 0.5: the one material that switches the scene to SCENE_HAS_ALPHA_BLEND.
        materials.push(blendMaterial ?? {
            name: "blend",
            header: { alphaBlend: true, doubleSided: true },
            basic: { baseColor: new float4(0.4, 0.6, 0.8, 0.5), specular: new float4(0, 1, 0, 0) },
        });
        meshes.push(blend(materials.length - 1));
    }
    const scene = new Scene(device, meshes, materials as never, []);
    setCamera(scene, kSlabCamera);
    return scene;
}

/** A glass pane at y = 0 (material 1) under an emissive panel facing down at kPanelHeight (material 0). */
function mirrorScene(device: Device): Scene {
    const [x0, z0] = kPanelMin;
    const [x1, z1] = kPanelMax;
    const panel = quad(
        [
            [x0, kPanelHeight, z0],
            [x1, kPanelHeight, z0],
            [x1, kPanelHeight, z1],
            [x0, kPanelHeight, z1],
        ],
        0,
        [0, -1, 0],
    );
    const materials = [
        {
            name: "panel",
            header: { emissive: true },
            basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0), emissive: new float3(...kPanelEmission) },
        },
        glassMaterialDesc({ ior: kMirrorIor, roughness: 0, tint: [0, 0, 0], absorption: [0, 0, 0] }),
    ];
    const scene = new Scene(device, [panel, horizontalQuad(0, kGroundHalfSize, 1)], materials as never, []);
    setCamera(scene, kSlabCamera);
    return scene;
}

function glassMaterialDesc(glass: GlassMaterial) {
    return {
        name: "glass",
        header: { materialType: MaterialType.Standard, ior: glass.ior, thinSurface: glass.thinSurface ?? false },
        basic: {
            baseColor: new float4(1, 1, 1, 1),
            specular: new float4(0, glass.roughness, 0, 0),
            specularTransmission: 1,
            transmission: new float3(...glass.tint),
            volumeAbsorption: new float3(...glass.absorption),
        },
    };
}

/** A colour with values no shading produces (negative, huge, tiny), so any arithmetic on an untouched pixel shows. */
function unusualImage(): Float32Array {
    const color = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < color.length; i++) color[i] = [-0.75, 12345.678, 1e-30, 0.333][i % 4]! * (1 + (i % 7));
    return color;
}

function glassPixelsOf(frame: GlassFrame): number[] {
    const pixels: number[] = [];
    for (let i = 0; i < kSize * kSize; i++) if (frame.transmission[i]! > 0) pixels.push(i);
    return pixels;
}

function addScaled(origin: GlassVector3, direction: GlassVector3, distance: number): GlassVector3 {
    return [origin[0] + direction[0] * distance, origin[1] + direction[1] * distance, origin[2] + direction[2] * distance];
}

gpuTest("GlassRefraction.seeThroughShowsBackdropShifted", async ({ device }) => {
    // No background input: the pass traces the slab's exit ray to the emissive stripes and shows their colour there.
    const scene = stripeScene(device, kSeeThroughGlass);
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSeeThroughThickness });
    const color = unusualImage();
    const frame = await fixture.render({ color });
    const camera = camInfo(scene);
    const glassPixels = glassPixelsOf(frame);
    expectEq(glassPixels.length >= kMinimumGlassPixels, true, `glass covers enough pixels (${glassPixels.length})`);

    const normal: GlassVector3 = [0, 1, 0];
    let checked = 0;
    let stripeChanges = 0;
    let colorFailures = 0;
    let maxColorError = 0;
    let maxPositionError = 0;
    let shiftSum = 0;
    for (const index of glassPixels) {
        const position = frame.posW.subarray(index * 4, index * 4 + 3);
        const surface: GlassVector3 = [position[0]!, position[1]!, position[2]!];
        const incident = viewRay(camera, position);
        const cosIncident = -incident[1];
        const refraction = refractDirection(incident, normal, 1 / kSeeThroughGlass.ior);
        const insideLength = kSeeThroughThickness / refraction.cosTransmitted;
        const exit = addScaled(surface, refraction.direction!, insideLength);
        const backdrop = addScaled(exit, incident, exit[1] / -incident[1]);
        const unshifted = addScaled(surface, incident, surface[1] / -incident[1]);
        const [expectedX, expectedY] = projectToPixel(camera, backdrop);
        const [straightX, straightY] = projectToPixel(camera, unshifted);
        shiftSum += Math.hypot(expectedX - straightX, expectedY - straightY);
        maxPositionError = Math.max(
            maxPositionError,
            Math.hypot(frame.refractedPixel[index * 2]! - expectedX, frame.refractedPixel[index * 2 + 1]! - expectedY),
        );
        const stripe = stripeIndex(backdrop[0]);
        const borderDistance = Math.abs(
            backdrop[0] - (kStripeStart + Math.round((backdrop[0] - kStripeStart) / kStripeWidth) * kStripeWidth),
        );
        if (borderDistance < kStripeBorderMargin || stripe < 0 || stripe >= kStripeCount) continue;
        checked++;
        if (stripe !== stripeIndex(unshifted[0])) stripeChanges++;
        // No light, no env, nothing above the sheet: the reflection is black and the hit returns its emission only.
        const emission = kStripeColors[stripe % kStripeColors.length]!;
        const fresnel = fresnelDielectric(cosIncident, 1 / kSeeThroughGlass.ior);
        // Two-interface Fresnel for a thick slab (entry + exit, equal by reciprocity for parallel faces).
        const twoInterfaceTransmittance = (1 - fresnel) * (1 - fresnel);
        const expected = [0, 1, 2].map(
            (c) => twoInterfaceTransmittance * kSeeThroughGlass.tint[c]! * Math.exp(-kSeeThroughGlass.absorption[c]! * insideLength) * emission[c]!,
        ) as GlassVector3;
        const error = maxDifference(rgbAt(frame.dst, index), expected);
        maxColorError = Math.max(maxColorError, error);
        if (!(error <= kTracedColorTolerance)) colorFailures++;
    }
    const meanShift = shiftSum / glassPixels.length;
    log(
        `GlassRefraction see-through: ${glassPixels.length} glass px, ${checked} colour-checked, ${stripeChanges} show another stripe than the unrefracted ray`,
    );
    log(
        `GlassRefraction see-through: mean shift ${meanShift.toFixed(2)} px, max position error ${maxPositionError.toExponential(2)} px, max colour error ${maxColorError.toExponential(2)}`,
    );
    expectEq(checked >= kMinimumGlassPixels, true, "enough glass pixels away from stripe borders");
    expectEq(meanShift > 2, true, `the slab visibly shifts the backdrop (mean ${meanShift} px)`);
    expectEq(stripeChanges > 0.05 * checked, true, "the shift changes which stripe many pixels show");
    expectEq(
        maxPositionError <= kTracedPixelTolerance,
        true,
        `projected backdrop hit within ${kTracedPixelTolerance} px (max ${maxPositionError})`,
    );
    expectEq(colorFailures, 0, "colour = Fresnel-weighted, tinted, absorbed emission of the stripe behind the shifted ray");
    expectEq(changedOpaquePixels(frame.dst, color, glassPixels), 0, "pixels without glass are untouched bit for bit");
});

gpuTest("GlassRefraction.seeThroughReflectsSceneObject", async ({ device }) => {
    // Black transmission colour: a glass pixel shows only F times what its mirror ray hits (panel emission or nothing).
    const scene = mirrorScene(device);
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Thin" });
    const color = unusualImage();
    const frame = await fixture.render({ color });
    const camera = camInfo(scene);
    const glassPixels = glassPixelsOf(frame);
    let panelPixels = 0;
    let skyPixels = 0;
    let failures = 0;
    let maxError = 0;
    for (const index of glassPixels) {
        const position = frame.posW.subarray(index * 4, index * 4 + 3);
        const incident = viewRay(camera, position);
        const mirror: GlassVector3 = [incident[0], -incident[1], incident[2]];
        const distance = (kPanelHeight - position[1]!) / mirror[1];
        const x = position[0]! + mirror[0] * distance;
        const z = position[2]! + mirror[2] * distance;
        const inside = Math.min(x - kPanelMin[0], kPanelMax[0] - x, z - kPanelMin[1], kPanelMax[1] - z);
        if (Math.abs(inside) < kStripeBorderMargin) continue;
        const fresnel = fresnelDielectric(-incident[1], 1 / kMirrorIor);
        const expected = (inside > 0 ? kPanelEmission.map((e) => fresnel * e) : [0, 0, 0]) as GlassVector3;
        if (inside > 0) panelPixels++;
        else skyPixels++;
        const error = maxDifference(rgbAt(frame.dst, index), expected);
        maxError = Math.max(maxError, error);
        if (!(error <= kTracedColorTolerance)) failures++;
    }
    log(
        `GlassRefraction mirror: ${panelPixels} px reflect the panel, ${skyPixels} reflect nothing, max error ${maxError.toExponential(2)}`,
    );
    expectEq(panelPixels >= kMinimumMirrorPixels && skyPixels >= kMinimumMirrorPixels, true, "the reflection shows panel and empty sky");
    expectEq(failures, 0, "glass = Fresnel reflectance times the panel's emission where the mirror ray hits it, else black");
    expectEq(changedOpaquePixels(frame.dst, color, glassPixels), 0, "pixels without glass (the panel itself) are untouched bit for bit");
});

// An opaque card above the glass that shadows part of the ground behind it (directional light kLitLightDirection).
const kCardHeight = 1.0;
const kCardMin: [number, number] = [-0.4, -0.2];
const kCardMax: [number, number] = [0.4, 0.4];
// Mirrors the light of glassScene(lit = true).
const kLitLightDirection: GlassVector3 = [0.4, -1, 0.3];
// Ray-traced vs rasterised position of the same ground point (~1e-5 scene units) under smooth lighting.
const kShadingTolerance = 1e-3;
const kMinimumShadowedPixels = 50;

/** Lit ground, a shadowing card and optionally index-matched thin glass: the glass-free twin is the same without it. */
function shadedScene(device: Device, withGlass: boolean): Scene {
    const [x0, z0] = kCardMin;
    const [x1, z1] = kCardMax;
    const card = quad(
        [
            [x0, kCardHeight, z1],
            [x1, kCardHeight, z1],
            [x1, kCardHeight, z0],
            [x0, kCardHeight, z0],
        ],
        0,
    );
    const materials: Record<string, unknown>[] = [
        { name: "ground", basic: { baseColor: new float4(0.8, 0.8, 0.8, 1), specular: new float4(0, 0.6, 0, 0) } },
        glassMaterialDesc({ ior: 1, roughness: 0, tint: [1, 1, 1], absorption: [0, 0, 0], thinSurface: true }),
    ];
    const meshes = [horizontalQuad(0, kGroundHalfSize, 0), card];
    if (withGlass) meshes.push(horizontalQuad(kSlabTop, kGlassHalfSize, 1));
    const lights = [{ type: LightType.Directional, dirW: new float3(...kLitLightDirection), intensity: new float3(3, 3, 3) }];
    const scene = new Scene(device, meshes, materials as never, lights);
    setCamera(scene, kSlabCamera);
    return scene;
}

/** DeferredLighting's frame of a scene: direct lighting with ray-traced shadows. */
async function deferredFrame(device: Device, scene: Scene): Promise<Float32Array> {
    const graph = new RenderGraph(device, "GlassSeeThroughReference");
    graph.onResize(kSize, kSize);
    graph.addPass(createGBuffer(device), "G");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "RayTraced", skyLighting: "Off" }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.markOutput("L.color");
    graph.setScene(scene);
    graph.execute(device.renderContext);
    return read(device, graph.getOutput("L.color")!);
}

async function checkLampEmission(device: Device, wired: boolean) {
    const scene = await GltfImporter.importFromUrl(device, "/tests/gpu/assets/glass-lamp-emission.gltf");
    scene.camera.setAspectRatio(1);
    if (wired) scene.setEnvMap(new EnvMap(device, {
        width: 1, height: 1, data: new Float32Array([0, 0, 0, 1]),
    }));
    const graph = new RenderGraph(device, "GlassLampEmission");
    graph.onResize(kSize, kSize);
    graph.addPass(createGBuffer(device), "G");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: wired, requirePrefiltered: wired }), "L");
    graph.addPass(new GlassRefraction(device, new Properties({requirePrefiltered: wired})), "Glass");
    if (wired) {
        graph.addPass(createPass(device, "EnvPrefilterPass", {resolution: 32, mipLevels: 6, sampleCount: 64}), "Env");
        graph.addPass(createPass(device, "SkyVisibility", {requirePrefiltered: true}), "Sky");
        for (const id of ["L", "Sky", "Glass"]) {
            graph.addEdge("Env.envPrefiltered", id + ".envPrefiltered");
            graph.addEdge("Env.envIrradianceSH", id + ".envIrradianceSH");
        }
        graph.addEdge("G.vbuffer", "Sky.vbuffer");
        graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
    }
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.vbuffer", "Glass.vbuffer");
    graph.addEdge("L.color", "Glass.color");
    for (const output of ["G.posW", "L.color", "Glass.dst", "Glass.transmission"]) graph.markOutput(output);
    graph.setScene(scene);
    graph.execute(device.renderContext);

    const positions = await read(device, graph.getOutput("G.posW")!);
    const lit = await read(device, graph.getOutput("L.color")!);
    const composited = await read(device, graph.getOutput("Glass.dst")!);
    const weights = await read(device, graph.getOutput("Glass.transmission")!);
    const scenarios = [
        { name: "exposed emissive bulb", x: -1.65, usesTransmission: false, surface: [4, 2, 1], result: [4, 2, 1] },
        { name: "emissive bulb behind glass", x: -0.55, usesTransmission: true, surface: [0, 0, 0], result: [3.84, 1.92, 0.96] },
        { name: "unlit bulb behind glass", x: 0.55, usesTransmission: true, surface: [0, 0, 0], result: [0.96, 0.48, 0.24] },
        { name: "emissive transmissive bulb", x: 1.65, usesTransmission: true, surface: [4, 2, 1], result: [4, 2, 1] },
    ] as const;
    for (const { name, x, usesTransmission, surface, result } of scenarios) {
        let pixels = 0;
        let error = 0;
        const mean = [0, 0, 0];
        for (let i = 0; i < weights.length; ++i) {
            if (positions[i * 4 + 3] !== 1 || Math.abs(positions[i * 4]! - x) > 0.1 || Math.abs(positions[i * 4 + 1]!) > 0.1) continue;
            pixels++;
            const actual = rgbAt(composited, i);
            error = Math.max(error, maxDifference(rgbAt(lit, i), surface), maxDifference(actual, result));
            expectEq(weights[i], usesTransmission ? 1 : 0, `${name} transmission`);
            for (let channel = 0; channel < 3; channel++) mean[channel]! += actual[channel]!;
        }
        expectEq(pixels >= 16, true, `${name} covers the sample region`);
        log(`${name}: mean linear RGB ${mean.map(value => (value / pixels).toFixed(4)).join(", ")}`);
        expectEq(error < 0.01, true, `${name} matches expected radiance (max error ${error})`);
    }
}

gpuTest("GlassRefraction.preservesLampEmission", ({device}) => checkLampEmission(device, false));
gpuTest("GlassRefraction.wiredLampRadiance", ({device}) => checkLampEmission(device, true));

gpuTest("GlassRefraction.seeThroughShadesLikeDeferredLighting", async ({ device }) => {
    // Index-matched thin glass bends nothing and reflects nothing, so each glass pixel shows the traced ground point
    // that DeferredLighting shades at the same pixel of the glass-free twin scene, shadow of the card included. The
    // twin has no glass, so the traced shadow rays pass the glass here too (shadowsThroughGlass).
    const sceneWithGlass = shadedScene(device, true);
    const frame = await new GlassFixture(device, sceneWithGlass, {
        thicknessModel: "Thin",
        shadowsThroughGlass: true,
        skyVisibility: false,
    }).render({
        color: uniformImage(kOpaqueColor),
    });
    const reference = await deferredFrame(device, shadedScene(device, false));
    const glassPixels = glassPixelsOf(frame);
    let maxError = 0;
    let failures = 0;
    let shadowed = 0;
    const lit = Math.max(...glassPixels.map((index) => reference[index * 4]!));
    for (const index of glassPixels) {
        const expected = rgbAt(reference, index);
        const error = maxDifference(rgbAt(frame.dst, index), expected) / Math.max(1, ...expected);
        maxError = Math.max(maxError, error);
        if (!(error <= kShadingTolerance)) failures++;
        if (expected[0] < 0.5 * lit) shadowed++;
    }
    log(
        `GlassRefraction shading: ${glassPixels.length} glass px, ${shadowed} in the card's shadow, max error ${maxError.toExponential(2)}`,
    );
    expectEq(glassPixels.length >= kMinimumGlassPixels, true, "glass covers enough pixels");
    expectEq(shadowed >= kMinimumShadowedPixels, true, "the card's ray-traced shadow is seen through the glass");
    expectEq(failures, 0, `traced shading = DeferredLighting's within ${kShadingTolerance}`);
});

gpuTest("GlassRefraction.seeThroughZeroStrengthBypasses", async ({ device }) => {
    const scene = glassScene(device, { ...kTintedGlass, roughness: 0.25 }, kSlabCamera, true);
    const color = unusualImage();
    const active = await new GlassFixture(device, scene, {}).render({ color });
    const glassPixels = glassPixelsOf(active);
    expectEq(glassPixels.length >= kMinimumGlassPixels, true, "glass covers enough pixels");
    expectEq(changedOpaquePixels(active.dst, color, glassPixels), 0, "strength 1: pixels without glass are untouched bit for bit");
    expectEq(
        glassPixels.every((index) => !pixelBitwiseEqual(active.dst, color, index)),
        true,
        "strength 1: every glass pixel changes (control)",
    );
    const bypassed = await new GlassFixture(device, scene, { strength: 0 }).render({ color });
    expectEq(bitwiseEqual(bypassed.dst, color), true, "strength 0: dst = color bit for bit");
    expectEq(
        bypassed.transmission.every((weight) => weight === 0),
        true,
        "strength 0: no pixel is blended",
    );
});

gpuTest("GlassRefraction.seeThroughFreshGraphsRepeatBitwise", async ({ device }) => {
    // Lit scene (directional light with ray-traced shadows, constant sky through SH and the env map) and rough glass,
    // so the cone of rays, the light loop and the env terms all take part.
    const scene = glassScene(device, { ...kTintedGlass, roughness: 0.25 }, kSlabCamera, true);
    const properties = { thicknessModel: "Slab", thickness: 0.1, roughRays: 8 };
    const inputs = { color: uniformImage(kOpaqueColor) };
    const first = new GlassFixture(device, scene, properties);
    const a = await first.render(inputs);
    const again = await first.render(inputs);
    const b = await new GlassFixture(device, scene, properties).render(inputs);
    expectEq(glassPixelsOf(a).length >= kMinimumGlassPixels, true, "glass covers enough pixels");
    for (const [name, other] of [
        ["second execute", again],
        ["fresh graph", b],
    ] as const) {
        expectEq(bitwiseEqual(a.dst, other.dst), true, `${name}: dst bit for bit`);
        expectEq(bitwiseEqual(a.refractedPixel, other.refractedPixel), true, `${name}: refractedPixel bit for bit`);
        expectEq(bitwiseEqual(a.transmission, other.transmission), true, `${name}: transmission bit for bit`);
    }
});

gpuTest("GlassRefraction.seeThroughColdVsConsecutive", async ({ device }) => {
    // Full raster chain with the defaults: DeferredLighting shades the frame, GlassRefraction traces through the glass.
    const scene = glassScene(device, { ...kTintedGlass, roughness: 0.25 }, kSlabCamera, true);
    const outputs = ["Glass.dst", "Glass.refractedPixel"];
    const makeGraph = () => {
        const graph = new RenderGraph(device, "GlassSeeThroughCold");
        graph.onResize(kSize, kSize);
        graph.addPass(createGBuffer(device), "G");
        graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None" }), "L");
        graph.addPass(new GlassRefraction(device, new Properties({ thicknessModel: "Slab", thickness: 0.1 })), "Glass");
        graph.addPass(createPass(device, "SkyVisibility", {}), "Sky");
        graph.addEdge("G.vbuffer", "Sky.vbuffer");
        graph.addEdge("Sky.skyIndirect", "L.skyIndirect");
        graph.addEdge("G.vbuffer", "L.vbuffer");
        graph.addEdge("G.vbuffer", "Glass.vbuffer");
        graph.addEdge("L.color", "Glass.color");
        for (const output of [...outputs, "G.posW"]) graph.markOutput(output);
        graph.setScene(scene);
        return graph;
    };
    const results = await coldVsConsecutive(device, scene, makeGraph, outputs, ["camera-reset", "none"]);
    for (const result of results) {
        log(
            `GlassRefraction see-through cold vs consecutive [${result.method}]: ${result.equalFrames}/${result.frames} frames bitwise equal`,
        );
        expectEq(result.equalFrames, result.frames, `stateless: cold = consecutive (${result.method})`);
    }
});

// ---------------------------------------------------------------------------------------------------------------------
// Solid glass bodies, glass shadows and rough glass.

const kSphereCenter: GlassVector3 = [0, 0.7, 0];
const kSphereRadius = 0.5;
// Tessellation of the test sphere: fine enough that the flat facets (sagitta r (1 - cos(pi / 96)) = 2.7e-4) and the
// interpolated normals stay close to the analytic sphere the CPU traces.
const kSphereSegmentsU = 96;
const kSphereSegmentsV = 64;
const kSphereCamera = { position: [0, 2.2, 1.6] as GlassVector3, target: [0, 0.4, 0] as GlassVector3 };
// Analytic vs tessellated sphere: hits within ~2 mm of the CPU point on the backdrop, colour within float16-exact
// emission times a Fresnel and absorption that differ by the normal's facet error.
const kSphereStripeMargin = 0.01;
const kSphereColorTolerance = 2e-3;
const kSphereMatchShare = 0.97;
const kSphereGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [1, 1, 1], absorption: [0.25, 0.5, 0], thinSurface: false };

/** A UV sphere (outward winding and normals, tangents along the longitude) of material `materialID`. */
function sphereMesh(center: GlassVector3, radius: number, materialID: number) {
    const vertices = [];
    for (let v = 0; v <= kSphereSegmentsV; v++) {
        for (let u = 0; u <= kSphereSegmentsU; u++) {
            const theta = (2 * Math.PI * u) / kSphereSegmentsU;
            const phi = (Math.PI * v) / kSphereSegmentsV;
            const direction: GlassVector3 = [Math.cos(theta) * Math.sin(phi), Math.cos(phi), Math.sin(theta) * Math.sin(phi)];
            vertices.push({
                position: new float3(...addScaled(center, direction, radius)),
                normal: new float3(...direction),
                tangent: new float4(-Math.sin(theta), 0, Math.cos(theta), 1),
                texCrd: new float2(u / kSphereSegmentsU, v / kSphereSegmentsV),
            });
        }
    }
    const indices: number[] = [];
    for (let v = 0; v < kSphereSegmentsV; v++) {
        for (let u = 0; u < kSphereSegmentsU; u++) {
            const i0 = v * (kSphereSegmentsU + 1) + u;
            const i1 = i0 + 1;
            const i2 = i0 + kSphereSegmentsU + 1;
            const i3 = i2 + 1;
            indices.push(i0, i1, i2, i2, i1, i3);
        }
    }
    return { vertices, indices: new Uint32Array(indices), materialID };
}

/** The stripe ground of stripeScene with a solid glass sphere instead of the sheet. */
function sphereScene(device: Device): Scene {
    const scene = stripeScene(device, kSphereGlass, sphereMesh(kSphereCenter, kSphereRadius, kStripeColors.length));
    setCamera(scene, kSphereCamera);
    return scene;
}

function dot3v(a: GlassVector3, b: GlassVector3): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function subtract(a: GlassVector3, b: GlassVector3): GlassVector3 {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

gpuTest("GlassRefraction.seeThroughSolidSphereRefracts", async ({ device }) => {
    // A solid glass ball (no thin-surface flag, Material model) inverts the stripes behind it: the ray refracts in,
    // crosses the ball to its back face, refracts out and meets the ground; nothing is brighter than the stripes.
    const scene = sphereScene(device);
    const fixture = new GlassFixture(device, scene, {});
    const color = unusualImage();
    const frame = await fixture.render({ color });
    const camera = camInfo(scene);
    const glassPixels = glassPixelsOf(frame);
    const brightest = Math.max(...kStripeColors.flat());
    let checked = 0;
    let matched = 0;
    let inverted = 0;
    let overBright = 0;
    for (const index of glassPixels) {
        const value = rgbAt(frame.dst, index);
        if (Math.max(...value) > brightest) overBright++;
        const position = frame.posW.subarray(index * 4, index * 4 + 3);
        const surface: GlassVector3 = [position[0]!, position[1]!, position[2]!];
        const incident = viewRay(camera, position);
        const entryNormal = normalize(subtract(surface, kSphereCenter));
        const cosIncident = -dot3v(incident, entryNormal);
        const inside = refractDirection(incident, entryNormal, 1 / kGlassIor).direction!;
        const chord = -2 * dot3v(subtract(surface, kSphereCenter), inside);
        const exit = addScaled(surface, inside, chord);
        const exitNormal = normalize(subtract(kSphereCenter, exit));
        const outgoing = refractDirection(inside, exitNormal, kGlassIor).direction;
        if (!outgoing || outgoing[1] >= 0) continue;
        const ground = addScaled(exit, outgoing, exit[1] / -outgoing[1]);
        const straight = addScaled(surface, incident, surface[1] / -incident[1]);
        const stripe = stripeIndex(ground[0]);
        const borderDistance = Math.abs(ground[0] - (kStripeStart + Math.round((ground[0] - kStripeStart) / kStripeWidth) * kStripeWidth));
        if (borderDistance < kSphereStripeMargin || stripe < 0 || stripe >= kStripeCount) continue;
        // The lower half of the ball also mirrors the stripes (Fresnel-weighted); the upper half mirrors black sky.
        const mirror = addScaled(incident, entryNormal, 2 * cosIncident);
        let reflected: readonly number[] = [0, 0, 0];
        if (mirror[1] < 0) {
            const mirrored = addScaled(surface, mirror, surface[1] / -mirror[1]);
            const mirroredStripe = stripeIndex(mirrored[0]);
            const mirroredBorder = Math.abs(
                mirrored[0] - (kStripeStart + Math.round((mirrored[0] - kStripeStart) / kStripeWidth) * kStripeWidth),
            );
            if (mirroredBorder < kSphereStripeMargin || mirroredStripe < 0 || mirroredStripe >= kStripeCount) continue;
            reflected = kStripeColors[mirroredStripe % kStripeColors.length]!;
        }
        checked++;
        if (stripe !== stripeIndex(straight[0])) inverted++;
        const emission = kStripeColors[stripe % kStripeColors.length]!;
        const fresnel = fresnelDielectric(cosIncident, 1 / kGlassIor);
        // Solid glass sphere: entry and exit angles are equal by spherical symmetry, so exit Fresnel equals entry Fresnel.
        const twoInterfaceTransmittance = (1 - fresnel) * (1 - fresnel);
        const expected = [0, 1, 2].map(
            (c) => fresnel * reflected[c]! + twoInterfaceTransmittance * Math.exp(-kSphereGlass.absorption[c]! * chord) * emission[c]!,
        ) as GlassVector3;
        if (maxDifference(value, expected) <= kSphereColorTolerance) matched++;
    }
    log(
        `GlassRefraction sphere: ${glassPixels.length} glass px, ${checked} checked, ${matched} match the analytic ball, ${inverted} show another stripe than the straight ray, ${overBright} brighter than any stripe`,
    );
    expectEq(checked >= kMinimumGlassPixels, true, "enough glass pixels away from stripe borders");
    expectEq(
        matched >= kSphereMatchShare * checked,
        true,
        `colour = refraction through the analytic ball on ${kSphereMatchShare * 100} % of the pixels`,
    );
    expectEq(inverted > 0.3 * checked, true, "the ball shows other stripes than a straight ray would (refraction through the body)");
    expectEq(overBright, 0, "no glass pixel is brighter than the brightest stripe");
    expectEq(changedOpaquePixels(frame.dst, color, glassPixels), 0, "pixels without glass are untouched bit for bit");
});

gpuTest("GlassRefraction.seeThroughGlassBlocksShadowRays", async ({ device }) => {
    // The lit glass-sheet scene seen through the sheet: the sun reaches the ground under the glass only through it.
    // Glass stops the traced shadow rays by default (as DeferredLighting's shadows and PathTracer's light samples), so
    // that ground is darker than with shadowsThroughGlass.
    const scene = shadedScene(device, true);
    const inputs = { color: uniformImage(kOpaqueColor) };
    const blocked = await new GlassFixture(device, scene, { thicknessModel: "Thin" }).render(inputs);
    const open = await new GlassFixture(device, scene, { thicknessModel: "Thin", shadowsThroughGlass: true }).render(inputs);
    const glassPixels = glassPixelsOf(blocked);
    let darker = 0;
    let brighter = 0;
    for (const index of glassPixels) {
        if (blocked.dst[index * 4]! < open.dst[index * 4]! - 1e-3) darker++;
        if (blocked.dst[index * 4]! > open.dst[index * 4]! + 1e-6) brighter++;
    }
    log(
        `GlassRefraction glass shadows: ${darker} of ${glassPixels.length} glass px darker with glass blocking the sun, ${brighter} brighter`,
    );
    expectEq(darker > 0.5 * glassPixels.length, true, "most of the ground behind the glass loses the sun");
    expectEq(brighter, 0, "blocking light never brightens a pixel");
});

// A thin emissive line under rough glass: one peak per row, without the copies of a fixed ray pattern.
const kLineHalfWidth = 0.03;
const kLineEmission: GlassVector3 = [4, 4, 4];
const kRoughGlass: GlassMaterial = { ior: kGlassIor, roughness: 0.5, tint: [1, 1, 1], absorption: [0, 0, 0], thinSurface: true };
// A local maximum counts when it rises this share of the row's peak above both neighbours: one ray of four is 25 %,
// the blurred residual grain (about 100 rays per pixel) a few per cent.
const kPeakProminence = 0.15;
const kMinimumProfileRows = 20;

/** A dark ground (no light, no env) with one emissive line along z at x = 0 under a horizontal glass sheet. */
function lineScene(device: Device, glass: GlassMaterial): Scene {
    const materials = [
        { name: "dark", basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0) } },
        {
            name: "line",
            header: { emissive: true },
            basic: { baseColor: new float4(0, 0, 0, 1), specular: new float4(0, 1, 0, 0), emissive: new float3(...kLineEmission) },
        },
        glassMaterialDesc(glass),
    ];
    const w = kLineHalfWidth;
    const z = kGroundHalfSize;
    const line = quad(
        [
            [-w, 0.001, z],
            [w, 0.001, z],
            [w, 0.001, -z],
            [-w, 0.001, -z],
        ],
        1,
    );
    const meshes = [horizontalQuad(0, kGroundHalfSize, 0), line, horizontalQuad(kSlabTop, kGlassHalfSize, 2)];
    const scene = new Scene(device, meshes, materials as never, []);
    setCamera(scene, { position: [0, 2.0, 0.6], target: [0, 0, -0.1] });
    return scene;
}

/** Rows (with signal) whose luminance profile over the glass pixels has more than one prominent peak. */
function multiPeakRows(frame: GlassFrame): { rows: number; multiPeak: number } {
    let rows = 0;
    let multiPeak = 0;
    for (let y = 0; y < kSize; y++) {
        const profile: number[] = [];
        for (let x = 0; x < kSize; x++) {
            const index = y * kSize + x;
            if (frame.transmission[index]! > 0) profile.push(frame.dst[index * 4]!);
        }
        const peak = Math.max(0, ...profile);
        if (profile.length < 3 || peak < 0.05) continue;
        rows++;
        let peaks = 0;
        for (let i = 1; i + 1 < profile.length; i++) {
            const rise = kPeakProminence * peak;
            if (profile[i]! > profile[i - 1]! + rise && profile[i]! > profile[i + 1]! + rise) peaks++;
        }
        if (peaks > 1) multiPeak++;
    }
    return { rows, multiPeak };
}

gpuTest("GlassRefraction.seeThroughRoughGlassIsSmooth", async ({ device }) => {
    // Without the blur (roughnessBlur 0) the per-pixel turned cone of 4 rays is grain; with it the line is one smooth
    // band per row.
    const scene = lineScene(device, kRoughGlass);
    const inputs = { color: uniformImage(kOpaqueColor) };
    const blurred = multiPeakRows(await new GlassFixture(device, scene, {}).render(inputs));
    const grainy = multiPeakRows(await new GlassFixture(device, scene, { roughnessBlur: 0 }).render(inputs));
    log(
        `GlassRefraction rough glass: blurred ${blurred.multiPeak} of ${blurred.rows} rows with several peaks, without blur ${grainy.multiPeak} of ${grainy.rows}`,
    );
    expectEq(blurred.rows >= kMinimumProfileRows, true, "the line is seen through the rough glass in enough rows");
    expectEq(blurred.multiPeak, 0, "rough glass shows one band per row: no copies, no grain peaks");
    expectEq(grainy.multiPeak > 0, true, "control: the cone alone (no blur) leaves several peaks");
});

gpuTest("SkyVisibility.sampledGGXConsumerBeauty", async ({ device }) => {
    // Transmission and BLEND in the same scene exercise the Glass hit shader and the forward draw.
    const scene = new Scene(device, [
        horizontalQuad(0, 3, 0), horizontalQuad(.3, 1.2, 1), horizontalQuad(.5, .65, 2),
    ], [
        { basic: { baseColor: new float4(.8,.7,.2,1), specular: new float4(0,.45,0,0) } },
        glassMaterialDesc({ ior: 1, roughness: 0, tint: [1,1,1], absorption: [0,0,0], thinSurface: true }),
        { header: { alphaBlend: true, doubleSided: true },
          basic: { baseColor: new float4(.4,.6,.8,.5), specular: new float4(0,.4,.7,0) } },
    ]);
    setCamera(scene, kSlabCamera);
    scene.setEnvMap(new EnvMap(device, {width: 1, height: 1, data: new Float32Array([...kSkyColor,1])}));
    expectEq(scene.hasAlphaBlend(), true, "fixture draws transparent geometry");

    for (const opaque of ["DeferredLighting","StyleShade"]) {
        const render = async (diagnostics: boolean) => {
            const graph = new RenderGraph(device,"SampledGGXConsumerBeauty");
            graph.onResize(32,32);
            graph.addPass(createGBuffer(device),"G");
            graph.addPass(createPass(device,"EnvPrefilterPass",{resolution: 32, mipLevels: 6, sampleCount: 64}),"Env");
            graph.addPass(createPass(device,"SkyVisibility",{requirePrefiltered:true}),"Sky");
            graph.addPass(createPass(device,opaque,{requirePrefiltered:true,
                ...(opaque === "DeferredLighting" && {shadowMode:"None"})}),"L");
            graph.addPass(createPass(device,"GlassRefraction",{requirePrefiltered:true, thicknessModel:"Thin"}),"Glass");
            graph.addPass(createPass(device,"ForwardAlphaBlend",{
                requirePrefiltered:true, shadowMode:"None", skyLighting:"SkyVisibility",
            }),"Blend");
            for (const id of ["Sky","L","Glass","Blend"]) {
                for (const edge of ["envPrefiltered","envIrradianceSH"]) graph.addEdge("Env."+edge,id+"."+edge);
            }
            for (const id of ["Sky","L","Glass"]) graph.addEdge("G.vbuffer",id+".vbuffer");
            graph.addEdge("Sky.skyIndirect","L.skyIndirect");
            graph.addEdge("L.color","Glass.color");
            graph.addEdge("Glass.dst","Blend.color");
            graph.addEdge("G.depth","Blend.depth");
            graph.markOutput("Blend.dst");
            if (diagnostics) {
                for (const name of ["L.specular","L.diffuse","Glass.transmission","Glass.refractedPixel"]) graph.markOutput(name);
                if (opaque === "DeferredLighting") {
                    graph.markOutput("L.sharpLocal");
                    graph.markOutput("L.sharpDistant");
                }
            }
            graph.setScene(scene);
            graph.execute(device.renderContext);
            if (diagnostics) {
                const trans = await read(device,graph.getOutput("Glass.transmission")!);
                expectEq(trans.some(v => v > 0),true,"transmitted receivers exercised");
                const spec = await read(device,graph.getOutput("L.specular")!);
                expectEq(spec.some((v,i) => i%4 !== 3 && v > 0),true,"opaque sky specular exercised");
            }
            return read(device,graph.getOutput("Blend.dst")!);
        };
        const beauty = await render(false);
        expectEq(beauty.every(Number.isFinite),true,opaque+" finite beauty");
        expectEq(bitwiseEqual(beauty,await render(true)),true,opaque+" transparent beauty with diagnostics");
    }
});

gpuTest("GlassRefraction.wavefrontLobesMatchInlineReceiver", async ({device}) => {
    const { inlineReceiver } = await import("./glass-inline-reference.js");
    const width = 32, height = 32;
    const scene = new Scene(device, [
        horizontalQuad(0,4,0), horizontalQuad(kSlabTop,kGlassHalfSize,1),
        quad([[-.7,1,-1.7],[.7,1,-1.7],[.7,1,-.4],[-.7,1,-.4]],2,[0,-1,0]),
    ], [
        { basic: {baseColor:new float4(.6,.4,.3,1),specular:new float4(0,.2,0,0)},
          extension:{clearcoat:{factor:.8,roughness:.2},anisotropy:{strength:.25,rotation:.1}} },
        glassMaterialDesc({...kClearGlass,ior:1,thinSurface:true}),
        {header:{emissive:true},basic:{emissive:new float3(.75,.4,.2),baseColor:new float4(.2,.3,.4,1)}},
    ]);
    scene.setEnvMap(new EnvMap(device,{width:1,height:1,data:new Float32Array([...kSkyColor,1])}));
    setCamera(scene,kSlabCamera);
    const color = device.createTexture2D(width,height,ResourceFormat.RGBA32Float,1,1,
        new Float32Array(width*height*4),ResourceBindFlags.ShaderResource);
    const manager = device.programManager;
    const original = manager.getSourceProvider();
    const render = async () => {
        const g = new RenderGraph(device,"GlassWavefrontParity");
        g.onResize(width,height);
        g.addPass(createGBuffer(device),"G");
        g.addPass(createPass(device,"GlassRefraction",{roughRays:1,thicknessModel:"Thin",
            reflectionSource:"EnvMap",requirePrefiltered:false}),"Glass");
        g.addEdge("G.vbuffer","Glass.vbuffer");
        g.setInput("Glass.color",color);
        g.markOutput("Glass.dst");
        g.setScene(scene);
        try {
            g.execute(device.renderContext);
            const records = g.getOutputResource("Glass__ReceiverShading.records") as import("@web-falcor/falcor").Buffer;
            const lit = g.getOutputResource("Glass__SharpHitLighting.litHits") as import("@web-falcor/falcor").Buffer;
            const recordData = await records.getBlob();
            const litData = await lit.getBlob();
            return {words:new Uint32Array(recordData.buffer,recordData.byteOffset,recordData.byteLength/4),
                rgb:new Float32Array(recordData.buffer,recordData.byteOffset,recordData.byteLength/4),
                lit:new Float32Array(litData.buffer,litData.byteOffset,litData.byteLength/4),
                beauty:await read(device,g.getOutput("Glass.dst")!)};
        } finally { g.releaseResources(device.renderContext); }
    };
    const close = (actual:number, expected:number, label:string) => {
        if (!Number.isFinite(actual) || !Number.isFinite(expected) ||
            Math.abs(actual-expected)>2e-6+2e-5*Math.max(Math.abs(actual),Math.abs(expected)))
            throw Error(label+" actual="+actual+" expected="+expected);
    };
    try {
        const split = await render();
        const path = "RenderPasses/Glass/GlassSceneRadiance.slangh";
        const source = original.resolveSource(path)!;
        const start = source.indexOf("float3 shadeOpaqueHit(");
        const end = source.length;
        if (start<0 || end<start) throw Error("Glass inline reference has no receiver entry point");
        manager.addShaderFiles({[path]:source.slice(0,start)+inlineReceiver+"\n"+source.slice(end)});
        const reference = await render();
        const hits = [0,0], misses = [0,0];
        for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
            const pixel = y*64+x, rec = pixel*36*4;
            for (let i=0;i<4;i++) expectEq(split.words[rec+i],reference.words[rec+i],"glass path counts");
            if (!split.words[rec+1]) continue;
            const receiver = rec+6*4;
            if (split.words[receiver+4*4+3]!<2) continue;
            for (let lobe=0;lobe<2;lobe++) {
                const addr = receiver+(5+5*lobe)*4;
                const found = split.words[addr+7];
                expectEq(found,reference.words[addr+7],"hit validity");
                if (found) {
                    hits[lobe]!++;
                    for (let i=0;i<7;i++) expectEq(split.words[addr+i],reference.words[addr+i],"hit ID, barycentrics and direction");
                } else misses[lobe]!++;
                for (let c=0;c<3;c++) {
                    if (found) {
                        close(split.lit[(pixel*4+lobe)*4+c]!,reference.rgb[receiver+(lobe+1)*4+c]!,"sharp hit RGB");
                        close(split.rgb[addr+8+c]!,reference.rgb[addr+8+c]!,"throughput");
                    }
                    close(split.rgb[addr+12+c]!,reference.rgb[addr+12+c]!,"broad");
                    close(split.rgb[addr+16+c]!,reference.rgb[addr+16+c]!,"distant");
                }
            }
        }
        for (let lobe=0;lobe<2;lobe++) {
            expectEq(hits[lobe]!>0,true,"sharp hits for lobe "+lobe);
            expectEq(misses[lobe]!>0,true,"open sky for lobe "+lobe);
        }
        for (let i=0;i<split.beauty.length;i++) close(split.beauty[i]!,reference.beauty[i]!,"composited channel "+i);
    } finally { manager.reloadAllPrograms(original); color.destroy(); }
});

gpuTest("GlassRefraction.tileOriginsSurviveQueueSubmission", async ({device}) => {
    const {ComputePass, RenderPass: Stage, RenderPassReflection} = await import("@web-falcor/falcor");
    const graph = new RenderGraph(device,"GlassTileOrigins");
    graph.onResize(65,1);
    const samples = device.createBuffer(8*4,ResourceBindFlags.UnorderedAccess);
    const names = ["Trace","Receiver","Lighting","Resolve"];
    let builds = 0;
    for (const [index,name] of names.entries()) {
        graph.addPass(new class extends Stage {
            pipeline?: import("@web-falcor/falcor").ComputePass;
            reflect() { return new RenderPassReflection(); }
            execute(ctx: import("@web-falcor/falcor").RenderContext, data: import("@web-falcor/falcor").RenderData) {
                if (!this.pipeline) {
                    const source = `cbuffer CB {uint origin;}; RWStructuredBuffer<uint> samples;
                        [numthreads(1,1,1)] void main() {
                            samples[(origin/64u)*4u + ${index}u] = 100u + origin + ${index}u;
                        }`;
                    this.pipeline = ComputePass.create(device,{modules:[{sources:[{string:source,path:"Tests/"+name+".cs.slang"}]}]});
                    builds++;
                }
                const root = this.pipeline.getRootVar();
                root["CB"]["origin"] = data.tile!.origin[0];
                root["samples"] = samples;
                this.pipeline.execute(ctx,1);
            }
        }(device),name);
    }
    graph.addTileGroup({members:names,extent:[64,64],order:"row-major"});
    try {
        graph.execute(device.renderContext);
        const blob = await samples.getBlob();
        const actual = new Uint32Array(blob.buffer,blob.byteOffset,8);
        for (const [i,value] of [100,101,102,103,164,165,166,167].entries())
            expectEq(actual[i],value,"GPU tile origin and member "+i);
        expectEq(builds,4,"one pipeline per member over both tiles");
    } finally { samples.destroy(); graph.releaseResources(device.renderContext); }
});

gpuTest("GlassRefraction.emptyTileClearsReusedReceiverHeader", async ({device}) => {
    const {ComputePass, DefineList} = await import("@web-falcor/falcor");
    const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;
    const hits = device.createBuffer(160,flags);
    const records = device.createBuffer(576,flags);
    const header = new Uint32Array(24).fill(17);
    header[0] = 1;
    const pass = ComputePass.create(device,{path:"RenderPasses/Glass/GlassReceiverShading.cs.slang",
        defines:new DefineList().add("GLASS_EMPTY",1)});
    const root = pass.getRootVar();
    root["CB"]["gRoughRays"] = 1;
    root["gReceiverHits"] = hits;
    root["gRecords"] = records;
    try {
        for (const origin of [0,64]) {
            root["CB"]["gFrameDim"] = [origin+1,1];
            if (origin === 64) header.fill(0,0,4); // Trace invalidates only the counts lane.
            hits.setBlob(header);
            root["CB"]["gTileOrigin"] = [origin,0];
            pass.execute(device.renderContext,2);
            const blob = await records.getBlob();
            const words = new Uint32Array(blob.buffer,blob.byteOffset,24);
            for (let i=0;i<24;i++) expectEq(words[i],origin === 0 ? header[i] : 0,"reused header "+i);
        }
    } finally { records.destroy(); hits.destroy(); }
});

// F1 (A77 / A196 follow-up): the glass passes must keep working in a scene that also holds BLEND geometry. A77 kept the
// 8-hit BLEND loop out of the glass secondary shaders (Scene 20 compile-budget device loss); A196 removed the define, so
// this runs the whole GlassRefraction chain (trace, receiver and sharp-hit shading) in a SCENE_HAS_ALPHA_BLEND scene.
const kBlendOffPath = (materialID: number) =>
    quad([[4, 0.5, 1], [6, 0.5, 1], [6, 0.5, -1], [4, 0.5, -1]], materialID);
// Under the slab's back face (y = kSlabTop - kSeeThroughThickness = 0.1) and above the stripes: every exit ray crosses it.
const kBlendOnPath = (materialID: number) => horizontalQuad(0.05, 1.5, materialID);

gpuTest("F1.GlassRefraction.blendInSceneLeavesTransmissionBitIdenticalWhenOffThePath", async ({ device }) => {
    const options = { thicknessModel: "Slab", thickness: kSeeThroughThickness };
    const color = unusualImage();
    const plainScene = stripeScene(device, kSeeThroughGlass);
    const blendScene = stripeScene(device, kSeeThroughGlass, undefined, kBlendOffPath);
    expectEq(plainScene.hasAlphaBlend(), false, "control scene has no BLEND");
    expectEq(blendScene.hasAlphaBlend(), true, "fixture scene has BLEND and transmission");
    expectEq(blendScene.hasSpecularTransmission(), true, "fixture scene has transmission");
    const plain = await new GlassFixture(device, plainScene, options).render({ color });
    const withBlend = await new GlassFixture(device, blendScene, options).render({ color });
    const glassPixels = glassPixelsOf(withBlend);
    expectEq(glassPixels.length >= kMinimumGlassPixels, true, `glass covers enough pixels (${glassPixels.length})`);
    expectEq(withBlend.dst.every(Number.isFinite), true, "finite output");
    let differing = 0;
    for (let i = 0; i < kSize * kSize; i++) if (!pixelBitwiseEqual(withBlend.dst, plain.dst, i)) differing++;
    log(`F1 BLEND off the path: ${glassPixels.length} glass px, ${differing} px differ from the BLEND-free scene`);
    expectEq(differing, 0, "BLEND geometry that no ray meets does not change any pixel");
    expectEq(bitwiseEqual(withBlend.transmission, plain.transmission), true, "transmission weights identical");
    expectEq(bitwiseEqual(withBlend.refractedPixel, plain.refractedPixel), true, "refracted pixels identical");
});

// glTF BLEND on the exit path (every exit ray crosses the quad): alpha 0 passes the ray through, alpha 0.5 mixes half the quad's
// radiance with half of what lies behind it (Cycles 4.4.3: Mix(Transparent, surface, alpha); an unlit quad shows 0.5 x the
// backdrop, an emissive one 0.5 (E + backdrop)). A485: with alphaBlendRays "Stochastic" (default) a glass ray passes a BLEND hit
// with probability 1 - alpha, so single frames are binary per pixel and the expectation is reached by accumulating frames
// (A471: 16 while solving). F1 pinned the opaque cut-out as a KNOWN FAILURE; this is the fixed expectation.
const kBlendFrames = 16;
const kBlendEmission = new float3(0.5, 0.5, 0.5);
const blendQuadMaterial = (alpha: number, blend: boolean, emissive: boolean): Record<string, unknown> => ({
    name: "blend",
    header: { ...(blend ? { alphaBlend: true } : {}), ...(emissive ? { emissive: true } : {}), doubleSided: true },
    basic: {
        baseColor: emissive ? new float4(0, 0, 0, alpha) : new float4(0.4, 0.6, 0.8, alpha),
        // getBaseColorAlpha multiplies the constant alpha in only with this flag (as a410-shadow-visibility's BlendHalf): without it every
        // BLEND quad reads alpha 1, which made the pre-A485 F1 numbers (alpha 0.5 == alpha 1) a test-setup artefact.
        applyBaseColorFactor: true,
        specular: new float4(0, 1, 0, 0),
        ...(emissive ? { emissive: kBlendEmission } : {}),
    },
});
/** kBlendFrames executions of one fixture, averaged (the pass advances its BLEND frame clock per execution). */
async function renderBlendMean(device: Device, color: Float32Array, properties: Record<string, unknown>, material?: Record<string, unknown>): Promise<GlassFrame> {
    const scene = material
        ? stripeScene(device, kSeeThroughGlass, undefined, kBlendOnPath, material)
        : stripeScene(device, kSeeThroughGlass);
    const fixture = new GlassFixture(device, scene, properties);
    let first: GlassFrame | undefined;
    const sum = new Float64Array(kSize * kSize * 4);
    for (let f = 0; f < kBlendFrames; f++) {
        const frame = await fixture.render({ color });
        first ??= frame;
        for (let i = 0; i < sum.length; i++) sum[i] += frame.dst[i]!;
    }
    return { ...first!, dst: Float32Array.from(sum, v => v / kBlendFrames) };
}
const meanGlassLuminance = (frame: GlassFrame, glassPixels: number[]): number => {
    let sum = 0;
    for (const index of glassPixels) {
        const c = rgbAt(frame.dst, index);
        expectEq(c.every(Number.isFinite), true, "finite output");
        sum += c[0] + c[1] + c[2];
    }
    return sum / glassPixels.length;
};

gpuTest("F1.GlassRefraction.blendOnTheExitPathPassesThroughAtHalfAlpha", async ({ device }) => {
    const options = { thicknessModel: "Slab", thickness: kSeeThroughThickness };
    const color = unusualImage();
    const plain = await renderBlendMean(device, color, options);
    const glassPixels = glassPixelsOf(plain);
    expectEq(glassPixels.length >= kMinimumGlassPixels, true, `glass covers enough pixels (${glassPixels.length})`);
    const lum = (frame: GlassFrame) => meanGlassLuminance(frame, glassPixels);
    const lPlain = lum(plain);
    const lOpaqueEmissive = lum(await renderBlendMean(device, color, options, blendQuadMaterial(1, false, true)));
    const lBlendZero = lum(await renderBlendMean(device, color, options, blendQuadMaterial(0, true, false)));
    const lUnlitHalf = lum(await renderBlendMean(device, color, options, blendQuadMaterial(0.5, true, false)));
    const lUnlitFull = lum(await renderBlendMean(device, color, options, blendQuadMaterial(1, true, false)));
    const lEmissiveHalf = lum(await renderBlendMean(device, color, options, blendQuadMaterial(0.5, true, true)));
    const lEmissiveFull = lum(await renderBlendMean(device, color, options, blendQuadMaterial(1, true, true)));
    const emissiveExpected = 0.5 * (lOpaqueEmissive + lPlain);
    log(
        `A485 BLEND exit path, ${glassPixels.length} glass px (all crossed by the quad), ${kBlendFrames} frames: plain ${lPlain.toFixed(5)}, ` +
            `alpha0 unlit ${(lBlendZero / lPlain).toFixed(4)}x (1), alpha1 unlit ${(lUnlitFull / lPlain).toFixed(4)}x (0), ` +
            `alpha0.5 unlit ${(lUnlitHalf / lPlain).toFixed(4)}x (0.5), emissive alpha0.5 ${lEmissiveHalf.toFixed(5)} (expect ${emissiveExpected.toFixed(5)}), ` +
            `emissive alpha1 ${lEmissiveFull.toFixed(5)} vs opaque ${lOpaqueEmissive.toFixed(5)}`,
    );
    // alpha 0 always passes and alpha 1 never does: exact in every frame.
    expectEq(Math.abs(lBlendZero / lPlain - 1) < 1e-4, true, "alpha 0 BLEND quad passes the ray through");
    expectEq(lUnlitFull / lPlain < 1e-4, true, "alpha 1 unlit BLEND quad is an opaque black hit");
    expectEq(Math.abs(lEmissiveFull / lOpaqueEmissive - 1) < 1e-4, true, "alpha 1 emissive BLEND quad equals the opaque control");
    // alpha 0.5: Bernoulli(0.5) per glass pixel and frame; the mean over ~6000 pixels x 16 frames has a standard error of about
    // 0.0016 x the plain luminance, so the 0.01 (unlit) / 2% (emissive) tolerances are about six standard errors.
    expectEq(Math.abs(lUnlitHalf / lPlain - 0.5) < 0.01, true, `alpha 0.5 unlit shows half the backdrop (${(lUnlitHalf / lPlain).toFixed(4)}x)`);
    expectEq(Math.abs(lEmissiveHalf / emissiveExpected - 1) < 0.02, true, `alpha 0.5 emissive = 0.5 x (quad + backdrop) (${lEmissiveHalf.toFixed(5)} vs ${emissiveExpected.toFixed(5)})`);
});

gpuTest("A485.GlassRefraction.alphaBlendRaysCutoutKeepsTheOpaqueHit", async ({ device }) => {
    const options = { thicknessModel: "Slab", thickness: kSeeThroughThickness, alphaBlendRays: "Cutout" };
    const color = unusualImage();
    const plain = await renderBlendMean(device, color, options);
    const glassPixels = glassPixelsOf(plain);
    const lum = (frame: GlassFrame) => meanGlassLuminance(frame, glassPixels);
    const lPlain = lum(plain);
    const lOpaqueEmissive = lum(await renderBlendMean(device, color, options, blendQuadMaterial(1, false, true)));
    const lUnlitHalf = lum(await renderBlendMean(device, color, options, blendQuadMaterial(0.5, true, false)));
    const lEmissiveHalf = lum(await renderBlendMean(device, color, options, blendQuadMaterial(0.5, true, true)));
    log(`A485 Cutout: unlit alpha0.5 ${(lUnlitHalf / lPlain).toFixed(4)}x, emissive alpha0.5 ${lEmissiveHalf.toFixed(5)} vs opaque ${lOpaqueEmissive.toFixed(5)}`);
    expectEq(lUnlitHalf / lPlain < 1e-4, true, "Cutout: a half-alpha unlit BLEND quad is an opaque black hit (the pre-A485 behaviour)");
    expectEq(Math.abs(lEmissiveHalf / lOpaqueEmissive - 1) < 1e-4, true, "Cutout: a half-alpha emissive BLEND quad equals the opaque control");
});

gpuTest("A485.GlassRefraction.stochasticBlendIsReproducibleAndDecorrelatedAcrossFrames", async ({ device }) => {
    const options = { thicknessModel: "Slab", thickness: kSeeThroughThickness };
    const color = unusualImage();
    const material = blendQuadMaterial(0.5, true, true);
    const make = () => new GlassFixture(device, stripeScene(device, kSeeThroughGlass, undefined, kBlendOnPath, material), options);
    const a = make(), b = make();
    const framesA: GlassFrame[] = [], framesB: GlassFrame[] = [];
    for (let f = 0; f < 3; f++) { framesA.push(await a.render({ color })); framesB.push(await b.render({ color })); }
    for (let f = 0; f < 3; f++) expectEq(bitwiseEqual(framesA[f]!.dst, framesB[f]!.dst), true, `frame ${f} repeats bit for bit`);
    let differing = 0;
    for (let i = 0; i < kSize * kSize; i++) if (!pixelBitwiseEqual(framesA[0]!.dst, framesA[1]!.dst, i)) differing++;
    log(`A485 stochastic BLEND: ${differing} px differ between frame 0 and frame 1`);
    expectEq(differing > 100, true, "consecutive frames draw different pass-through decisions");
});
