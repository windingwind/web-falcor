/**
 * GlassRefraction tests on a synthetic scene: an opaque ground plane at y = 0 and a horizontal glass sheet at
 * y = kSlabTop (one quad, the slab's top face) whose material is set per test. GBufferRaster provides the V-buffer;
 * every other input is uploaded, so the expectations follow from optics alone (GlassOptics.ts, float64):
 *  - the background of a glass pixel lies on the ground where the unrefracted view ray meets it, which is what a
 *    glass-free G-buffer would hold; the test computes it from G.posW and uploads it as backgroundPosW;
 *  - the background image is a checker of that ground position, so a wrong sample position shows as a wrong colour;
 *  - a slab of thickness kSlabTop resting on the ground displaces the ray by the parallel-slab shift, so the expected
 *    sample position is the projection of the ground point plus that shift.
 */
import {
    EnvMap,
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
    type Vector3,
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
const kCheckerLight: Vector3 = [0.9, 0.6, 0.2];
const kCheckerDark: Vector3 = [0.1, 0.2, 0.5];
const kSkyColor: Vector3 = [0.3, 0.5, 0.9];
// The lit frame under test is irrelevant at full transmission (weight 1 replaces it); it only has to be recognisable.
const kOpaqueColor: Vector3 = [0.05, 0.07, 0.09];
const kSlabCamera = { position: [0, 2.0, 2.4] as Vector3, target: [0, 0, -0.3] as Vector3 };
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
    readonly tint: Vector3;
    readonly absorption: Vector3;
    readonly thinSurface?: boolean;
}

const kClearGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [1, 1, 1], absorption: [0, 0, 0] };
const kTintedGlass: GlassMaterial = { ior: kGlassIor, roughness: 0, tint: [0.9, 0.95, 1], absorption: [0.5, 0.25, 0] };

function quad(corners: Vector3[], materialID: number) {
    const uv = [new float2(0, 0), new float2(1, 0), new float2(1, 1), new float2(0, 1)];
    return {
        vertices: corners.map((corner, i) => ({
            position: new float3(...corner),
            normal: new float3(0, 1, 0),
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

function setCamera(scene: Scene, camera: { position: Vector3; target: Vector3 }): void {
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

function uniformImage(color: Vector3): Float32Array {
    const image = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < kSize * kSize; i++) image.set([...color, 1], i * 4);
    return image;
}

function checkerColor(x: number, z: number): Vector3 {
    const parity = (Math.floor(x / kCheckerCell) + Math.floor(z / kCheckerCell)) & 1;
    return parity ? kCheckerLight : kCheckerDark;
}

function normalize(v: Vector3): Vector3 {
    const length = Math.hypot(...v);
    return [v[0] / length, v[1] / length, v[2] / length];
}

/** Unit view ray from the camera through a world position. */
function viewRay(camera: SceneLayout["camera"], position: ArrayLike<number>): Vector3 {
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
        let ground: Vector3 = [position[0]!, position[1]!, position[2]!];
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
function projectToPixel(camera: SceneLayout["camera"], point: Vector3): [number, number] {
    const clip = camera.viewProjRows.map((row) => row[0]! * point[0] + row[1]! * point[1] + row[2]! * point[2] + row[3]!);
    const ndcX = clip[0]! / clip[3]!;
    const ndcY = clip[1]! / clip[3]!;
    return [(0.5 + 0.5 * ndcX) * kSize, (0.5 - 0.5 * ndcY) * kSize];
}

/** Bilinear value of an RGBA image at a continuous pixel position, clamped to the edge (the shader's lookup). */
function bilinear(image: Float32Array, x: number, y: number): Vector3 {
    const clampedX = Math.min(Math.max(x, 0.5), kSize - 0.5) - 0.5;
    const clampedY = Math.min(Math.max(y, 0.5), kSize - 0.5) - 0.5;
    const x0 = Math.floor(clampedX);
    const y0 = Math.floor(clampedY);
    const fx = clampedX - x0;
    const fy = clampedY - y0;
    const texel = (px: number, py: number, channel: number): number =>
        image[(Math.min(Math.max(py, 0), kSize - 1) * kSize + Math.min(Math.max(px, 0), kSize - 1)) * 4 + channel]!;
    const result: Vector3 = [0, 0, 0];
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

function rgbAt(image: Float32Array, index: number): Vector3 {
    return [image[index * 4]!, image[index * 4 + 1]!, image[index * 4 + 2]!];
}

function maxDifference(a: Vector3, b: Vector3): number {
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

gpuTest("GlassRefraction.slabOffsetMatchesSnell", async ({ device }) => {
    const scene = glassScene(device, kTintedGlass);
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    expectEq(layout.glassPixels.length >= kMinimumGlassPixels, true, `glass covers enough pixels (${layout.glassPixels.length})`);
    const color = uniformImage(kOpaqueColor);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });

    let checked = 0;
    let maxPositionError = 0;
    let maxColorError = 0;
    let colorFailures = 0;
    let shiftSum = 0;
    const normal: Vector3 = [0, 1, 0];
    for (const index of layout.glassPixels) {
        const position = frame.posW.subarray(index * 4, index * 4 + 3);
        const incident = viewRay(layout.camera, position);
        const cosIncident = -incident[1];
        const refraction = refractDirection(incident, normal, 1 / kTintedGlass.ior);
        const shift = slabLateralShift(incident, refraction, cosIncident, kSlabTop);
        const ground = layout.backgroundPosW.subarray(index * 4, index * 4 + 3);
        const groundPoint: Vector3 = [ground[0]!, ground[1]!, ground[2]!];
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
        const expected = [0, 1, 2].map(
            (c) => (1 - fresnel) * kTintedGlass.tint[c]! * Math.exp(-kTintedGlass.absorption[c]! * pathLength) * behind[c]!,
        ) as Vector3;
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
        normal: { position: [0, 3.0, 0.3] as Vector3, target: [0, 0, 0] as Vector3 },
        grazing: { position: [0, 0.45, 2.0] as Vector3, target: [0, 0.3, -1.0] as Vector3 },
    };
    const extremes: { pose: string; cosIncident: number; gpu: number; cpu: number }[] = [];
    for (const [pose, camera] of Object.entries(poses)) {
        const scene = glassScene(device, kClearGlass, camera);
        const fixture = new GlassFixture(device, scene, { thicknessModel: "Thin" });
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
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    const color = uniformImage(kOpaqueColor);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });
    let different = 0;
    for (const index of layout.glassPixels) {
        if (pixelBitwiseEqual(frame.dst, layout.background, index)) continue;
        different++;
        // TODO(diagnostic): remove once the identity holds.
        if (different <= 6) {
            log(`diag px ${index % kSize},${Math.floor(index / kSize)} sample ${frame.refractedPixel[index * 2]},${frame.refractedPixel[index * 2 + 1]} dst ${rgbAt(frame.dst, index).join(",")} bg ${rgbAt(layout.background, index).join(",")} w ${frame.transmission[index]}`);
        }
    }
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
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSlabTop });
    const layout = await layoutScene(fixture, scene);
    const frame = await fixture.render({ color, background: layout.background, backgroundPosW: layout.backgroundPosW });
    expectEq(changedOpaquePixels(frame.dst, color, layout.glassPixels), 0, "pixels without glass are untouched bit for bit");
    expectEq(
        layout.glassPixels.some((index) => !pixelBitwiseEqual(frame.dst, color, index)),
        true,
        "glass pixels change (control)",
    );

    const bypass = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSlabTop, strength: 0 });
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
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Thin", roughnessBlur });
    const layout = await layoutScene(fixture, scene);
    const frame = await fixture.render({ color: uniformImage(kOpaqueColor), background: layout.background });
    const taps = roughnessBlurTaps(roughness * roughnessBlur);
    let maxError = 0;
    let blurred = 0;
    for (const index of layout.glassPixels) {
        const [x, y] = pixelCenter(index);
        let expected: Vector3 = [0, 0, 0];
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
    const properties = { thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 4 };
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
        graph.addPass(createPass(device, "DeferredLighting", {}), "L");
        graph.addPass(
            new GlassRefraction(device, new Properties({ thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 4 })),
            "Glass",
        );
        graph.addEdge("G.vbuffer", "L.vbuffer");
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
    const fixture = new GlassFixture(device, scene, { thicknessModel: "Slab", thickness: kSlabTop, roughnessBlur: 3 });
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
