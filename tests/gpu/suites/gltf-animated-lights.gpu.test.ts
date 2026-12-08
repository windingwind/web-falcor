/**
 * Animated glTF punctual lights on the GPU: a spot whose node rotation sweeps its beam across a floor, and a spot whose
 * intensity and color follow KHR_animation_pointer tracks. Lighting is rendered with GBufferRaster + DeferredLighting
 * and measured in world space through posW, so the expectations follow from the authored animation.
 */
import { GltfImporter, RenderGraph, SceneBuilderBridge, SceneLight, createPass, float3, type Device, type Scene } from "@web-falcor/falcor";
import { gpuTest, expectEq } from "../harness/registry.js";
import { bitwiseEqual, read } from "./stylize-helpers.js";
import {
    axisAngleQuaternion,
    buildLightAnimationGltf,
    multiplyQuaternions,
    type FixtureChannel,
} from "../../../packages/falcor/tests/fixtures/light-animation-gltf.js";
import { extractUsdCamerasAndLights } from "../../../packages/falcor/src/Scene/Importer/UsdaScene.js";

const kSize = 128;
const kLightHeight = 2;
const kFloorHalfSize = 4;
// A narrow beam keeps the lit footprint well inside the floor for the whole sweep.
const kSpot = { innerConeAngle: 0.2, outerConeAngle: 0.3 };
const kTilt = Math.PI / 6;
// glTF spot lights aim down local -Z; a -90 degree turn about X aims them straight down (-Y).
const kAimDown = axisAngleQuaternion([1, 0, 0], -Math.PI / 2);
const kAimTilted = multiplyQuaternions(axisAngleQuaternion([0, 0, 1], kTilt), kAimDown);
const kIntensityPointer = "/extensions/KHR_lights_punctual/lights/0/intensity";
const kColorPointer = "/extensions/KHR_lights_punctual/lights/0/color";

/**
 * The sweeping spot: aimed down at t = 0, tilted by 30 degrees about +Z at t = 1, back down at t = 2. The scene loops its
 * animation, so a clip ending at t = 1 would sample t = 1 as t = 0; the return key keeps t = 1 inside the loop.
 */
const kSweepChannels: FixtureChannel[] = [
    { node: 0, path: "rotation", times: [0, 1, 2], values: [...kAimDown, ...kAimTilted, ...kAimDown] },
];
/** The pulsing spot: intensity 2 -> 8 over a second, white until 0.5 s, then red. */
const kPulseChannels: FixtureChannel[] = [
    { pointer: kIntensityPointer, times: [0, 1], values: [2, 8] },
    { pointer: kColorPointer, times: [0, 0.5], values: [1, 1, 1, 1, 0, 0], interpolation: "STEP" },
];

function fixtureBytes(channels: FixtureChannel[]): Uint8Array {
    return buildLightAnimationGltf({
        lights: [{ type: "spot", color: [1, 1, 1], intensity: 2, spot: kSpot }],
        nodes: [{ light: 0, translation: [0, kLightHeight, 0], rotation: kAimDown }],
        channels,
        floorHalfSize: kFloorHalfSize,
    });
}

function poseCamera(scene: Scene): void {
    scene.camera.setPosition(new float3(0, 6, 6));
    scene.camera.setTarget(new float3(0, 0, 0));
    scene.camera.setUpVector(new float3(0, 1, 0));
    scene.camera.setAspectRatio(1);
}

function lightingGraph(device: Device, scene: Scene): RenderGraph {
    const graph = new RenderGraph(device, "AnimatedLights");
    graph.onResize(kSize, kSize);
    graph.addPass(createPass(device, "GBufferRaster", { samplePattern: "Center" }), "G");
    graph.addPass(createPass(device, "DeferredLighting", { shadowMode: "None", envLighting: false, envBackground: false }), "L");
    graph.addEdge("G.vbuffer", "L.vbuffer");
    graph.addEdge("G.viewW", "L.viewW");
    graph.markOutput("L.color");
    graph.markOutput("G.posW");
    graph.setScene(scene);
    return graph;
}

/** Animates to `time`, renders, and returns the HDR color and world positions. */
async function renderAt(
    device: Device,
    scene: Scene,
    graph: RenderGraph,
    time: number,
): Promise<{ color: Float32Array; position: Float32Array }> {
    scene.animate(time);
    graph.execute(device.renderContext);
    return { color: await read(device, graph.getOutput("L.color")!), position: await read(device, graph.getOutput("G.posW")!) };
}

/** Luminance-weighted mean world x of the lit floor. */
function litCentroidX(color: Float32Array, position: Float32Array): number {
    let weighted = 0;
    let total = 0;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        const luminance = color[pixel * 4]! + color[pixel * 4 + 1]! + color[pixel * 4 + 2]!;
        weighted += luminance * position[pixel * 4]!;
        total += luminance;
    }
    return weighted / total;
}

/** Index of the floor pixel nearest the world origin (directly under the spot). */
function pixelUnderLight(position: Float32Array): number {
    let best = 0;
    let bestDistance = Infinity;
    for (let pixel = 0; pixel < kSize * kSize; pixel++) {
        if (position[pixel * 4 + 3] === 0) continue;
        const distance = Math.hypot(position[pixel * 4]!, position[pixel * 4 + 2]!);
        if (distance < bestDistance) {
            best = pixel;
            bestDistance = distance;
        }
    }
    return best;
}

gpuTest("GltfAnimatedLights.nodeRotationSweepsTheBeam", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, fixtureBytes(kSweepChannels));
    poseCamera(scene);
    const graph = lightingGraph(device, scene);
    const start = await renderAt(device, scene, graph, 0);
    const end = await renderAt(device, scene, graph, 1);
    const light = scene.getLight(0);
    // The beam axis R_z(30 deg) * (0, -1, 0) = (sin 30, -cos 30, 0) meets the floor at x = h * tan 30 = 1.15 m.
    expectEq(
        Math.abs(light.dirW!.x - Math.sin(kTilt)) < 1e-5 && Math.abs(light.dirW!.y + Math.cos(kTilt)) < 1e-5,
        true,
        "light aims along the animated node",
    );
    const startX = litCentroidX(start.color, start.position);
    const endX = litCentroidX(end.color, end.position);
    const expectedX = kLightHeight * Math.tan(kTilt);
    expectEq(Math.abs(startX) < 0.1, true, `beam starts under the light (centroid x ${startX.toFixed(3)} m)`);
    // Inverse-square and cosine falloff pull the lit centroid slightly back toward the light's foot.
    expectEq(
        endX > 0.7 * expectedX && endX < 1.1 * expectedX,
        true,
        `beam lands near x = ${expectedX.toFixed(2)} m (centroid ${endX.toFixed(3)} m)`,
    );
});

gpuTest("GltfAnimatedLights.pointerTracksDriveIntensityAndColor", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, fixtureBytes(kPulseChannels));
    poseCamera(scene);
    const graph = lightingGraph(device, scene);
    const base = await renderAt(device, scene, graph, 0);
    const center = pixelUnderLight(base.position);
    const brighter = await renderAt(device, scene, graph, 0.25);
    // Intensity 2 at t = 0 and 3.5 at t = 0.25; DeferredLighting is linear in light intensity.
    const ratio = brighter.color[center * 4 + 1]! / base.color[center * 4 + 1]!;
    expectEq(Math.abs(ratio - 1.75) < 1e-3, true, `brightness follows the intensity track (ratio ${ratio.toFixed(5)})`);
    const red = await renderAt(device, scene, graph, 0.75);
    expectEq(
        red.color[center * 4]! > 0 && red.color[center * 4 + 1] === 0 && red.color[center * 4 + 2] === 0,
        true,
        "color steps to red at 0.5 s",
    );
});

gpuTest("GltfAnimatedLights.rendersAreRepeatableInAnyOrder", async ({ device }) => {
    const bytes = fixtureBytes([...kSweepChannels, ...kPulseChannels]);
    const reused = await GltfImporter.importFromBytes(device, bytes);
    poseCamera(reused);
    const reusedGraph = lightingGraph(device, reused);
    const first = await renderAt(device, reused, reusedGraph, 0.4);
    await renderAt(device, reused, reusedGraph, 0.9);
    const again = await renderAt(device, reused, reusedGraph, 0.4);
    expectEq(bitwiseEqual(first.color, again.color), true, "returning to a time reproduces the frame bit for bit");
    const fresh = await GltfImporter.importFromBytes(device, bytes);
    poseCamera(fresh);
    const cold = await renderAt(device, fresh, lightingGraph(device, fresh), 0.4);
    expectEq(bitwiseEqual(first.color, cold.color), true, "a freshly imported scene posed at the same time matches");
});

gpuTest("GltfAnimatedLights.builderImportKeepsLightAnimation", async ({ device }) => {
    const bytes = fixtureBytes([...kSweepChannels, ...kPulseChannels]);
    let text = "";
    for (const byte of bytes) text += String.fromCharCode(byte);
    const builder = new SceneBuilderBridge();
    builder.importScene(`data:model/gltf+json;base64,${btoa(text)}`);
    const scene = await builder.resolve(device, "");
    scene.animate(1);
    const light = scene.getLight(0);
    expectEq(Math.abs(light.dirW!.x - Math.sin(kTilt)) < 1e-5, true, "imported light follows its node rotation");
    scene.animate(0.25);
    // White at 0.25 s with intensity 3.5: every channel carries 3.5.
    expectEq(
        Math.abs(light.intensity.x - 3.5) < 1e-5 && Math.abs(light.intensity.z - 3.5) < 1e-5,
        true,
        "imported light follows its pointer tracks",
    );
});

gpuTest("A229.importedAndNativeSpotFalloff", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, fixtureBytes([]));
    poseCamera(scene);
    const graph = lightingGraph(device, scene);
    const imported = scene.getLight(0);
    const khronos = await renderAt(device, scene, graph, 0);
    const point = { type: imported.type, posW: imported.posW, dirW: imported.dirW, intensity: imported.intensity };
    scene.analyticLights[0] = new SceneLight({
        ...point,
        openingAngle: kSpot.outerConeAngle,
        penumbraAngle: kSpot.outerConeAngle - kSpot.innerConeAngle,
    });
    scene.updateLights();
    const falcor = await renderAt(device, scene, graph, 0);

    // Divide by the same light with no cone. BRDF, distance falloff and
    // the receiver cosine then cancel from the two measured ratios.
    scene.analyticLights[0] = new SceneLight(point);
    scene.updateLights();
    const open = await renderAt(device, scene, graph, 0);
    const inner = Math.cos(kSpot.innerConeAngle);
    const outer = Math.cos(kSpot.outerConeAngle);
    let penumbraPixels = 0;
    let khronosError = 0;
    let falcorError = 0;
    for (let i = 0; i < open.color.length; i += 4) {
        const denominator = open.color[i]!;
        if (!(denominator > 0) || open.position[i + 3] === 0) continue;
        const x = open.position[i]!;
        const z = open.position[i + 2]!;
        const cosine = kLightHeight / Math.hypot(x, kLightHeight, z);
        const ramp = Math.max(0, Math.min(1, (cosine - outer) / (inner - outer)));
        const native = Math.max(0, Math.min(1,
            (kSpot.outerConeAngle - Math.acos(cosine)) / (kSpot.outerConeAngle - kSpot.innerConeAngle)));
        if (ramp > 0 && ramp < 1) penumbraPixels++;
        khronosError = Math.max(khronosError, Math.abs(khronos.color[i]! / denominator - ramp ** 2));
        falcorError = Math.max(falcorError, Math.abs(falcor.color[i]! / denominator - native ** 2 * (3 - 2 * native)));
    }
    expectEq(penumbraPixels > 20, true, "the fixture samples the two spot cones' penumbras");
    expectEq(khronosError < 0.01, true, `imported spot follows the squared cosine ramp (max error ${khronosError})`);
    expectEq(falcorError < 0.01, true, `native spot keeps Falcor's angle smoothstep (max error ${falcorError})`);
});

gpuTest("A443.usdSpotShapingSmoothstepAndFocus", async ({ device }) => {
    const scene = await GltfImporter.importFromBytes(device, fixtureBytes([]));
    poseCamera(scene);
    const graph = lightingGraph(device, scene);
    const imported = scene.getLight(0);
    const point = { type: imported.type, posW: imported.posW, dirW: imported.dirW, intensity: imported.intensity };

    // Unshaped point light denominator so BRDF, distance attenuation, and receiver cosine cancel out.
    scene.analyticLights[0] = new SceneLight(point);
    scene.updateLights();
    const open = await renderAt(device, scene, graph, 0);

    const makeUsdSpot = (focus: number) => `#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "SpotNode" {
    double3 xformOp:translate = (0, ${kLightHeight}, 0)
    float3 xformOp:rotateXYZ = (-90, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    def SphereLight "UsdSpot" (
        prepend apiSchemas = ["ShapingAPI"]
    ) {
        bool treatAsPoint = true
        color3f inputs:color = (1, 1, 1)
        float inputs:intensity = ${imported.intensity.x}
        float inputs:shaping:cone:angle = 35
        float inputs:shaping:cone:softness = 0.4
        ${focus > 0 ? `float inputs:shaping:focus = ${focus}` : ""}
    }
}
`;
    const openingAngle = (35 * Math.PI) / 180;
    const penumbraAngle = openingAngle * 0.4;

    const spotNoFocus = extractUsdCamerasAndLights(makeUsdSpot(0)).lights[0]!;
    scene.analyticLights[0] = new SceneLight(spotNoFocus);
    scene.updateLights();
    const renderedSoft = await renderAt(device, scene, graph, 0);

    const spotFocus = extractUsdCamerasAndLights(makeUsdSpot(3)).lights[0]!;
    scene.analyticLights[0] = new SceneLight(spotFocus);
    scene.updateLights();
    const renderedFocus = await renderAt(device, scene, graph, 0);

    let penumbraPixels = 0;
    let softError = 0;
    let focusError = 0;
    for (let i = 0; i < open.color.length; i += 4) {
        const denom = open.color[i]!;
        if (!(denom > 0) || open.position[i + 3] === 0) continue;
        const x = open.position[i]!;
        const z = open.position[i + 2]!;
        const cosTheta = kLightHeight / Math.hypot(x, kLightHeight, z);
        const theta = Math.acos(Math.min(1, Math.max(-1, cosTheta)));
        let expectedSoft = 1;
        if (cosTheta < Math.cos(openingAngle)) expectedSoft = 0;
        else {
            const t = Math.max(0, Math.min(1, (openingAngle - theta) / penumbraAngle));
            if (t > 0 && t < 1) penumbraPixels++;
            expectedSoft = t * t * (3 - 2 * t);
        }
        const expectedFocus = expectedSoft * (cosTheta > 0 ? Math.pow(cosTheta, 3) : 0);
        softError = Math.max(softError, Math.abs(renderedSoft.color[i]! / denom - expectedSoft));
        focusError = Math.max(focusError, Math.abs(renderedFocus.color[i]! / denom - expectedFocus));
    }
    expectEq(penumbraPixels > 20, true, `USD spot samples penumbra (got ${penumbraPixels} px)`);
    expectEq(softError < 0.01, true, `USD UsdLuxShapingAPI follows Falcor smoothstep (max error ${softError})`);
    expectEq(focusError < 0.01, true, `USD shaping:focus=3 follows cosTheta^3 * smoothstep (max error ${focusError})`);
});
