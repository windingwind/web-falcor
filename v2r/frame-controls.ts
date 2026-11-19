/**
 * Explicit frame sampling and scene-light restoration for the stack/2 driver.
 * Restoring the load-time light state prevents a target graph from contaminating
 * a later base render or pass-ablation graph in the same browser page.
 * Scene animation is posed from the same explicit time, as Mogwai's frame loop
 * does from its clock (runUpdateCallback, then animate), never from wall time.
 * Only geometry animates: the camera is always explicit and lighting edits are
 * render-graph passes, so imported camera/light animation stays at its load pose.
 */
import { Properties, float3, type RenderGraph, type RenderPass, type Scene } from "@web-falcor/falcor";

interface LightingSnapshot { intensities: number[][]; environment: number; }
interface TimeSampledPass extends RenderPass { setTime?(time: number): void; }
const kLightingSnapshots = new WeakMap<Scene, LightingSnapshot>();

/** Remember the authored illumination immediately after importing a scene. */
export function snapshotLighting(scene: Scene): void {
    kLightingSnapshots.set(scene, {
        intensities: scene.lights.map((light) => [light.intensity.x, light.intensity.y, light.intensity.z]),
        environment: scene.getEnvMap()?.intensity ?? 1,
    });
}

/**
 * Keep imported camera and light animation at the load-time pose (t=0).
 * Scene.animate() would otherwise move an animated camera away from the explicit
 * one and re-pose animated lights, and its same-time skip makes the result depend
 * on call history (BistroExterior, SunTemple and EmeraldSquare carry such tracks).
 */
export function freezeCameraAndLightAnimation(scene: Scene): void {
    for (const camera of scene.getCameras()) camera.animated = false;
    for (const light of scene.analyticLights) (light as { animated?: boolean }).animated = false;
}

/** Restore load-time values before constructing an independent graph. */
export function restoreLighting(scene: Scene): void {
    const snapshot = kLightingSnapshots.get(scene);
    if (!snapshot) throw new Error("Scene has no stack/2 lighting snapshot.");
    for (let index = 0; index < scene.lights.length; index++) {
        const original = snapshot.intensities[index]!;
        scene.lights[index]!.intensity = new float3(original[0]!, original[1]!, original[2]!);
    }
    if (scene.lights.length) scene.updateLights();
    const environment = scene.getEnvMap();
    if (environment) environment.intensity = snapshot.environment;
}

/** Update only explicit time parameters; persistent pass history remains intact. */
export function sampleFrame(graph: RenderGraph, time: number): void {
    if (!Number.isFinite(time)) throw new Error("Frame time must be finite.");
    for (const { pass } of graph.getPasses()) {
        const sampled = pass as TimeSampledPass;
        if (sampled.setTime) sampled.setTime(time);
        else if (pass.getProperties().has("time")) {
            pass.setProperties(new Properties({ time }));
            if (Number(pass.getProperties().get("time", Number.NaN)) !== time) {
                throw new Error(`${pass.name}: explicit time update was not applied.`);
            }
        }
    }
}

/**
 * Pose keyframe/skinned animation and the scene update callback at an explicit time.
 * Static scenes are left untouched, so their renders do not depend on this call.
 * `settle` poses twice, so the previous-frame pose equals the current one: a still
 * or the first frame after a camera cut then has no geometry motion vectors left
 * over from whatever was rendered before. Returns true when geometry was posed.
 */
export function poseScene(scene: Scene, time: number, settle = false): boolean {
    if (!Number.isFinite(time)) throw new Error("Scene animation time must be finite.");
    scene.runUpdateCallback(time);
    if (!scene.isAnimated()) return false;
    const posed = scene.animate(time);
    // Scene.animate re-poses once more at an unchanged time so the previous
    // frame's matrices and vertices catch up (AnimationController semantics).
    if (settle) scene.animate(time);
    return posed;
}
