/**
 * Explicit frame sampling and scene-light restoration for the stack/2 driver.
 * Restoring the load-time light state prevents a target graph from contaminating
 * a later base render or pass-ablation graph in the same browser page.
 * Scene animation is posed from the same explicit time, as Mogwai's frame loop
 * does from its clock (runUpdateCallback, then animate), never from wall time.
 * The camera is always explicit, so imported camera animation stays at its load
 * pose. Imported light animation stays at its load pose too unless the scene is
 * loaded with LightAnimationMode.ExplicitTime (stack/3): then node-driven lights
 * (moving-head rigs) and KHR_animation_pointer light tracks play at the frame time.
 * Stack/3.1 adds an optional presentation frame index: passes with a `frameIndex`
 * property (datamosh, impact frames, speed lines) then advance their frame clock.
 */
import { Properties, createPass, float3, type RenderGraph, type RenderPass, type Scene } from "@web-falcor/falcor";
import { FrameClock, LightAnimation, validatePhysicsStep, type PhysicsStepPass } from "@web-falcor/render-passes";

interface LightingSnapshot { intensities: number[][]; environment: number; }
interface TimeSampledPass extends RenderPass, Partial<PhysicsStepPass> {
    setTime?(time: number): void;
    setMotionReset?(reset: boolean): void;
}
const kLightingSnapshots = new WeakMap<Scene, LightingSnapshot>();
// Passes keep their frame clocks as uint32 (BlockMotionDatamosh, ImpactFrames, MotionSpeedLines read it into a hash).
const kMaxFrameIndex = 0xffffffff;
// The property name every frame-addressed pass uses for its presentation frame clock.
const kFrameIndexProperty = "frameIndex";

/** How the item renderer treats imported light animation. */
export enum LightAnimationMode {
    /** Lights keep their load-time (t = 0) pose and properties: the stack/2 behaviour and the default. */
    LoadPose = "load-pose",
    /** Lights follow their node and KHR_animation_pointer tracks at the explicit frame time. */
    ExplicitTime = "explicit-time",
}

const kLightAnimationModes = new WeakMap<Scene, LightAnimationMode>();

/** Parse a driver argument; absent means the stack/2 default, anything unknown is rejected. */
export function parseLightAnimationMode(value: unknown): LightAnimationMode {
    if (value === undefined || value === null) return LightAnimationMode.LoadPose;
    const modes = Object.values(LightAnimationMode) as string[];
    if (typeof value !== "string" || !modes.includes(value)) {
        throw new Error(`lightAnimation must be one of ${modes.join(", ")}; got ${JSON.stringify(value)}.`);
    }
    return value as LightAnimationMode;
}

/** The light animation mode a scene was loaded with. */
export function getLightAnimationMode(scene: Scene): LightAnimationMode {
    return kLightAnimationModes.get(scene) ?? LightAnimationMode.LoadPose;
}

/** Number of analytic lights that carry a node binding or keyframed properties. */
export function countAnimatedLights(scene: Scene): number {
    return scene.analyticLights.filter((light) => light.nodeID !== undefined || light.propertyAnimation !== undefined).length;
}

/** Remember the authored illumination immediately after importing a scene. */
export function snapshotLighting(scene: Scene): void {
    kLightingSnapshots.set(scene, {
        intensities: scene.lights.map((light) => [light.intensity.x, light.intensity.y, light.intensity.z]),
        environment: scene.getEnvMap()?.intensity ?? 1,
    });
}

/**
 * Apply the item renderer's animation policy right after a scene is imported.
 * The camera always keeps its load-time pose: Scene.animate() would otherwise move
 * an animated camera away from the explicit one. Per D127/A449, lights also keep
 * `animated = false` so Scene.animate() never bypasses the render graph; ExplicitTime
 * is lowered into an explicit `LightAnimation` render-graph node via `attachLightAnimationNode`.
 */
export function applyAnimationPolicy(scene: Scene, mode: LightAnimationMode): void {
    kLightAnimationModes.set(scene, mode);
    for (const camera of scene.getCameras()) camera.animated = false;
    for (const light of scene.analyticLights) (light as { animated?: boolean }).animated = false;
}

/**
 * Lowers the legacy `LightAnimationMode.ExplicitTime` load option into an explicit `LightAnimation`
 * render-graph node (D127 / A449) when the graph does not already contain one. Wires `FrameClock.clock`
 * (when present) into `LightAnimation.clock` and `LightAnimation.state` into every pass declaring an
 * unconnected `lightingState` input. Returns true when a node was attached.
 */
export function attachLightAnimationNode(graph: RenderGraph, scene: Scene | null | undefined, time = 0): boolean {
    if (!scene || getLightAnimationMode(scene) !== LightAnimationMode.ExplicitTime || countAnimatedLights(scene) === 0) {
        return false;
    }
    const existing = graph.getPasses();
    if (existing.some(({ pass }) => pass instanceof LightAnimation)) return false;

    let id = "LightAnimation";
    let suffix = 0;
    while (graph.getPass(id)) id = `LightAnimation_${++suffix}`;

    const pass = createPass(graph.device, "LightAnimation", new Properties({ mode: "ExplicitTime", time }));
    graph.addPass(pass, id);

    const clockPass = existing.find(({ pass: p }) => p instanceof FrameClock);
    if (clockPass) {
        graph.addEdge(`${clockPass.name}.clock`, `${id}.clock`);
    }

    const connectedInputs = new Set(graph.getEdges().map((e) => `${e.dstPass}.${e.dstField}`));
    const cd = { defaultTexDims: [1, 1] as [number, number], defaultTexFormat: 0 };
    for (const { name, pass: target } of existing) {
        const refl = target.reflect(cd);
        if (refl.getField("lightingState") && !connectedInputs.has(`${name}.lightingState`)) {
            graph.addEdge(`${id}.state`, `${name}.lightingState`);
        }
    }
    return true;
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
    // Animated light properties were just reset to their load-time values. Scene.animate skips a repeated time,
    // so force the next pose to re-sample them; otherwise a render at the previous time would keep the reset values.
    if (getLightAnimationMode(scene) === LightAnimationMode.ExplicitTime && countAnimatedLights(scene) > 0) {
        scene.invalidateAnimation();
    }
}

/** Validate a driver frame index: absent stays absent, anything but a uint32 is rejected. */
export function parseFrameIndex(value: unknown): number | undefined {
    if (value === undefined || value === null) return undefined;
    if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > kMaxFrameIndex) {
        throw new Error(`frameIndex must be an integer in [0, ${kMaxFrameIndex}]; got ${JSON.stringify(value)}.`);
    }
    return value;
}

/**
 * Update only explicit clock parameters; persistent pass history remains intact.
 * `time` goes to every pass with a time parameter. `frameIndex` is opt-in: without
 * it, frame-addressed passes keep the index their graph was built with (stack/3
 * behaviour, so stack/3 clips replay unchanged); with it, every pass that has a
 * `frameIndex` property is set to it before the frame executes. An explicit
 * physics step selects solver state independently of both clocks. On a cut, raster motion is zero.
 */
export function sampleFrame(
    graph: RenderGraph, time: number, frameIndex?: number, physicsStep?: number, resetMotion = false,
): void {
    if (!Number.isFinite(time)) throw new Error("Frame time must be finite.");
    if (physicsStep !== undefined) validatePhysicsStep(physicsStep);
    const passes = graph.getPasses();
    const clockPasses = passes.filter(({ pass }) => pass instanceof FrameClock);
    if (clockPasses.length > 0) {
        // A418 (v2 explicit graph clock): feed FrameClock nodes directly and stop overwriting
        // downstream pass `time` / `frameIndex` properties.
        for (const { pass } of clockPasses) {
            pass.setProperties(
                new Properties({
                    sourceTime: time,
                    presentationTime: time,
                    ...(frameIndex !== undefined ? { frameIndex } : {}),
                    resetMotion,
                }),
            );
        }
        for (const { pass } of passes) {
            const sampled = pass as TimeSampledPass;
            sampled.setMotionReset?.(resetMotion);
            if (physicsStep !== undefined && sampled.setPhysicsStep) sampled.setPhysicsStep(physicsStep);
        }
        return;
    }
    // Frozen v1 replay path: graphs without a FrameClock node keep the stack/2 + stack/3.1 property-write hooks.
    for (const { pass } of passes) {
        const sampled = pass as TimeSampledPass;
        sampled.setMotionReset?.(resetMotion);
        if (physicsStep !== undefined && sampled.setPhysicsStep) sampled.setPhysicsStep(physicsStep);
        else if (sampled.setTime) sampled.setTime(time);
        else if (pass.getProperties().has("time")) {
            pass.setProperties(new Properties({ time }));
            if (Number(pass.getProperties().get("time", Number.NaN)) !== time) {
                throw new Error(`${pass.name}: explicit time update was not applied.`);
            }
        }
        if (frameIndex !== undefined && pass.getProperties().has(kFrameIndexProperty)) {
            pass.setProperties(new Properties({ [kFrameIndexProperty]: frameIndex }));
            if (Number(pass.getProperties().get(kFrameIndexProperty, Number.NaN)) !== frameIndex) {
                throw new Error(`${pass.name}: frame index update was not applied.`);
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

/** Samples only physics in still renders, preserving the existing clock of other passes. */
export function sampleStillPhysics(graph: RenderGraph, time?: number, step?: number): void {
    if (time === undefined && step === undefined) return;
    if (step !== undefined) validatePhysicsStep(step);
    for (const { pass } of graph.getPasses()) {
        const physics = pass as TimeSampledPass;
        if (!physics.setPhysicsStep) continue;
        if (step !== undefined) physics.setPhysicsStep(step);
        else if (time !== undefined) physics.setTime?.(time);
    }
}
