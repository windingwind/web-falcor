/** Bind the evaluated lighting program to Web Falcor's existing scene lights and materials. */
import {
    EnvMap, LightType as NativeType, SceneLight, cross, float3, float4x4,
    normalize3, transformVector, type AnalyticLight, type Scene,
} from "@web-falcor/falcor";
import {
    LightingInputError, evaluateLighting, isAnalytic, lightUnit, type EvaluatedLighting, type Light, type Vector,
} from "./scene-light-program.js";
import { kHdriDirectory, kHdriPresets } from "./hdri-presets.js";
import { hemisphereImage } from "./hemisphere-env.js";
import type { Device } from "@web-falcor/falcor";

const kEnvironment = "env:world";
const kRadians = Math.PI / 180;
const kUp = new float3(0, 1, 0);
const kDown = new float3(0, -1, 0);
const kX = new float3(1, 0, 0);
const kY = new float3(0, 1, 0);
const kZ = new float3(0, 0, 1);

interface EnvironmentState {
    env: EnvMap | null;
    intensity: number;
    rotation: Vector;
}
interface Baseline {
    rows: Light[];
    lights: Map<string, AnalyticLight>;
    environment: EnvironmentState;
    emissive: Map<number, number>;
}
const baselines = new WeakMap<Scene, Baseline>();

/** Loaded preset HDRIs for one device. A new device (init) starts an empty cache. */
let presetDevice: Device | null = null;
const presetMaps = new Map<string, EnvMap>();

function presetCache(device: Device): Map<string, EnvMap> {
    if (presetDevice !== device) {
        presetMaps.clear();
        presetDevice = device;
    }
    return presetMaps;
}

/** Preset HDRIs the program uses that are not loaded on this device yet. */
export function missingEnvironmentPresets(device: Device, program: EvaluatedLighting): string[] {
    const cache = presetCache(device);
    const ids = program.lights.flatMap((light) => (light.type === "environment" && light.hdri ? [light.hdri] : []));
    return [...new Set(ids)].filter((id) => !cache.has(id));
}

function hex(bytes: ArrayBuffer): string {
    return [...new Uint8Array(bytes)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** Fetch, check and decode staged preset HDRIs. A missing file or a SHA-256 mismatch is a staging error. */
export async function loadEnvironmentPresets(device: Device, ids: readonly string[]): Promise<void> {
    const cache = presetCache(device);
    for (const id of ids) {
        const preset = kHdriPresets.find((entry) => entry.id === id);
        if (!preset) throw new Error(`HDRI preset ${id} is not listed`);
        const url = `${kHdriDirectory}/${preset.file}`;
        const response = await fetch(url);
        if (!response.ok) throw new Error(`HDRI preset ${id}: ${url} is not staged (${response.status})`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        const digest = hex(await crypto.subtle.digest("SHA-256", bytes));
        if (digest !== preset.sha256) throw new Error(`HDRI preset ${id}: SHA-256 ${digest} does not match ${preset.sha256}`);
        const isExr = preset.file.toLowerCase().endsWith(".exr");
        const image = await EnvMap.decodeOnPool(bytes, isExr);
        cache.set(id, EnvMap.createFromDecoded(device, { image, bytes, isExr, path: url }));
    }
}

function xyz(v: float3): Vector { return [v.x, v.y, v.z]; }
function directionOf(v: float3 | undefined): Vector { return xyz(normalize3(v ?? kDown)); }
function length(v: float3): number { return Math.hypot(v.x, v.y, v.z); }

function capturedLight(light: AnalyticLight): AnalyticLight {
    // Read the live SceneLight properties explicitly. Its setters and fields use private backing data.
    return {
        type: light.type, name: light.name, active: light.active, animated: light.animated,
        intensity: light.intensity.clone(), posW: light.posW?.clone(), dirW: light.dirW?.clone(),
        angle: light.angle, openingAngle: light.openingAngle, penumbraAngle: light.penumbraAngle, spotFalloff: light.spotFalloff,
        range: light.range, castShadow: light.castShadow, transMat: light.transMat?.clone(),
        nodeID: light.nodeID, propertyAnimation: light.propertyAnimation,
    };
}

function analyticType(light: AnalyticLight): Light["type"] {
    switch (light.type) {
        case NativeType.Point: return (light.openingAngle ?? Math.PI) < Math.PI ? "spot" : "point";
        case NativeType.Directional: return "directional";
        case NativeType.Distant: return "sun";
        case NativeType.Rect: return "rectangle";
        case NativeType.Disc: return "disc";
        case NativeType.Sphere: return "sphere";
    }
}

function nativeRow(light: AnalyticLight, id: string): Light {
    const type = analyticType(light);
    const intensity = Math.max(0, ...xyz(light.intensity));
    const row: Light = {
        id, type, unit: lightUnit(type), name: light.name || id, enabled: light.active !== false,
        castShadow: light.castShadow !== false, intensity,
        color: intensity ? xyz(light.intensity).map((entry) => entry / intensity) as Vector : [1, 1, 1],
    };
    if (type === "point" || type === "spot") {
        row.position = xyz(light.posW ?? new float3());
        row.range = light.range && light.range > 0 ? light.range : null;
    }
    if (type === "spot") {
        const edge = light.openingAngle ?? Math.PI / 4;
        row.direction = directionOf(light.dirW);
        row.outerConeDeg = edge / kRadians;
        row.innerConeDeg = Math.max(0, edge - (light.penumbraAngle ?? 0)) / kRadians;
    }
    if (type === "directional" || type === "sun") row.direction = directionOf(light.dirW);
    if (type === "sun") row.angularDiameterDeg = light.angle === undefined ? 0.53 : 2 * light.angle / kRadians;
    if (type === "rectangle" || type === "disc" || type === "sphere") {
        const m = light.transMat ?? float4x4.identity();
        row.position = [m.get(0, 3), m.get(1, 3), m.get(2, 3)];
        const x = transformVector(m, kX), y = transformVector(m, kY);
        if (type !== "sphere") {
            row.direction = directionOf(transformVector(m, kZ));
            row.up = directionOf(y);
        }
        if (type === "rectangle") row.size = [2 * length(x), 2 * length(y)];
        else row.radius = length(x);
    }
    return row;
}

function envState(scene: Scene): EnvironmentState {
    const env = scene.getEnvMap();
    return { env, intensity: env?.intensity ?? 1, rotation: [...(env?.rotationDeg ?? [0, 0, 0])] as Vector };
}

/** Take the import baseline before a graph or sequence changes any light. */
export function rememberSceneLighting(scene: Scene): void {
    const lights = new Map(scene.analyticLights.map((light, index) => [`scene:${index}`, capturedLight(light)]));
    const rows = [...lights].map(([id, light]) => nativeRow(light, id));
    const emissive = new Map<number, number>();
    scene.materials.forEach((material, index) => {
        if (!material.header?.emissive) return;
        const id = `emissive:${index}`;
        emissive.set(index, material.basic.emissiveFactor ?? 1);
        rows.push({
            id, type: "emissive", name: material.name || id, enabled: true, intensity: 1, unit: "multiplier", materialIndex: index,
        });
    });
    const environment = envState(scene);
    rows.push({
        id: kEnvironment, type: "environment", unit: "multiplier", name: "Environment",
        enabled: environment.env !== null, present: environment.env !== null, intensity: 1, rotationDeg: environment.rotation,
    });
    baselines.set(scene, { rows, lights, environment, emissive });
}

export function resolveSceneLighting(scene: Scene | null, edits: unknown): EvaluatedLighting {
    if (!scene) throw new LightingInputError("lighting: no scene is loaded");
    const baseline = baselines.get(scene);
    if (!baseline) throw new Error("Scene lighting baseline was not initialized");
    return evaluateLighting(baseline.rows, edits);
}

function toNativeTransform(row: Light): float4x4 {
    const p = row.position!;
    const n = row.direction ? new float3(...row.direction) : kZ;
    const u = row.up ? new float3(...row.up) : kUp;
    const x = normalize3(cross(u, n)), y = cross(n, x);
    const width = row.size ? row.size[0] / 2 : row.radius!;
    const height = row.size ? row.size[1] / 2 : row.radius!;
    const thickness = row.type === "sphere" ? row.radius! : 1;
    return float4x4.fromRows([
        [x.x * width, y.x * height, n.x * thickness, p[0]],
        [x.y * width, y.y * height, n.y * thickness, p[1]],
        [x.z * width, y.z * height, n.z * thickness, p[2]],
        [0, 0, 0, 1],
    ]);
}

function applyAnalyticFields(native: AnalyticLight, row: Light, fields: ReadonlySet<string>, all: boolean): void {
    const has = (...names: string[]) => all || names.some((name) => fields.has(name));
    if (has("name")) native.name = row.name;
    if (has("enabled")) native.active = row.enabled;
    if (has("castShadow")) native.castShadow = row.castShadow;
    if (has("range")) native.range = row.range ?? undefined;
    if (has("color", "colorTemperatureK", "intensity")) {
        const sampled = nativeRow(native, row.id);
        const rgb = has("color", "colorTemperatureK") ? row.color! : sampled.color!;
        const power = has("intensity") ? row.intensity : sampled.intensity;
        native.intensity = new float3(rgb[0] * power, rgb[1] * power, rgb[2] * power);
    }
    if (native.type === NativeType.Rect || native.type === NativeType.Disc || native.type === NativeType.Sphere) {
        if (has("position", "direction", "up", "size", "radius")) {
            const animated = nativeRow(native, row.id);
            const position = has("position") ? row.position : animated.position;
            const direction = has("direction") ? row.direction : animated.direction;
            const up = has("up") ? row.up : animated.up;
            const size = has("size") ? row.size : animated.size;
            const radius = has("radius") ? row.radius : animated.radius;
            native.transMat = toNativeTransform({ ...row, position, direction, up, size, radius });
        }
    } else {
        if (has("position")) native.posW = row.position ? new float3(...row.position) : undefined;
        if (has("direction")) native.dirW = row.direction ? new float3(...row.direction) : undefined;
    }
    if (row.type === "sun" && has("angularDiameterDeg")) native.angle = row.angularDiameterDeg! * kRadians / 2;
    if (row.type === "spot" && has("outerConeDeg", "innerConeDeg")) {
        const currentOuter = native.openingAngle ?? Math.PI / 4;
        const currentInner = Math.max(0, currentOuter - (native.penumbraAngle ?? 0));
        native.openingAngle = has("outerConeDeg") ? row.outerConeDeg! * kRadians : currentOuter;
        const inner = has("innerConeDeg") ? row.innerConeDeg! * kRadians : currentInner;
        native.penumbraAngle = Math.max(0, native.openingAngle - inner);
    }
}

const kNative: Record<string, NativeType> = {
    point: NativeType.Point, spot: NativeType.Point, directional: NativeType.Directional, sun: NativeType.Distant,
    rectangle: NativeType.Rect, disc: NativeType.Disc, sphere: NativeType.Sphere,
};

function restoreEnv(scene: Scene, state: EnvironmentState): void {
    if (state.env) {
        state.env.intensity = state.intensity;
        state.env.setRotation(state.rotation);
    }
    if (scene.getEnvMap() !== state.env) scene.setEnvMap(state.env);
}

export interface LightingScope {
    refreshAnimatedLights(): void;
    restore(): void;
}

/** Install one program for the render or sequence, then restore the previous scene state. */
export function installSceneLighting(scene: Scene, program: EvaluatedLighting): LightingScope {
    const baseline = baselines.get(scene)!;
    const previousLights = [...scene.analyticLights];
    const previousEnvironment = envState(scene);
    const previousEmission = new Map<number, { factor?: number; enabled: boolean }>();
    const refresh: Array<() => void> = [];
    const replacements: AnalyticLight[] = [];
    for (const row of program.lights) {
        if (!isAnalytic(row.type)) continue;
        const imported = baseline.lights.get(row.id);
        const fields = program.edited.get(row.id);
        const changedType = !imported || analyticType(imported) !== row.type;
        const native = new SceneLight(changedType ? {
            type: kNative[row.type]!, intensity: new float3(), animated: false,
        } : capturedLight(imported));
        if (fields) {
            applyAnalyticFields(native, row, fields, changedType);
            if (native.animated && (native.nodeID !== undefined || native.propertyAnimation)) {
                refresh.push(() => applyAnalyticFields(native, row, fields, false));
            }
        }
        replacements.push(native);
    }
    const environment = program.lights.find((light) => light.id === kEnvironment)!;
    const preset = environment.hdri ? presetCache(scene.device).get(environment.hdri) : undefined;
    if (environment.hdri && !preset) throw new Error(`HDRI preset ${environment.hdri} was not loaded`);
    const source = preset ?? (environment.color ? new EnvMap(scene.device, environment.groundColor
        ? hemisphereImage(environment.color, environment.groundColor)
        : { width: 1, height: 1, data: new Float32Array([...environment.color, 1]) },
    ) : baseline.environment.env);
    // A replaced source (colour or preset) uses the multiplier as is; the imported one keeps its own intensity.
    const replaced = preset !== undefined || environment.color !== undefined;
    const restore = () => {
        scene.analyticLights.splice(0, scene.analyticLights.length, ...previousLights);
        scene.updateLights();
        scene.invalidateAnimation();
        restoreEnv(scene, previousEnvironment);
        for (const [index, previous] of previousEmission) {
            const material = scene.getMaterial(index);
            material.basic = { ...material.basic, emissiveFactor: previous.factor };
            material.header = { ...material.header, emissive: previous.enabled };
            scene.updateMaterial(index);
        }
    };
    const refreshAnimatedLights = () => {
        if (refresh.length) {
            for (const update of refresh) update();
            scene.updateLights();
        }
    };
    try {
        scene.analyticLights.splice(0, scene.analyticLights.length, ...replacements);
        scene.updateLights();
        scene.invalidateAnimation();
        for (const row of program.lights) {
            if (row.type !== "emissive") continue;
            const index = row.materialIndex!;
            const material = scene.getMaterial(index);
            const factor = baseline.emissive.get(index)! * (row.enabled ? row.intensity : 0);
            const enabled = row.enabled && factor > 0;
            if ((material.basic.emissiveFactor ?? 1) === factor && material.header?.emissive === enabled) continue;
            previousEmission.set(index, { factor: material.basic.emissiveFactor, enabled: material.header?.emissive ?? false });
            material.basic = { ...material.basic, emissiveFactor: factor };
            material.header = { ...material.header, emissive: enabled };
            scene.updateMaterial(index);
        }
        restoreEnv(scene, {
            env: source, intensity: environment.enabled ? environment.intensity * (replaced ? 1 : baseline.environment.intensity) : 0,
            rotation: environment.rotationDeg!,
        });
    } catch (error) {
        restore();
        throw error;
    }
    return { refreshAnimatedLights, restore };
}
