/**
 * Graph-controlled scene light & environment override node (A223 / D146).
 * Targets one light ID (`scene:<index>`, `user:<name>`, `emissive:<materialIndex>`, `env:world`) per node,
 * reads the scene's documented read-only `scene.importedBaseline` (no module-level globals), uses shared
 * light-size definitions from `LightSize.ts`, and chains deterministically via `inState -> state`.
 */
import {
    EnvMap, FieldFlags, LightType, Properties, RenderData, RenderPass, RenderPassReflection, ResourceFormat,
    SpotFalloff, cross, float3, float4x4, normalize3, registerRenderPass,
    kDefaultLightRadius, kDefaultSunAngularDiameterDeg, kMaxAngularDiameterDeg,
    angularDiameterDegToHalfAngleRad, checkLightRadius, checkAngularDiameterDeg,
    type AnalyticLight, type CompileData, type Device, type PropertyValue, type RenderContext, type Scene,
} from "@web-falcor/falcor";
import { PropertyReader, type Vector2, type Vector3 } from "../Utils/PropertyReader.js";

export type LightEditAction = "Set" | "Add" | "Remove" | "Enable";
export type LightEditType = "Point" | "Spot" | "Directional" | "Sun" | "Rectangle" | "Disc" | "Sphere" | "Emissive" | "Environment";

const kPassName = "LightEdit";
const kActions = ["Set", "Add", "Remove", "Enable"] as const;
const kLightTypes = ["Point", "Spot", "Directional", "Sun", "Rectangle", "Disc", "Sphere", "Emissive", "Environment"] as const;
const kDegToRad = Math.PI / 180;
const kMaxIntensity = 1e9;
const kMaxCoord = 1e6;
const kMinTempK = 1667;
const kMaxTempK = 25000;
const kUserIdPattern = /^user:[A-Za-z0-9._-]{1,64}$/;
const kSceneIdPattern = /^scene:(\d+)$/;
const kEmissiveIdPattern = /^emissive:(\d+)$/;

interface LightEditParams {
    enabled: boolean;
    lightId: string;
    action: LightEditAction;
    lightType?: LightEditType;
    name?: string;
    active?: boolean;
    intensity?: number;
    color?: [number, number, number];
    colorTemperatureK?: number;
    castShadow?: boolean;
    position?: [number, number, number];
    direction?: [number, number, number];
    up?: [number, number, number];
    size?: [number, number];
    radius?: number;
    range?: number;
    innerConeDeg?: number;
    outerConeDeg?: number;
    angularDiameterDeg?: number;
    rotationDeg?: [number, number, number];
    groundColor?: [number, number, number];
}

const kDefaults: LightEditParams = {
    enabled: true,
    lightId: "scene:0",
    action: "Set",
};

/** Planckian-locus xy fit converted from CIE XYZ to normalized linear Rec.709 sRGB. */
export function kelvinToLinearRgb(kelvin: number): [number, number, number] {
    const t = kelvin;
    const x = t <= 4000
        ? -0.2661239e9 / t ** 3 - 0.234358e6 / t ** 2 + 0.8776956e3 / t + 0.179910
        : -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390;
    const y = t <= 2222
        ? -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683
        : t <= 4000
            ? -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
            : 3.081758 * x ** 3 - 5.8733867 * x ** 2 + 3.75112997 * x - 0.37001483;
    const X = x / y;
    const Z = (1 - x - y) / y;
    const rgb: [number, number, number] = [
        3.2406 * X - 1.5372 - 0.4986 * Z,
        -0.9689 * X + 1.8758 + 0.0415 * Z,
        0.0557 * X - 0.2040 + 1.0570 * Z,
    ];
    const peak = Math.max(...rgb, 1e-6);
    return [Math.max(rgb[0] / peak, 0), Math.max(rgb[1] / peak, 0), Math.max(rgb[2] / peak, 0)];
}

function buildAreaMatrix(pos: [number, number, number], dir: [number, number, number], up: [number, number, number], halfW: number, halfH: number): float4x4 {
    const z = normalize3(new float3(dir[0], dir[1], dir[2]));
    const rawUp = normalize3(new float3(up[0], up[1], up[2]));
    const xRaw = cross(rawUp, z);
    const xLen = Math.hypot(xRaw.x, xRaw.y, xRaw.z);
    if (xLen < 1e-5) throw new Error(`${kPassName}: area light 'up' must not be collinear with 'direction'`);
    const x = new float3(xRaw.x / xLen, xRaw.y / xLen, xRaw.z / xLen);
    const y = cross(z, x);
    const m = float4x4.identity();
    m.set(0, 0, x.x * halfW); m.set(1, 0, x.y * halfW); m.set(2, 0, x.z * halfW);
    m.set(0, 1, y.x * halfH); m.set(1, 1, y.y * halfH); m.set(2, 1, y.z * halfH);
    m.set(0, 2, z.x); m.set(1, 2, z.y); m.set(2, 2, z.z);
    m.set(0, 3, pos[0]); m.set(1, 3, pos[1]); m.set(2, 3, pos[2]);
    return m;
}

function buildSphereMatrix(pos: [number, number, number], radius: number): float4x4 {
    const m = float4x4.identity();
    m.set(0, 0, radius);
    m.set(1, 1, radius);
    m.set(2, 2, radius);
    m.set(0, 3, pos[0]);
    m.set(1, 3, pos[1]);
    m.set(2, 3, pos[2]);
    return m;
}

function makeSolidOrHemisphereEnv(
    device: Device,
    sky: [number, number, number],
    ground: [number, number, number] | undefined,
    intensity: number,
    rotationDeg: [number, number, number],
): EnvMap {
    let data: Float32Array;
    let width: number;
    let height: number;
    if (!ground) {
        width = 1;
        height = 1;
        data = new Float32Array([sky[0], sky[1], sky[2], 1]);
    } else {
        width = 4;
        height = 8;
        data = new Float32Array(width * height * 4);
        for (let y = 0; y < height; y++) {
            const c = y < height / 2 ? sky : ground;
            for (let x = 0; x < width; x++) {
                const i = (y * width + x) * 4;
                data[i] = c[0];
                data[i + 1] = c[1];
                data[i + 2] = c[2];
                data[i + 3] = 1;
            }
        }
    }
    const env = new EnvMap(device, { width, height, data } as never);
    env.intensity = intensity;
    env.setRotation([rotationDeg[0], rotationDeg[1], rotationDeg[2]]);
    return env;
}

function cloneLight(l: Readonly<AnalyticLight>): AnalyticLight {
    return {
        type: l.type,
        name: l.name,
        active: l.active,
        animated: l.animated,
        intensity: l.intensity.clone(),
        posW: l.posW?.clone(),
        dirW: l.dirW?.clone(),
        angle: l.angle,
        openingAngle: l.openingAngle,
        penumbraAngle: l.penumbraAngle,
        radius: l.radius,
        spotFalloff: l.spotFalloff,
        range: l.range,
        castShadow: l.castShadow,
        transMat: l.transMat?.clone(),
        nodeID: l.nodeID,
        propertyAnimation: l.propertyAnimation,
    };
}

function restoreLightingFromBaseline(scene: Scene): void {
    const base = scene.importedBaseline;
    scene.replaceAnalyticLights(base.lights.map((entry) => ({ id: entry.id, light: cloneLight(entry.light) })));
    // Restore imported emissive factors on emissive materials.
    for (const m of base.materials) {
        if (!m.header.emissive) continue;
        const mat = scene.getMaterial(m.index);
        mat.basic.emissiveFactor = m.basic.emissiveFactor ?? 1;
        if (mat.header) mat.header.emissive = true;
        scene.updateMaterial(m.index);
    }
    // Restore imported environment map.
    const envBase = base.environment;
    if (envBase.envMap) {
        envBase.envMap.intensity = envBase.intensity;
        envBase.envMap.setRotation([envBase.rotationDeg[0], envBase.rotationDeg[1], envBase.rotationDeg[2]]);
    }
    scene.setEnvMap(envBase.envMap, { isOverride: true });
}

function readOptNum(reader: PropertyReader, props: Properties, key: string, cur: number | undefined, min: number, max: number): number | undefined {
    return props.has(key) ? reader.number(key, cur ?? min, min, max) : cur;
}

function readOptBool(reader: PropertyReader, props: Properties, key: string, cur: boolean | undefined): boolean | undefined {
    return props.has(key) ? reader.boolean(key, cur ?? false) : cur;
}

function readString(reader: PropertyReader, key: string, current: string): string {
    return reader.structured(key, current, (v) => {
        if (typeof v !== "string") throw new Error(`expected a string, got ${JSON.stringify(v)}`);
        return v;
    });
}

function readStringEnum<T extends string>(reader: PropertyReader, key: string, current: T, allowed: readonly T[]): T {
    return reader.structured(key, current, (v) => {
        if (typeof v !== "string" || !(allowed as readonly string[]).includes(v)) {
            throw new Error(`expected one of ${allowed.join(", ")}, got ${JSON.stringify(v)}`);
        }
        return v as T;
    });
}

function readOptStr(reader: PropertyReader, props: Properties, key: string, cur: string | undefined): string | undefined {
    return props.has(key) ? readString(reader, key, cur ?? "") : cur;
}

function readOptVec3(reader: PropertyReader, props: Properties, key: string, cur: [number, number, number] | undefined, min: number, max: number): [number, number, number] | undefined {
    return props.has(key) ? ([...reader.vector3(key, (cur ?? [0, 0, 0]) as Vector3, min, max)] as [number, number, number]) : cur;
}

function readOptVec2(reader: PropertyReader, props: Properties, key: string, cur: [number, number] | undefined, min: number, max: number): [number, number] | undefined {
    return props.has(key) ? ([...reader.vector2(key, (cur ?? [1, 1]) as Vector2, min, max)] as [number, number]) : cur;
}

export class LightEdit extends RenderPass {
    private mParams: LightEditParams = { ...kDefaults };

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const cur = this.mParams;
        const enabled = reader.boolean("enabled", cur.enabled);
        const lightId = readString(reader, "lightId", cur.lightId);
        const action = readStringEnum(reader, "action", cur.action, kActions);
        const lightType = properties.has("lightType")
            ? readStringEnum(reader, "lightType", cur.lightType ?? "Point", kLightTypes)
            : cur.lightType;
        const name = readOptStr(reader, properties, "name", cur.name);
        const active = readOptBool(reader, properties, "active", cur.active);
        const intensity = readOptNum(reader, properties, "intensity", cur.intensity, 0, kMaxIntensity);
        const hasColorInProps = properties.has("color");
        const hasTempInProps = properties.has("colorTemperatureK");
        if (hasColorInProps && hasTempInProps) {
            throw new Error(`${kPassName}: 'color' and 'colorTemperatureK' are mutually exclusive in one edit`);
        }
        let color = readOptVec3(reader, properties, "color", cur.color, 0, 1);
        let colorTemperatureK = readOptNum(reader, properties, "colorTemperatureK", cur.colorTemperatureK, kMinTempK, kMaxTempK);
        if (hasColorInProps) colorTemperatureK = undefined;
        if (hasTempInProps) color = undefined;
        const castShadow = readOptBool(reader, properties, "castShadow", cur.castShadow);
        const position = readOptVec3(reader, properties, "position", cur.position, -kMaxCoord, kMaxCoord);
        const direction = readOptVec3(reader, properties, "direction", cur.direction, -kMaxCoord, kMaxCoord);
        const up = readOptVec3(reader, properties, "up", cur.up, -kMaxCoord, kMaxCoord);
        const size = readOptVec2(reader, properties, "size", cur.size, 1e-5, kMaxCoord);
        const radius = readOptNum(reader, properties, "radius", cur.radius, 0, kMaxCoord);
        const range = readOptNum(reader, properties, "range", cur.range, 0, kMaxCoord);
        const innerConeDeg = readOptNum(reader, properties, "innerConeDeg", cur.innerConeDeg, 0, 90);
        const outerConeDeg = readOptNum(reader, properties, "outerConeDeg", cur.outerConeDeg, 0, 90);
        const angularDiameterDeg = readOptNum(reader, properties, "angularDiameterDeg", cur.angularDiameterDeg, 0, kMaxAngularDiameterDeg - 1e-6);
        const rotationDeg = readOptVec3(reader, properties, "rotationDeg", cur.rotationDeg, -3600, 3600);
        const groundColor = readOptVec3(reader, properties, "groundColor", cur.groundColor, 0, 1);
        reader.rejectUnknown();

        // Cross-field validation (atomic: throws before mutating mParams).
        if (!kSceneIdPattern.test(lightId) && !kUserIdPattern.test(lightId) && !kEmissiveIdPattern.test(lightId) && lightId !== "env:world") {
            throw new Error(`${kPassName}: invalid lightId '${lightId}' (expected scene:N, user:<name>, emissive:N, or env:world)`);
        }
        if (action === "Add" && !kUserIdPattern.test(lightId)) {
            throw new Error(`${kPassName}: action 'Add' requires a 'user:<name>' lightId, got '${lightId}'`);
        }
        if (direction && Math.hypot(direction[0], direction[1], direction[2]) < 1e-6) {
            throw new Error(`${kPassName}: 'direction' must be nonzero`);
        }
        if (up && Math.hypot(up[0], up[1], up[2]) < 1e-6) {
            throw new Error(`${kPassName}: 'up' must be nonzero`);
        }
        if (innerConeDeg !== undefined && outerConeDeg !== undefined && innerConeDeg > outerConeDeg) {
            throw new Error(`${kPassName}: innerConeDeg (${innerConeDeg}) must be <= outerConeDeg (${outerConeDeg})`);
        }
        if (radius !== undefined) checkLightRadius(radius);
        if (angularDiameterDeg !== undefined) checkAngularDiameterDeg(angularDiameterDeg);
        if (groundColor !== undefined && color === undefined && lightId === "env:world") {
            throw new Error(`${kPassName}: 'groundColor' requires 'color' on env:world`);
        }

        this.mParams = {
            enabled, lightId, action, lightType, name, active, intensity, color, colorTemperatureK,
            castShadow, position, direction, up, size, radius, range, innerConeDeg, outerConeDeg,
            angularDiameterDeg, rotationDeg, groundColor,
        };
    }

    override getProperties(): Properties {
        const p = this.mParams;
        const out: Record<string, unknown> = {
            enabled: p.enabled,
            lightId: p.lightId,
            action: p.action,
        };
        const optionalKeys: (keyof LightEditParams)[] = [
            "lightType", "name", "active", "intensity", "color", "colorTemperatureK", "castShadow",
            "position", "direction", "up", "size", "radius", "range", "innerConeDeg", "outerConeDeg",
            "angularDiameterDeg", "rotationDeg", "groundColor",
        ];
        for (const key of optionalKeys) {
            const val = p[key];
            if (val !== undefined) out[key] = Array.isArray(val) ? [...val] : val;
        }
        return new Properties(out as Record<string, PropertyValue>);
    }

    override reflect(_compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        r.addInput("inState", "Optional upstream LightEdit state for deterministic multi-light chaining")
            .format(ResourceFormat.RGBA32Float)
            .flags(FieldFlags.Optional);
        r.addOutput("state", "LightEdit ordering token (activeLights, enabled, 0, 1)")
            .texture2D(1, 1)
            .format(ResourceFormat.RGBA32Float);
        return r;
    }

    private effectiveColor(fallback: [number, number, number]): [number, number, number] {
        const p = this.mParams;
        if (p.colorTemperatureK !== undefined) return kelvinToLinearRgb(p.colorTemperatureK);
        if (p.color !== undefined) return p.color;
        return fallback;
    }

    private buildNewAnalyticLight(): AnalyticLight {
        const p = this.mParams;
        const type = p.lightType;
        if (!type || type === "Emissive" || type === "Environment") {
            throw new Error(`${kPassName}: action 'Add' requires an analytic lightType (got '${type ?? "undefined"}')`);
        }
        if (p.intensity === undefined) throw new Error(`${kPassName}: action 'Add' requires 'intensity'`);
        const rgb = this.effectiveColor([1, 1, 1]);
        const intensity = new float3(rgb[0] * p.intensity, rgb[1] * p.intensity, rgb[2] * p.intensity);
        const common = {
            name: p.name ?? p.lightId,
            active: p.active ?? true,
            castShadow: p.castShadow ?? true,
            intensity,
        };
        switch (type) {
            case "Point": {
                if (!p.position) throw new Error(`${kPassName}: Point light requires 'position'`);
                return {
                    ...common,
                    type: LightType.Point,
                    posW: new float3(p.position[0], p.position[1], p.position[2]),
                    openingAngle: Math.PI,
                    penumbraAngle: 0,
                    radius: p.radius ?? kDefaultLightRadius,
                    range: p.range && p.range > 0 ? p.range : undefined,
                };
            }
            case "Spot": {
                if (!p.position || !p.direction || p.innerConeDeg === undefined || p.outerConeDeg === undefined) {
                    throw new Error(`${kPassName}: Spot light requires 'position', 'direction', 'innerConeDeg', 'outerConeDeg'`);
                }
                const dir = normalize3(new float3(p.direction[0], p.direction[1], p.direction[2]));
                const outer = p.outerConeDeg * kDegToRad;
                const inner = p.innerConeDeg * kDegToRad;
                return {
                    ...common,
                    type: LightType.Point,
                    posW: new float3(p.position[0], p.position[1], p.position[2]),
                    dirW: dir,
                    openingAngle: outer,
                    penumbraAngle: Math.max(0, outer - inner),
                    spotFalloff: SpotFalloff.Khronos,
                    radius: p.radius ?? kDefaultLightRadius,
                    range: p.range && p.range > 0 ? p.range : undefined,
                };
            }
            case "Directional": {
                if (!p.direction) throw new Error(`${kPassName}: Directional light requires 'direction'`);
                return {
                    ...common,
                    type: LightType.Directional,
                    dirW: normalize3(new float3(p.direction[0], p.direction[1], p.direction[2])),
                };
            }
            case "Sun": {
                if (!p.direction) throw new Error(`${kPassName}: Sun light requires 'direction'`);
                const angDeg = p.angularDiameterDeg ?? kDefaultSunAngularDiameterDeg;
                return {
                    ...common,
                    type: LightType.Distant,
                    dirW: normalize3(new float3(p.direction[0], p.direction[1], p.direction[2])),
                    angle: angularDiameterDegToHalfAngleRad(angDeg),
                };
            }
            case "Rectangle": {
                if (!p.position || !p.direction || !p.up || !p.size) {
                    throw new Error(`${kPassName}: Rectangle light requires 'position', 'direction', 'up', 'size'`);
                }
                return {
                    ...common,
                    type: LightType.Rect,
                    transMat: buildAreaMatrix(p.position, p.direction, p.up, 0.5 * p.size[0], 0.5 * p.size[1]),
                };
            }
            case "Disc": {
                if (!p.position || !p.direction || !p.up || p.radius === undefined || p.radius <= 0) {
                    throw new Error(`${kPassName}: Disc light requires 'position', 'direction', 'up', and positive 'radius'`);
                }
                return {
                    ...common,
                    type: LightType.Disc,
                    transMat: buildAreaMatrix(p.position, p.direction, p.up, p.radius, p.radius),
                };
            }
            case "Sphere": {
                if (!p.position || p.radius === undefined || p.radius <= 0) {
                    throw new Error(`${kPassName}: Sphere light requires 'position' and positive 'radius'`);
                }
                return {
                    ...common,
                    type: LightType.Sphere,
                    transMat: buildSphereMatrix(p.position, p.radius),
                };
            }
        }
    }

    private applyEdit(scene: Scene): void {
        const p = this.mParams;
        // 1. Environment light (`env:world`)
        if (p.lightId === "env:world") {
            const baseEnv = scene.importedBaseline.environment;
            if (p.action === "Remove") throw new Error(`${kPassName}: cannot remove 'env:world' (use action 'Enable' with active=false)`);
            const curEnv = scene.getEnvMap();
            if (p.action === "Enable" && p.active === false) {
                scene.setEnvMap(null, { isOverride: true });
                return;
            }
            const targetIntensity = p.intensity !== undefined
                ? (p.color !== undefined ? p.intensity : baseEnv.intensity * p.intensity)
                : (curEnv?.intensity ?? baseEnv.intensity);
            const targetRot: [number, number, number] = p.rotationDeg
                ?? (curEnv ? [...curEnv.rotationDeg] as [number, number, number] : [...baseEnv.rotationDeg] as [number, number, number]);
            if (p.color !== undefined) {
                const env = makeSolidOrHemisphereEnv(this.device, p.color, p.groundColor, targetIntensity, targetRot);
                scene.setEnvMap(env, { isOverride: true });
                return;
            }
            const env = curEnv ?? baseEnv.envMap;
            if (!env) {
                if (p.active === false) return;
                throw new Error(`${kPassName}: env:world has no imported environment; provide 'color' to create one`);
            }
            env.intensity = targetIntensity;
            env.setRotation([targetRot[0], targetRot[1], targetRot[2]]);
            scene.setEnvMap(env, { isOverride: true });
            return;
        }

        // 2. Emissive material (`emissive:<materialIndex>`)
        const emissiveMatch = kEmissiveIdPattern.exec(p.lightId);
        if (emissiveMatch) {
            const matIdx = Number(emissiveMatch[1]);
            if (matIdx < 0 || matIdx >= scene.getMaterialCount()) {
                throw new Error(`${kPassName}: emissive material index ${matIdx} out of range`);
            }
            const mat = scene.getMaterial(matIdx);
            const baseMat = scene.importedBaseline.materials[matIdx];
            const baseFactor = baseMat?.basic.emissiveFactor ?? 1;
            if (p.action === "Enable" && p.active === false) {
                mat.basic.emissiveFactor = 0;
                if (mat.header) mat.header.emissive = false;
            } else {
                const mult = p.intensity ?? 1;
                mat.basic.emissiveFactor = baseFactor * mult;
                if (mat.header) mat.header.emissive = mat.basic.emissiveFactor > 0;
            }
            scene.updateMaterial(matIdx);
            return;
        }

        // 3. Analytic lights (`scene:N` or `user:<name>`)
        const ids = scene.getLightIds();
        const entries = scene.lights.map((l, i) => ({ id: ids[i] ?? `scene:${i}`, light: cloneLight(l) }));
        const existingIdx = entries.findIndex((e) => e.id === p.lightId);

        if (p.action === "Add") {
            if (existingIdx >= 0) throw new Error(`${kPassName}: light '${p.lightId}' already exists`);
            entries.push({ id: p.lightId, light: this.buildNewAnalyticLight() });
            scene.replaceAnalyticLights(entries);
            return;
        }
        if (existingIdx < 0) throw new Error(`${kPassName}: unknown light '${p.lightId}'`);
        if (p.action === "Remove") {
            entries.splice(existingIdx, 1);
            scene.replaceAnalyticLights(entries);
            return;
        }
        const target = entries[existingIdx]!.light;
        if (p.action === "Enable") {
            target.active = p.active ?? true;
            scene.replaceAnalyticLights(entries);
            return;
        }
        // Action "Set"
        if (p.name !== undefined) target.name = p.name;
        if (p.active !== undefined) target.active = p.active;
        if (p.castShadow !== undefined) target.castShadow = p.castShadow;
        if (p.intensity !== undefined || p.color !== undefined || p.colorTemperatureK !== undefined) {
            const curMag = Math.max(target.intensity.x, target.intensity.y, target.intensity.z, 0);
            const curRgb: [number, number, number] = curMag > 0
                ? [target.intensity.x / curMag, target.intensity.y / curMag, target.intensity.z / curMag]
                : [1, 1, 1];
            const rgb = this.effectiveColor(curRgb);
            const mag = p.intensity ?? curMag;
            target.intensity = new float3(rgb[0] * mag, rgb[1] * mag, rgb[2] * mag);
        }
        if (p.position !== undefined) {
            if (target.type === LightType.Rect || target.type === LightType.Disc || target.type === LightType.Sphere) {
                const m = (target.transMat ?? float4x4.identity()).clone();
                m.set(0, 3, p.position[0]); m.set(1, 3, p.position[1]); m.set(2, 3, p.position[2]);
                target.transMat = m;
            } else {
                target.posW = new float3(p.position[0], p.position[1], p.position[2]);
            }
        }
        if (p.direction !== undefined) {
            target.dirW = normalize3(new float3(p.direction[0], p.direction[1], p.direction[2]));
        }
        if (p.range !== undefined) target.range = p.range > 0 ? p.range : undefined;
        if (p.radius !== undefined) target.radius = p.radius;
        if (p.angularDiameterDeg !== undefined) {
            target.angle = angularDiameterDegToHalfAngleRad(p.angularDiameterDeg);
            if (target.type === LightType.Directional && p.angularDiameterDeg > 0) target.type = LightType.Distant;
        }
        if (p.outerConeDeg !== undefined || p.innerConeDeg !== undefined) {
            const outer = (p.outerConeDeg ?? ((target.openingAngle ?? Math.PI / 4) / kDegToRad)) * kDegToRad;
            const curInner = Math.max(0, (target.openingAngle ?? outer) - (target.penumbraAngle ?? 0));
            const inner = p.innerConeDeg !== undefined ? p.innerConeDeg * kDegToRad : Math.min(curInner, outer);
            target.openingAngle = outer;
            target.penumbraAngle = Math.max(0, outer - inner);
        }
        scene.replaceAnalyticLights(entries);
    }

    override execute(context: RenderContext, data: RenderData): void {
        if (!this.scene) throw new Error(`${kPassName} requires a scene.`);
        const scene = this.scene;
        const chained = data.getTexture("inState") !== undefined;
        if (!chained) restoreLightingFromBaseline(scene);
        if (this.mParams.enabled) this.applyEdit(scene);
        const out = data.getTexture("state");
        if (out) context.clearTexture(out, [scene.activeLights.length, this.mParams.enabled ? 1 : 0, 0, 1]);
    }
}

registerRenderPass("LightEdit", (device, properties) => new LightEdit(device, properties), {
    desc: "Graph-controlled non-destructive scene light and environment override (add/set/remove/enable by stable ID)",
});
