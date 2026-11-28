/** Resolve the ordered lighting protocol without modifying the loaded scene. */
import { kHdriPresetIds } from "./hdri-presets.js";

export type Vector = [number, number, number];
type Size = [number, number];
type AnalyticType = keyof typeof kGeometry;
type LightType = AnalyticType | "emissive" | "environment";
type Fields = Record<string, unknown>;

const kGeometry = {
    point: ["position"],
    spot: ["position", "direction", "innerConeDeg", "outerConeDeg"],
    directional: ["direction"],
    sun: ["direction"],
    rectangle: ["position", "direction", "up", "size"],
    disc: ["position", "direction", "up", "radius"],
    sphere: ["position", "radius"],
} as const;
const kColor: Vector = [1, 1, 1];
const kCommon = ["name", "intensity", "enabled", "color", "colorTemperatureK", "castShadow"];
const kOptional: Partial<Record<AnalyticType, readonly string[]>> = {
    point: ["range"], spot: ["range"], sun: ["angularDiameterDeg"],
};

export interface Light {
    id: string;
    type: LightType;
    name: string;
    intensity: number;
    unit: "cd" | "lx" | "cd/m2" | "multiplier";
    enabled: boolean;
    color?: Vector;
    colorTemperatureK?: number;
    castShadow?: boolean;
    position?: Vector;
    direction?: Vector;
    up?: Vector;
    size?: Size;
    radius?: number;
    range?: number | null;
    innerConeDeg?: number;
    outerConeDeg?: number;
    angularDiameterDeg?: number;
    materialIndex?: number;
    present?: boolean;
    rotationDeg?: Vector;
    /** Environment only: a preset CC0 HDRI that replaces the environment source (see hdri-presets.ts). */
    hdri?: string;
    /** Environment only: with `color` (the sky, above the horizon), the radiance below the horizon (two-colour hemisphere). */
    groundColor?: Vector;
}
export interface EvaluatedLighting {
    lights: Light[];
    edited: ReadonlyMap<string, ReadonlySet<string>>;
}

export class LightingInputError extends Error {}

function reject(path: string, message: string): never {
    throw new LightingInputError(`${path}: ${message}`);
}

function object(value: unknown, path: string): Fields {
    if (typeof value !== "object" || value === null || Array.isArray(value)) {
        reject(path, "expected an object");
    }
    return value as Fields;
}

function number(value: unknown, path: string, min = -Infinity, max = Infinity): number {
    if (typeof value !== "number" || !Number.isFinite(Math.fround(value)) || value < min || value > max) {
        reject(path, `expected a finite number in [${min}, ${max}]`);
    }
    return value;
}

function boolean(value: unknown, path: string): boolean {
    if (typeof value !== "boolean") reject(path, "expected a boolean");
    return value;
}

function vector(value: unknown, path: string, count: 2 | 3): Size | Vector {
    if (!Array.isArray(value) || value.length !== count) reject(path, `expected ${count} components`);
    return value.map((entry, index) => number(entry, `${path}[${index}]`)) as Size | Vector;
}

function unitDirection(value: unknown, path: string): Vector {
    const values = vector(value, path, 3) as Vector;
    const length = Math.hypot(...values);
    if (length === 0) reject(path, "direction must be nonzero");
    return values.map((component) => component / length) as Vector;
}

function color(value: unknown, path: string): Vector {
    const rgb = vector(value, path, 3) as Vector;
    if (rgb.some((entry) => entry < 0 || entry > 1)) reject(path, "linear RGB must be in [0, 1]");
    return rgb;
}

/** Planckian-locus xy fit, converted from XYZ to linear sRGB and normalized. */
function temperatureColor(t: number): Vector {
    const x = t <= 4000
        ? -0.2661239e9 / t ** 3 - 0.234358e6 / t ** 2 + 0.8776956e3 / t + 0.179910
        : -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390;
    const y = t <= 2222
        ? -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683
        : t <= 4000
            ? -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
            : 3.081758 * x ** 3 - 5.8733867 * x ** 2 + 3.75112997 * x - 0.37001483;
    const X = x / y, Z = (1 - x - y) / y;
    const rgb = [3.2406 * X - 1.5372 - 0.4986 * Z, -0.9689 * X + 1.8758 + 0.0415 * Z, 0.0557 * X - 0.2040 + 1.0570 * Z];
    const max = Math.max(...rgb);
    return rgb.map((entry) => Math.max(entry / max, 0)) as Vector;
}

export function isAnalytic(type: unknown): type is AnalyticType {
    return typeof type === "string" && Object.hasOwn(kGeometry, type);
}

export function lightUnit(type: LightType): Light["unit"] {
    if (type === "emissive" || type === "environment") return "multiplier";
    if (type === "point" || type === "spot") return "cd";
    return type === "directional" || type === "sun" ? "lx" : "cd/m2";
}

function allowed(fields: Fields, keys: readonly string[], path: string): void {
    for (const key of Object.keys(fields)) if (!keys.includes(key)) reject(`${path}.${key}`, "unsupported field");
}

function patchLight(previous: Light | undefined, id: string, fields: Fields, path: string): Light {
    const newType = Object.hasOwn(fields, "type") ? fields.type : previous?.type;
    if (!isAnalytic(newType) && (newType !== previous?.type || !previous)) reject(`${path}.type`, "unknown analytic light type");
    if (previous && !isAnalytic(previous.type) && newType !== previous.type) reject(`${path}.type`, "reserved light type cannot change");
    const type = newType as LightType;
    const analytic = isAnalytic(type);
    const changedType = type !== previous?.type;
    const geometry = analytic ? kGeometry[type] : [];
    allowed(fields, analytic ? ["type", ...kCommon, ...geometry, ...(kOptional[type] ?? [])] :
        type === "environment" ? ["name", "intensity", "enabled", "rotationDeg", "color", "hdri", "groundColor"] : ["name", "intensity", "enabled"], path);
    if (changedType) {
        for (const key of geometry) {
            if (!Object.hasOwn(fields, key)) reject(`${path}.${key}`, "required for this light type");
        }
    }
    const unit = lightUnit(type);
    const result: Light = changedType ? {
        id, type, unit,
        name: previous?.name ?? id,
        enabled: previous?.enabled ?? true,
        intensity: previous?.unit === unit ? previous.intensity : number(fields.intensity, `${path}.intensity`, 0),
        color: previous?.color ?? [...kColor],
        ...(previous?.colorTemperatureK === undefined ? {} : { colorTemperatureK: previous.colorTemperatureK }),
        castShadow: previous?.castShadow ?? true,
    } : { ...previous! };
    if (Object.hasOwn(fields, "name")) {
        if (typeof fields.name !== "string") reject(`${path}.name`, "expected a string");
        result.name = fields.name;
    }
    if (Object.hasOwn(fields, "intensity")) result.intensity = number(fields.intensity, `${path}.intensity`, 0);
    if (Object.hasOwn(fields, "enabled")) result.enabled = boolean(fields.enabled, `${path}.enabled`);
    if (Object.hasOwn(fields, "castShadow")) result.castShadow = boolean(fields.castShadow, `${path}.castShadow`);
    if (Object.hasOwn(fields, "color")) {
        if (Object.hasOwn(fields, "colorTemperatureK")) reject(path, "color and colorTemperatureK are mutually exclusive");
        if (Object.hasOwn(fields, "hdri")) reject(path, "color and hdri are mutually exclusive");
        result.color = color(fields.color, `${path}.color`);
        delete result.colorTemperatureK;
        if (type === "environment") {
            result.present = true;
            delete result.hdri;
        }
    }
    if (Object.hasOwn(fields, "hdri")) {
        if (typeof fields.hdri !== "string" || !kHdriPresetIds.includes(fields.hdri)) {
            reject(`${path}.hdri`, `expected one of the preset HDRIs: ${kHdriPresetIds.join(", ") || "(none staged)"}`);
        }
        result.hdri = fields.hdri;
        result.present = true;
        delete result.color;
        delete result.groundColor;
    }
    if (Object.hasOwn(fields, "groundColor")) {
        if (Object.hasOwn(fields, "hdri")) reject(path, "groundColor and hdri are mutually exclusive");
        if (!result.color) reject(`${path}.groundColor`, "groundColor needs a sky color: set color as well");
        result.groundColor = color(fields.groundColor, `${path}.groundColor`);
    }
    if (Object.hasOwn(fields, "colorTemperatureK")) {
        result.colorTemperatureK = number(fields.colorTemperatureK, `${path}.colorTemperatureK`, 1667, 25000);
        result.color = temperatureColor(result.colorTemperatureK);
    }
    for (const key of ["position", "rotationDeg"] as const) {
        if (Object.hasOwn(fields, key)) result[key] = vector(fields[key], `${path}.${key}`, 3) as Vector;
    }
    for (const key of ["direction", "up"] as const) {
        if (Object.hasOwn(fields, key)) result[key] = unitDirection(fields[key], `${path}.${key}`);
    }
    if (result.direction && result.up) {
        const alignment = result.direction.reduce((sum, component, i) => sum + component * result.up![i]!, 0);
        if (Math.abs(alignment) > 1 - 1e-6) reject(`${path}.up`, "up must not be parallel to direction");
    }
    if (Object.hasOwn(fields, "size")) {
        result.size = vector(fields.size, `${path}.size`, 2) as Size;
        if (result.size.some((entry) => Math.fround(entry) <= 0)) reject(`${path}.size`, "size must be positive");
    }
    if (Object.hasOwn(fields, "radius")) result.radius = number(fields.radius, `${path}.radius`, 1e-8);
    if (type === "point" || type === "spot") {
        if (Object.hasOwn(fields, "range")) result.range = fields.range === null ? null : number(fields.range, `${path}.range`, 1e-8);
        else result.range ??= null;
    }
    if (type === "spot") {
        if (Object.hasOwn(fields, "innerConeDeg")) result.innerConeDeg = number(fields.innerConeDeg, `${path}.innerConeDeg`, 0, 90);
        if (Object.hasOwn(fields, "outerConeDeg")) result.outerConeDeg = number(fields.outerConeDeg, `${path}.outerConeDeg`, 0, 90);
        if (result.innerConeDeg! > result.outerConeDeg!) reject(`${path}.innerConeDeg`, "inner cone exceeds outer cone");
    }
    if (type === "sun") {
        if (Object.hasOwn(fields, "angularDiameterDeg")) {
            result.angularDiameterDeg = number(fields.angularDiameterDeg, `${path}.angularDiameterDeg`, 0, 180);
        } else result.angularDiameterDeg ??= 0.53;
    }
    if (type === "environment" && result.enabled && !result.present) reject(`${path}.enabled`, "environment has no source");
    return result;
}

export function evaluateLighting(baseline: readonly Light[], edits: unknown = []): EvaluatedLighting {
    if (!Array.isArray(edits)) reject("lighting", "expected an array");
    const lights = new Map(baseline.map((light) => [light.id, light]));
    const used = new Set(lights.keys());
    const edited = new Map<string, Set<string>>();
    edits.forEach((operation, index) => {
        const path = `lighting[${index}]`;
        const op = object(operation, path);
        if (op.op === "add_light") {
            allowed(op, ["op", "light"], path);
            const { id, ...fields } = object(op.light, `${path}.light`);
            if (typeof id !== "string" || !/^user:[A-Za-z0-9._-]{1,64}$/.test(id)) reject(`${path}.light.id`, "expected user:<name>");
            if (used.has(id)) reject(`${path}.light.id`, `duplicate ID ${id}`);
            lights.set(id, patchLight(undefined, id, fields, `${path}.light`));
            used.add(id);
            edited.set(id, new Set(Object.keys(fields)));
            return;
        }
        if (op.op !== "remove_light" && op.op !== "set_light" && op.op !== "enable_light") reject(`${path}.op`, "unknown light operation");
        const id = op.light_id;
        const light = typeof id === "string" ? lights.get(id) : undefined;
        if (!light) reject(`${path}.light_id`, "unknown light ID");
        if (op.op === "remove_light") {
            allowed(op, ["op", "light_id"], path);
            if (!isAnalytic(light.type)) reject(`${path}.light_id`, "reserved light cannot be removed");
            lights.delete(light.id);
            return;
        }
        const isSet = op.op === "set_light";
        allowed(op, ["op", "light_id", isSet ? "patch" : "enabled"], path);
        const patch = isSet ? object(op.patch, `${path}.patch`) : { enabled: boolean(op.enabled, `${path}.enabled`) };
        const keys = Object.keys(patch);
        if (!keys.length) reject(`${path}.patch`, "patch cannot be empty");
        lights.set(light.id, patchLight(light, light.id, patch, isSet ? `${path}.patch` : path));
        edited.set(light.id, new Set([...(edited.get(light.id) ?? []), ...keys]));
    });
    const rows = [...lights.values()];
    return { lights: [...rows.filter((light) => isAnalytic(light.type)), ...rows.filter((light) => !isAnalytic(light.type))], edited };
}
