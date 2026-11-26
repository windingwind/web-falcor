/** Author rectangular emitters in scene units without changing the imported lights. */

import { cross, float3, float4x4, LightType, normalize3, type AnalyticLight, type Scene } from "@web-falcor/falcor";

type Vector3 = readonly [number, number, number];

/** A single-sided Lambertian rectangle facing along normal. Size is full width and height in scene units. */
export interface ItemAreaLight {
    readonly name: string;
    readonly position: Vector3;
    readonly normal: Vector3;
    readonly up: Vector3;
    readonly size: readonly [number, number];
    readonly radiance: Vector3;
}

const kMaxItemLights = 8;
const kItemLights = new WeakMap<Scene, ReadonlySet<AnalyticLight>>();

function vector(value: Vector3, label: string): float3 {
    if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite)) {
        throw new Error(`Area light ${label} must have three finite components.`);
    }
    return new float3(...value);
}

function rectangle(spec: ItemAreaLight): AnalyticLight {
    if (!spec || typeof spec.name !== "string" || !spec.name.trim()) throw new Error("An area light needs a name.");
    const position = vector(spec.position, "position");
    const normal = vector(spec.normal, "normal");
    const up = vector(spec.up, "up");
    const radiance = vector(spec.radiance, "radiance");
    if (Math.min(radiance.x, radiance.y, radiance.z) < 0) throw new Error("Area light radiance cannot be negative.");
    if (!Array.isArray(spec.size) || spec.size.length !== 2 ||
        !spec.size.every((size) => Number.isFinite(size) && size > 0 && size <= 100)) {
        throw new Error("Area light size must be positive and at most 100 scene units.");
    }
    const tangent = cross(up, normal);
    if (Math.hypot(tangent.x, tangent.y, tangent.z) < 1e-6) {
        throw new Error("Area light normal and up must form a nondegenerate frame.");
    }
    const z = normalize3(normal);
    const x = normalize3(tangent);
    const y = cross(z, x);
    const [halfWidth, halfHeight] = [spec.size[0] / 2, spec.size[1] / 2];
    const transform = float4x4.fromRows([
        [x.x * halfWidth, y.x * halfHeight, z.x, position.x],
        [x.y * halfWidth, y.y * halfHeight, z.y, position.y],
        [x.z * halfWidth, y.z * halfHeight, z.z, position.z],
        [0, 0, 0, 1],
    ]);
    return { type: LightType.Rect, name: spec.name, transMat: transform, intensity: radiance, animated: false };
}

/** Replace the item-authored lights atomically. An empty list restores the imported rig. */
export function setItemAreaLights(scene: Scene, specs: readonly ItemAreaLight[]): string[] {
    if (!Array.isArray(specs) || specs.length > kMaxItemLights) {
        throw new Error(`Specify at most ${kMaxItemLights} item area lights.`);
    }
    const previous = kItemLights.get(scene);
    const imported = scene.analyticLights.filter((light) => !previous?.has(light));
    const replacements = specs.map(rectangle);
    const names = new Set(imported.map((light) => light.name));
    for (const light of replacements) {
        if (names.has(light.name)) throw new Error(`Duplicate light name: ${light.name}`);
        names.add(light.name);
    }
    scene.analyticLights.splice(0, scene.analyticLights.length, ...imported, ...replacements);
    kItemLights.set(scene, new Set(replacements));
    scene.updateLights();
    return specs.map((spec) => spec.name);
}
