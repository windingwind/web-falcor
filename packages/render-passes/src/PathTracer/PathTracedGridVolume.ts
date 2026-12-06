/**
 * Host side of the PathTracer's participating-media transport (PathTracedGridVolume.slang):
 *  - `useGridVolumes`: traces all density-bearing GridVolumes in the scene (multi-volume majorant delta/ratio tracking,
 *    compatible with RTXDI).
 *  - Height fog (`fogDensity`, `fogHeightFalloff`, `fogHeightBase`, `fogUpAxis`, `fogAlbedo`, `fogAnisotropy`,
 *    `fogMaxDistance`): exponential/homogeneous height fog sharing parameters with FroxelFog, tracked analytically via
 *    pbrt-v4 inverse-CDF / competing Poisson process with GridVolumes (and compatible with RTXDI).
 *
 * Defines (`USE_GRID_VOLUMES`, `USE_HEIGHT_FOG`) are set only when active, so media-free scenes compile unchanged.
 */

import { RuntimeError, type PropertyValue } from "@web-falcor/falcor";
import type { PropertyReader, Vector3 } from "../Utils/PropertyReader.js";

/** Maximum number of GridVolumes tracked per scene (matches kMaxPathGridVolumes in PathTracedGridVolume.slang). */
export const kMaxPathGridVolumes = 8;

/** Shader define for multi-GridVolume transport. */
export const kGridVolumeDefine = "USE_GRID_VOLUMES";

/** Shader define for analytical height-fog transport. */
export const kHeightFogDefine = "USE_HEIGHT_FOG";

/** PathTracer property name of the grid-volume switch. */
export const kUseGridVolumesProperty = "useGridVolumes";

/** Tracing is on whenever the scene has a density-bearing grid volume, unless the property turns it off. */
export const kDefaultUseGridVolumes = true;

/** Height-fog parameters shared with FroxelFog (default density = 0 disables height fog). */
export interface PathHeightFogSettings {
    readonly density: number;
    readonly heightFalloff: number;
    readonly heightBase: number;
    readonly upAxis: Vector3;
    readonly albedo: Vector3;
    readonly anisotropy: number;
    readonly maxDistance: number;
}

export const kDefaultPathHeightFog: PathHeightFogSettings = Object.freeze({
    density: 0,
    heightFalloff: 0,
    heightBase: 0,
    upAxis: [0, 1, 0] as Vector3,
    albedo: [1, 1, 1] as Vector3,
    anisotropy: 0.3,
    maxDistance: 100,
});

/** The part of a scene the decision needs: its grid volumes, whether they carry density, and the render setting. */
export interface GridVolumeSceneInfo {
    readonly gridVolumes: readonly { readonly densityGrid: unknown }[];
    /** Scene::useGridVolumes(): RenderSettings.useGridVolumes and at least one grid (as USE_ENV_LIGHT reads useEnvLight). */
    readonly useGridVolumes: boolean;
}

/** Why grid volumes are or are not traced for a scene. */
export enum GridVolumeTracing {
    /** All density-bearing grid volumes in the scene are traced. */
    Active,
    /** The property is off: volumes stay invisible, as in native Falcor. */
    Disabled,
    /** The scene has no grid volume with a density grid, or its render settings turn grid volumes off. */
    NoVolume,
    /** GridVolumes + RTXDI exceeds WebGPU's 16 storage-buffer-per-stage limit; refused before pipeline creation. */
    IncompatibleWithRTXDI,
}

/** Reads `useGridVolumes` from a property update (absent keeps `current`; a non-boolean throws). */
export function readUseGridVolumes(reader: PropertyReader, current: boolean): boolean {
    return reader.boolean(kUseGridVolumesProperty, current);
}

/**
 * The `useGridVolumes` entry of getProperties: written only when it differs from the default, so default PathTracer
 * configurations serialize exactly as native's.
 */
export function useGridVolumesProperties(useGridVolumes: boolean): Record<string, PropertyValue> {
    return useGridVolumes === kDefaultUseGridVolumes ? {} : { [kUseGridVolumesProperty]: useGridVolumes };
}

function parseColorOrScalar(value: unknown, min: number, max: number): Vector3 {
    if (typeof value === "number" && Number.isFinite(value) && value >= min && value <= max) return [value, value, value];
    if (
        Array.isArray(value) &&
        value.length === 3 &&
        value.every((c) => typeof c === "number" && Number.isFinite(c) && c >= min && c <= max)
    ) {
        return [value[0] as number, value[1] as number, value[2] as number];
    }
    throw new Error(`expected a finite number or [r, g, b] in [${min}, ${max}], got ${JSON.stringify(value)}`);
}

function parseNonZeroVec3(value: unknown): Vector3 {
    if (
        !Array.isArray(value) ||
        value.length !== 3 ||
        !value.every((c) => typeof c === "number" && Number.isFinite(c))
    ) {
        throw new Error(`expected [x, y, z] finite numbers, got ${JSON.stringify(value)}`);
    }
    const len = Math.hypot(value[0] as number, value[1] as number, value[2] as number);
    if (!(len > 0)) throw new Error("expected a non-zero vector");
    return [value[0] as number, value[1] as number, value[2] as number];
}

/** Reads height-fog properties from a PathTracer property update (validated atomically via PropertyReader). */
export function readPathHeightFog(reader: PropertyReader, current: PathHeightFogSettings): PathHeightFogSettings {
    const density = reader.number("fogDensity", current.density, 0, Number.MAX_SAFE_INTEGER);
    const heightFalloff = reader.number("fogHeightFalloff", current.heightFalloff, 0, Number.MAX_SAFE_INTEGER);
    const heightBase = reader.number("fogHeightBase", current.heightBase, -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER);
    const upAxis = reader.structured("fogUpAxis", current.upAxis, parseNonZeroVec3);
    const albedo = reader.structured("fogAlbedo", current.albedo, (v) => parseColorOrScalar(v, 0, 1));
    const anisotropy = reader.number("fogAnisotropy", current.anisotropy, -0.99, 0.99);
    const maxDistance = reader.number("fogMaxDistance", current.maxDistance, 1e-4, Number.MAX_SAFE_INTEGER);
    return { density, heightFalloff, heightBase, upAxis, albedo, anisotropy, maxDistance };
}

function vec3Equal(a: Vector3, b: Vector3): boolean {
    return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

/** Serializes only non-default height-fog keys so default PathTracer getProperties() stays identical to native. */
export function pathHeightFogProperties(fog: PathHeightFogSettings): Record<string, PropertyValue> {
    const out: Record<string, PropertyValue> = {};
    if (fog.density !== kDefaultPathHeightFog.density) out["fogDensity"] = fog.density;
    if (fog.heightFalloff !== kDefaultPathHeightFog.heightFalloff) out["fogHeightFalloff"] = fog.heightFalloff;
    if (fog.heightBase !== kDefaultPathHeightFog.heightBase) out["fogHeightBase"] = fog.heightBase;
    if (!vec3Equal(fog.upAxis, kDefaultPathHeightFog.upAxis)) out["fogUpAxis"] = [...fog.upAxis];
    if (!vec3Equal(fog.albedo, kDefaultPathHeightFog.albedo)) out["fogAlbedo"] = [...fog.albedo];
    if (fog.anisotropy !== kDefaultPathHeightFog.anisotropy) out["fogAnisotropy"] = fog.anisotropy;
    if (fog.maxDistance !== kDefaultPathHeightFog.maxDistance) out["fogMaxDistance"] = fog.maxDistance;
    return out;
}

/** Shader define for height fog: present only when fogDensity > 0. */
export function heightFogDefines(fog: PathHeightFogSettings): Record<string, number> {
    return fog.density > 0 ? { [kHeightFogDefine]: 1 } : {};
}

/** Decides whether the kernels trace the scene's grid volumes. */
export function gridVolumeTracing(scene: GridVolumeSceneInfo, useGridVolumes: boolean, useRTXDI = false): GridVolumeTracing {
    const hasDensity = scene.gridVolumes.some((v) => v.densityGrid !== undefined && v.densityGrid !== null);
    if (!scene.useGridVolumes || !hasDensity) {
        return GridVolumeTracing.NoVolume;
    }
    if (!useGridVolumes) return GridVolumeTracing.Disabled;
    if (useRTXDI) return GridVolumeTracing.IncompatibleWithRTXDI;
    return GridVolumeTracing.Active;
}

/** Shader defines for a tracing decision: the define only when tracing is active, nothing otherwise. */
export function gridVolumeDefines(tracing: GridVolumeTracing): Record<string, number> {
    return tracing === GridVolumeTracing.Active ? { [kGridVolumeDefine]: 1 } : {};
}

/**
 * Validates GridVolume configuration before pipeline creation (R6 fail-closed):
 *  - Refuses GridVolumes + RTXDI explicitly (exceeds WebGPU maxStorageBuffersPerShaderStage = 16).
 *  - Refuses scenes exceeding kMaxPathGridVolumes (8) rather than silently clamping in the shader.
 */
export function reportGridVolumeLimits(scene: GridVolumeSceneInfo, tracing: GridVolumeTracing): void {
    if (tracing === GridVolumeTracing.IncompatibleWithRTXDI) {
        throw new RuntimeError(
            "PathTracer: useRTXDI cannot be combined with active GridVolumes (exceeds WebGPU maxStorageBuffersPerShaderStage=16); disable useGridVolumes or useRTXDI, or use height fog (fogDensity) with RTXDI.",
        );
    }
    if (tracing === GridVolumeTracing.Active && scene.gridVolumes.length > kMaxPathGridVolumes) {
        throw new RuntimeError(
            `PathTracer: scene has ${scene.gridVolumes.length} GridVolumes, exceeding kMaxPathGridVolumes (${kMaxPathGridVolumes}); reduce GridVolumes or set useGridVolumes=false.`,
        );
    }
}
