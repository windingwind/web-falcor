/**
 * Host side of the PathTracer's grid-volume transport (PathTracedGridVolume.slang): the `useGridVolumes` property,
 * the rule that decides when the kernels trace the medium, and the shader define that switches the code in.
 *
 * Native Falcor's PathTracer ignores GridVolumes. This web addition traces the scene's first grid volume (delta
 * tracking, ratio-tracked shadow rays from volume vertices, Henyey-Greenstein scattering, Direct emission), see
 * docs/path-traced-grid-volumes-design.md. The define is set only when tracing is active, so scenes without grid
 * volumes compile exactly the kernels they did before.
 */

import { Logger, type PropertyValue } from "@web-falcor/falcor";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** Shader define read by the TracePass and GeneratePaths overrides. */
export const kGridVolumeDefine = "USE_GRID_VOLUMES";

/** PathTracer property name of the switch. */
export const kUseGridVolumesProperty = "useGridVolumes";

/** Tracing is on whenever the scene has a grid volume, unless the property turns it off. */
export const kDefaultUseGridVolumes = true;

/** The part of a scene the decision needs: its grid volumes, whether they carry density, and the render setting. */
export interface GridVolumeSceneInfo {
    readonly gridVolumes: readonly { readonly densityGrid: unknown }[];
    /** Scene::useGridVolumes(): RenderSettings.useGridVolumes and at least one grid (as USE_ENV_LIGHT reads useEnvLight). */
    readonly useGridVolumes: boolean;
}

/** Why grid volumes are or are not traced for a scene. */
export enum GridVolumeTracing {
    /** The first grid volume is traced. */
    Active,
    /** The property is off: volumes stay invisible, as in native Falcor. */
    Disabled,
    /** The scene has no grid volume with a density grid, or its render settings turn grid volumes off. */
    NoVolume,
    /** RTXDI assumes a surface at the primary vertex, so volumes are not traced with it. */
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

/** Decides whether the kernels trace the scene's first grid volume. */
export function gridVolumeTracing(scene: GridVolumeSceneInfo, useGridVolumes: boolean, useRTXDI: boolean): GridVolumeTracing {
    const firstVolume = scene.gridVolumes[0];
    const hasDensity = firstVolume !== undefined && firstVolume.densityGrid !== undefined && firstVolume.densityGrid !== null;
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

/** Logs the limits that apply to a scene: RTXDI turning volumes off, and volumes after the first being ignored. */
export function reportGridVolumeLimits(scene: GridVolumeSceneInfo, tracing: GridVolumeTracing): void {
    if (tracing === GridVolumeTracing.IncompatibleWithRTXDI) {
        Logger.warning("PathTracer: grid volumes are not traced while RTXDI is enabled.");
    }
    if (tracing === GridVolumeTracing.Active && scene.gridVolumes.length > 1) {
        Logger.warning(`PathTracer: only the first of ${scene.gridVolumes.length} grid volumes is traced.`);
    }
}
