import {
    migrateV1Graph,
    type V1GraphMigrationOptions,
    type V1GraphSpec,
} from "@web-falcor/render-passes";

export type ReplayRecipeVersion = "v1";

/** Applies the named legacy pass-property migrations only to a declared recipe version on the current engine (A227). */
export function readReplayPassProperties<Value>(
    type: string,
    params: Record<string, Value>,
    version: unknown,
    passId = type,
): Record<string, Value | string> {
    if (version === undefined) return params;
    if (version !== "v1") throw new Error(`Unsupported replay recipe version: ${JSON.stringify(version)}.`);

    if (type !== "PathTracer" || params.colorFormat !== "LogLuvHDR") return params;

    console.info(`A227 v1-pathtracer-rgba32f: pass ${JSON.stringify(passId)} maps LogLuvHDR to RGBA32F.`);
    return { ...params, colorFormat: "RGBA32F" };
}

/**
 * Composed replay recipe reader (A227 pass-param migration, then A345 CSM edge migration).
 * Omitted `recipeVersion` is strict pass-through; any version other than `"v1"` throws.
 * Pure with respect to `spec`; never mutates the input passes or edges arrays.
 */
export function readReplayGraph<T extends V1GraphSpec>(spec: T, options?: V1GraphMigrationOptions): T {
    if (spec.recipeVersion === undefined) return spec;
    if (spec.recipeVersion !== "v1") {
        throw new Error(`Unsupported replay recipe version: ${JSON.stringify(spec.recipeVersion)}.`);
    }
    const passes = spec.passes.map((pass) => ({
        ...pass,
        params: readReplayPassProperties(pass.type, pass.params ?? {}, spec.recipeVersion, pass.id),
    }));
    return migrateV1Graph({ ...spec, passes } as T, options).graph;
}
