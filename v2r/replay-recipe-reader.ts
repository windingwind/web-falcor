export type ReplayRecipeVersion = "v1";

/** Applies the named legacy migrations only to a declared recipe version on the current engine. */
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
