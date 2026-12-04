/**
 * Validating reader for the properties GBufferRT and VBufferRT share (GBufferBase::parseProperties plus the ray
 * tracing options). A pass reads everything into a `GBufferBaseState`, calls `reader.rejectUnknown()`, and only then
 * assigns its members, so a rejected update leaves the previous state untouched.
 */

import { CullMode, IOSize, type Properties } from "@web-falcor/falcor";
import type { PropertyReader } from "../Utils/PropertyReader.js";

/** GBufferBase::SamplePattern spellings. */
export const kSamplePatterns = ["Center", "DirectX", "Halton", "Stratified"];

/** Upper bounds: generous limits of the (unsigned) native fields, not UI slider ranges. */
const kFixedSizeMax = 16384;
const kSampleCountMax = 65536;

export interface GBufferBaseState {
    outputSize: IOSize;
    fixedOutputSize: [number, number];
    samplePattern: string;
    sampleCount: number;
    useAlphaTest: boolean;
    adjustShadingNormals: boolean;
    forceCullMode: boolean;
    cullMode: CullMode;
    useTraceRayInline: boolean;
    useDOF: boolean;
}

function parseFixedSize(value: unknown): [number, number] {
    const pair = Array.isArray(value) ? value : value && typeof value === "object" ? [(value as { x?: unknown }).x, (value as { y?: unknown }).y] : null;
    const valid = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 1 && v <= kFixedSizeMax;
    if (!pair || pair.length !== 2 || !valid(pair[0]) || !valid(pair[1])) {
        throw new Error(`expected [width, height] or {x, y}, two integers in [1, ${kFixedSizeMax}], got ${JSON.stringify(value)}`);
    }
    return [pair[0], pair[1]];
}

export function parseSamplePattern(value: unknown): string {
    if (typeof value !== "string" || !kSamplePatterns.includes(value)) throw new Error(`expected one of ${kSamplePatterns.join(", ")}, got ${JSON.stringify(value)}`);
    return value;
}

/** Reads the shared properties; `disableAlphaTest` is the legacy inverse of `useAlphaTest` (ignored when `useAlphaTest` is given). */
export function readGBufferBase(reader: PropertyReader, props: Properties, current: GBufferBaseState): GBufferBaseState {
    const outputSize = reader.enumeration("outputSize", current.outputSize, IOSize);
    const fixedOutputSize = reader.structured("fixedOutputSize", current.fixedOutputSize, parseFixedSize);
    const samplePattern = reader.structured("samplePattern", current.samplePattern, parseSamplePattern);
    const sampleCount = reader.roundedInteger("sampleCount", current.sampleCount, 1, kSampleCountMax);
    let useAlphaTest = reader.boolean("useAlphaTest", current.useAlphaTest);
    const disableAlphaTest = reader.boolean("disableAlphaTest", !current.useAlphaTest);
    if (props.has("disableAlphaTest") && !props.has("useAlphaTest")) useAlphaTest = !disableAlphaTest;
    const adjustShadingNormals = reader.boolean("adjustShadingNormals", current.adjustShadingNormals);
    const forceCullMode = reader.boolean("forceCullMode", current.forceCullMode);
    const cullMode = reader.enumeration("cull", current.cullMode, CullMode);
    const useTraceRayInline = reader.boolean("useTraceRayInline", current.useTraceRayInline);
    const useDOF = reader.boolean("useDOF", current.useDOF);
    return { outputSize, fixedOutputSize, samplePattern, sampleCount, useAlphaTest, adjustShadingNormals, forceCullMode, cullMode, useTraceRayInline, useDOF };
}

export type SurfacePolicy = "Include" | "Exclude";

/** D32 raster depth from a producer that excludes both BLEND and transmissive draws. */
export const kOpaqueRasterDepth = "opaque-raster-depth";

/** BLEND surfaces can write the closest hit, or be omitted for a later transparent draw. */
export function readSurfacePolicy(reader: PropertyReader, name: string, current: SurfacePolicy): SurfacePolicy {
    return reader.structured(name, current, (value) => {
        if (value === "Include" || value === "Exclude") return value;
        throw new Error("must be Include or Exclude");
    });
}

export function parseIOSizeStrict(value: unknown): IOSize {
    if (typeof value === "string" && Object.hasOwn(IOSize, value) && typeof IOSize[value as keyof typeof IOSize] === "number") {
        return IOSize[value as keyof typeof IOSize] as IOSize;
    }
    if (typeof value === "number" && Number.isInteger(value) && IOSize[value] !== undefined) {
        return value as IOSize;
    }
    throw new Error(`must be a valid IOSize (Default, Fixed, Full, Half, Quarter, Double), got ${JSON.stringify(value)}`);
}

export function parseFixedOutputSize(value: unknown): [number, number] {
    if (Array.isArray(value) && value.length === 2 && value.every((v) => typeof v === "number" && Number.isFinite(v) && v >= 1)) {
        return [Math.round(value[0] as number), Math.round(value[1] as number)];
    }
    if (
        typeof value === "object" &&
        value !== null &&
        typeof (value as { x?: unknown }).x === "number" &&
        typeof (value as { y?: unknown }).y === "number" &&
        Number.isFinite((value as { x: number }).x) &&
        Number.isFinite((value as { y: number }).y) &&
        (value as { x: number }).x >= 1 &&
        (value as { y: number }).y >= 1
    ) {
        return [Math.round((value as { x: number }).x), Math.round((value as { y: number }).y)];
    }
    throw new Error(`must be [width, height] or { x, y } with positive finite numbers, got ${JSON.stringify(value)}`);
}

export function parseCullModeStrict(value: unknown): CullMode {
    if (typeof value === "string" && Object.hasOwn(CullMode, value) && typeof CullMode[value as keyof typeof CullMode] === "number") {
        return CullMode[value as keyof typeof CullMode] as CullMode;
    }
    if (typeof value === "number" && Number.isInteger(value) && CullMode[value] !== undefined) {
        return value as CullMode;
    }
    throw new Error(`must be one of None, Front, Back, got ${JSON.stringify(value)}`);
}
