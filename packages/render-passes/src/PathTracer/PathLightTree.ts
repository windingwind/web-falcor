import {
    LightType, RuntimeError, add3, dot3, float3, inverse, length3, max3, min3, mul3, normalize3,
    sub3, transformPoint, transformVector, transpose, type AnalyticLight,
} from "@web-falcor/falcor";

// ByteAddressBuffer ABI shared with PathLightDistribution.slang.
export const kPathLightDistributionVersion = 1;
export const kPathLightHeaderBytes = 48;
export const kPathLightRowBytes = 16;
export const kPathLightNodeBytes = 64;
export const kPathLightNoIndex = 0xffffffff;
export const kPathLightUnboundedIndex = 0x80000000;
export const kPathLightMaxDepth = 20;

export function pathLightTreeOffset(capacity: number): number {
    return kPathLightHeaderBytes + kPathLightRowBytes * capacity;
}

export function pathLightBufferSize(capacity: number): number {
    const bytes = pathLightTreeOffset(capacity) + kPathLightNodeBytes * Math.max(0, 2 * capacity - 1);
    if (!Number.isSafeInteger(capacity) || capacity < 0 || bytes > 0xffffffff ||
        capacity > 2 ** kPathLightMaxDepth) {
        throw new RuntimeError("PathLightSampler: light count exceeds the distribution ABI limits");
    }
    return bytes;
}

interface LightBounds {
    lower: float3;
    upper: float3;
    axis: float3;
    halfAngle: number;
    power: number;
}

export interface PathLightEntry {
    index: number;
    power: number;
}

const kZ = new float3(0, 0, 1);

function boundedEmitter(light: AnalyticLight, power: number): LightBounds {
    if (light.type === LightType.Point) {
        const center = light.posW ?? new float3(0, 0, 0);
        const axis = normalize3(light.dirW ?? new float3(0, -1, 0));
        return {
            lower: center, upper: center, axis, power,
            halfAngle: length3(axis) > 0 ? Math.max(0, Math.min(Math.PI, light.openingAngle ?? Math.PI)) : Math.PI,
        };
    }

    const matrix = light.transMat;
    const center = matrix ? transformPoint(matrix, new float3(0, 0, 0)) : new float3(0, 0, 0);
    const x = matrix ? transformVector(matrix, new float3(1, 0, 0)) : new float3(1, 0, 0);
    const y = matrix ? transformVector(matrix, new float3(0, 1, 0)) : new float3(0, 1, 0);
    const isSphere = light.type === LightType.Sphere;
    const z = isSphere ? (matrix ? transformVector(matrix, kZ) : kZ) : new float3(0, 0, 0);
    const extent = light.type === LightType.Rect
        ? new float3(Math.abs(x.x) + Math.abs(y.x), Math.abs(x.y) + Math.abs(y.y), Math.abs(x.z) + Math.abs(y.z))
        : new float3(Math.hypot(x.x, y.x, z.x), Math.hypot(x.y, y.y, z.y), Math.hypot(x.z, y.z, z.z));
    const axis = !isSphere && matrix ? normalize3(transformVector(inverse(transpose(matrix)), kZ)) : kZ;
    return {
        lower: sub3(center, extent), upper: add3(center, extent), axis, power,
        halfAngle: isSphere || length3(axis) === 0 ? Math.PI : Math.PI / 2,
    };
}

function merge(a: LightBounds, b: LightBounds): LightBounds {
    // A conservative cone around the stronger child's axis. Full cones are rotation invariant.
    const [main, other] = a.power >= b.power ? [a, b] : [b, a];
    const separation = Math.acos(Math.max(-1, Math.min(1, dot3(main.axis, other.axis))));
    return {
        lower: min3(a.lower, b.lower), upper: max3(a.upper, b.upper),
        axis: main.axis, halfAngle: Math.min(Math.PI, Math.max(main.halfAngle, separation + other.halfAngle)),
        power: a.power + b.power,
    };
}

export function writePathLightTree(
    view: DataView, capacity: number, entries: readonly PathLightEntry[], lights: readonly AnalyticLight[],
): { unbounded: PathLightEntry[]; nodeCount: number; unboundedProbability: number } {
    const bounded: { index: number; bounds: LightBounds }[] = [];
    const unbounded: PathLightEntry[] = [];
    const maxPower = entries.at(-1)?.power ?? 1; // Entries are sorted in ascending power order.
    let boundedPower = 0;
    let unboundedPower = 0;
    for (const { index, power } of entries) {
        const light = lights[index]!;
        const relativePower = Math.max(power / maxPower, 2 ** -24);
        if (light.type === LightType.Directional || light.type === LightType.Distant) {
            unbounded.push({ index, power: relativePower });
            unboundedPower += relativePower;
        } else {
            bounded.push({ index, bounds: boundedEmitter(light, relativePower) });
            boundedPower += relativePower;
        }
    }

    let nodeCount = 0;
    const offset = pathLightTreeOffset(capacity);
    function build(items: typeof bounded, parent: number, depth: number): { index: number; bounds: LightBounds } {
        if (depth > kPathLightMaxDepth) throw new RuntimeError("PathLightSampler: light tree exceeds its maximum depth");
        const index = nodeCount++;
        let bounds = items[0]!.bounds;
        let left = kPathLightNoIndex;
        let right = kPathLightNoIndex;
        let lightIndex = kPathLightNoIndex;
        if (items.length === 1) {
            lightIndex = items[0]!.index;
            view.setUint32(kPathLightHeaderBytes + lightIndex * kPathLightRowBytes + 12, index, true);
        } else {
            let lower = bounds.lower;
            let upper = bounds.upper;
            for (const item of items) {
                lower = min3(lower, item.bounds.lower);
                upper = max3(upper, item.bounds.upper);
            }
            const extent = sub3(upper, lower);
            const axis = extent.x >= extent.y && extent.x >= extent.z ? "x" : extent.y >= extent.z ? "y" : "z";
            items.sort((a, b) => (a.bounds.lower[axis] + a.bounds.upper[axis]) -
                (b.bounds.lower[axis] + b.bounds.upper[axis]) || a.index - b.index);
            const mid = Math.floor(items.length / 2);
            const a = build(items.slice(0, mid), index, depth + 1);
            const b = build(items.slice(mid), index, depth + 1);
            left = a.index;
            right = b.index;
            bounds = merge(a.bounds, b.bounds);
        }

        const center = mul3(add3(bounds.lower, bounds.upper), 0.5);
        const roundedCenter = new float3(Math.fround(center.x), Math.fround(center.y), Math.fround(center.z));
        const radius = (length3(sub3(bounds.upper, center)) + length3(sub3(center, roundedCenter))) * (1 + 2 ** -20);
        const values = [roundedCenter.x, roundedCenter.y, roundedCenter.z, radius,
            bounds.axis.x, bounds.axis.y, bounds.axis.z, Math.cos(bounds.halfAngle), bounds.power];
        if (values.some(value => !Number.isFinite(Math.fround(value)))) {
            throw new RuntimeError("PathLightSampler: non-finite analytic light tree bounds");
        }
        const row = offset + index * kPathLightNodeBytes;
        values.forEach((value, i) => view.setFloat32(row + 4 * i, value, true));
        view.setUint32(row + 36, left, true);
        view.setUint32(row + 40, right, true);
        view.setUint32(row + 44, parent, true);
        view.setUint32(row + 48, lightIndex, true);
        return { index, bounds };
    }
    if (bounded.length > 0) build(bounded, kPathLightNoIndex, 0);

    const fraction = unboundedPower === 0 ? 0 : unboundedPower / (boundedPower + unboundedPower);
    // Keep both groups sampleable at extreme power ratios.
    const unboundedProbability = boundedPower > 0 && unboundedPower > 0
        ? Math.max(1 / 32, Math.min(31 / 32, fraction)) : fraction;
    return { unbounded, nodeCount, unboundedProbability };
}
