/**
 * Density / temperature fields for PlaceableVolume: the voxel layout the pass uploads, its validation, the fire
 * emission ramp shared with PlaceableVolume.cs.slang, and the conversion of a scene GridVolume (NanoVDB) into a field.
 *
 * A field is a box of width x height x depth voxels in the volume's local unit cube [0, 1]^3; voxel (x, y, z) covers
 * [x, x + 1) / width etc. and holds a density (extinction per metre at densityScale 1, >= 0) and a normalised
 * temperature in [0, 1] (drives fire emission; ignored by smoke). Arrays are x-fastest: index = x + width (y + height z).
 * The shader interpolates trilinearly between voxel centres and clamps at the faces.
 */

import { NanoVDBAccessor, float4x4, inverse, mulMat, type Grid, type GridVolume } from "@web-falcor/falcor";

/** Largest field edge in voxels; 256^3 RGBA32Float voxels are 256 MiB, the most a pass should hold. */
export const kMaxFieldResolution = 256;

/** A voxel field in the volume's local unit cube; see the file comment for the layout. */
export interface VolumeField {
    readonly width: number;
    readonly height: number;
    readonly depth: number;
    /** Density per voxel, >= 0. */
    readonly density: Float32Array;
    /** Normalised temperature per voxel in [0, 1]; absent = 0 everywhere. */
    readonly temperature?: Float32Array;
}

/** Throws with a clear message unless `field` is a well-formed VolumeField. */
export function validateVolumeField(field: VolumeField): void {
    const dimensions = [field.width, field.height, field.depth];
    if (!dimensions.every((size) => Number.isInteger(size) && size >= 1 && size <= kMaxFieldResolution)) {
        throw new Error(`VolumeField: dimensions must be integers in [1, ${kMaxFieldResolution}], got ${dimensions.join(" x ")}`);
    }
    const voxelCount = field.width * field.height * field.depth;
    if (field.density.length !== voxelCount) {
        throw new Error(`VolumeField: density holds ${field.density.length} values, expected ${voxelCount}`);
    }
    if (!field.density.every((value) => Number.isFinite(value) && value >= 0)) {
        throw new Error("VolumeField: densities must be finite and non-negative");
    }
    if (field.temperature) {
        if (field.temperature.length !== voxelCount) {
            throw new Error(`VolumeField: temperature holds ${field.temperature.length} values, expected ${voxelCount}`);
        }
        if (!field.temperature.every((value) => value >= 0 && value <= 1)) {
            throw new Error("VolumeField: temperatures must lie in [0, 1]");
        }
    }
}

/** The RGBA32Float texels the pass uploads: r = density, g = temperature, b = a = 0. */
export function packVolumeField(field: VolumeField): Float32Array {
    const voxelCount = field.width * field.height * field.depth;
    const texels = new Float32Array(voxelCount * 4);
    for (let voxel = 0; voxel < voxelCount; voxel++) {
        texels[voxel * 4] = field.density[voxel]!;
        texels[voxel * 4 + 1] = field.temperature ? field.temperature[voxel]! : 0;
    }
    return texels;
}

/** One key of the fire emission ramp: a normalised temperature and the emitted radiance per metre there. */
export interface FireRampKey {
    readonly temperature: number;
    readonly color: readonly [number, number, number];
}

/**
 * The fire emission ramp (mirrors kFireRamp in PlaceableVolume.cs.slang): piecewise linear between these keys, then
 * scaled by emissionStrength. Authored, not measured: it follows the colour sequence of a blackbody heating from about
 * 800 K to 2000 K (dark, deep red, orange, yellow, pale yellow-white) with brightness rising steeply with temperature,
 * in the spirit of the Stefan-Boltzmann T^4 law, so cool smoke-laden regions stay dim.
 */
export const kFireRamp: readonly FireRampKey[] = [
    { temperature: 0, color: [0, 0, 0] },
    { temperature: 0.25, color: [0.08, 0.005, 0] },
    { temperature: 0.5, color: [0.6, 0.12, 0.01] },
    { temperature: 0.75, color: [1.6, 0.75, 0.15] },
    { temperature: 1, color: [3, 2.4, 1.4] },
];

/** Emitted radiance per metre at a normalised temperature (before emissionStrength): the ramp, clamped to its ends. */
export function fireEmission(temperature: number): [number, number, number] {
    const t = Math.min(Math.max(temperature, 0), 1);
    for (let key = 1; key < kFireRamp.length; key++) {
        const upper = kFireRamp[key]!;
        if (t > upper.temperature && key < kFireRamp.length - 1) continue;
        const lower = kFireRamp[key - 1]!;
        const weight = (t - lower.temperature) / (upper.temperature - lower.temperature);
        return [0, 1, 2].map((channel) => lower.color[channel]! + (upper.color[channel]! - lower.color[channel]!) * weight) as [
            number,
            number,
            number,
        ];
    }
    return [...kFireRamp[kFireRamp.length - 1]!.color] as [number, number, number];
}

/**
 * The density grid in effect of `volume` as a dense field over its index bounding box (NanoVDB's root bounds, whole
 * 8-voxel leaves). Densities are the grid's values (the volume's densityScale is applied by the pass, not baked in).
 * If the volume has an emission grid, its values times emissionScale, read at the same voxel in the emission grid's own
 * index space and clamped to [0, 1], become the temperature (an authored convention: the fire ramp is driven by a
 * normalised temperature).
 */
export function gridVolumeToField(volume: GridVolume): VolumeField {
    const densityGrid = requireDensityGrid(volume);
    const density = new NanoVDBAccessor(densityGrid.gridBuffer);
    const { min, size } = fieldBox(volume, density);
    const [width, height, depth] = size;
    const densities = new Float32Array(width * height * depth);
    const emissionGrid = volume.emissionGrid;
    const emission = emissionGrid ? new NanoVDBAccessor(emissionGrid.gridBuffer) : null;
    // Density index -> emission index: through the shared local (pre-placement) space of the two grids.
    const densityToEmission = emissionGrid
        ? mulMat(rowMajor(emissionGrid.worldToIndexMatrix), rowMajor(densityGrid.indexToWorldMatrix))
        : null;
    const temperatures = emission ? new Float32Array(width * height * depth) : undefined;
    for (let z = 0; z < depth; z++) {
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const voxel = x + width * (y + height * z);
                const [i, j, k] = [min[0] + x, min[1] + y, min[2] + z];
                densities[voxel] = Math.max(density.getValue(i, j, k), 0);
                if (emission && densityToEmission && temperatures) {
                    const e = transformVoxelCentre(densityToEmission, [i, j, k]);
                    const value = emission.getValue(Math.floor(e[0]), Math.floor(e[1]), Math.floor(e[2])) * volume.emissionScale;
                    temperatures[voxel] = Math.min(Math.max(value, 0), 1);
                }
            }
        }
    }
    return { width, height, depth, density: densities, ...(temperatures ? { temperature: temperatures } : {}) };
}

/**
 * World -> unit-cube matrix of gridVolumeToField's field, from the volume's index -> world map (which includes a node
 * transform, see SceneBuilder.addGridVolume) and the grid's index bounding box.
 */
export function gridVolumeWorldToField(volume: GridVolume): float4x4 {
    const densityGrid = requireDensityGrid(volume);
    const { min, size } = fieldBox(volume, new NanoVDBAccessor(densityGrid.gridBuffer));
    // Unit cube -> index space: scale by the voxel counts, then shift to the bounding box's first voxel.
    const fieldToIndex = float4x4.fromRows([
        [size[0], 0, 0, min[0]],
        [0, size[1], 0, min[1]],
        [0, 0, size[2], min[2]],
        [0, 0, 0, 1],
    ]);
    return inverse(mulMat(rowMajor(volume.indexToWorldMatrix!), fieldToIndex));
}

function requireDensityGrid(volume: GridVolume): Grid {
    const grid = volume.densityGrid;
    if (!grid) throw new Error(`PlaceableVolume: GridVolume '${volume.name}' has no density grid`);
    return grid;
}

/** The index bounding box of a density grid as first voxel and voxel counts, within the field size limit. */
function fieldBox(volume: GridVolume, density: NanoVDBAccessor): { min: [number, number, number]; size: [number, number, number] } {
    const { min, max } = density.indexBBox;
    const size = [0, 1, 2].map((axis) => max[axis]! - min[axis]! + 1) as [number, number, number];
    if (!size.every((extent) => extent >= 1 && extent <= kMaxFieldResolution)) {
        // TODO(large grids): resample larger grids instead of rejecting them.
        throw new Error(
            `PlaceableVolume: GridVolume '${volume.name}' spans ${size.join(" x ")} voxels; at most ${kMaxFieldResolution} per axis`,
        );
    }
    return { min, size };
}

/** A float4x4 from 16 row-major numbers. */
function rowMajor(matrix: readonly number[]): float4x4 {
    return float4x4.fromRows([0, 1, 2, 3].map((row) => matrix.slice(row * 4, row * 4 + 4)));
}

/** The centre of index voxel `voxel` mapped by `matrix`. */
function transformVoxelCentre(matrix: float4x4, voxel: readonly number[]): [number, number, number] {
    const p = voxel.map((coordinate) => coordinate + 0.5);
    return [0, 1, 2].map(
        (row) => matrix.get(row, 0) * p[0]! + matrix.get(row, 1) * p[1]! + matrix.get(row, 2) * p[2]! + matrix.get(row, 3),
    ) as [number, number, number];
}
