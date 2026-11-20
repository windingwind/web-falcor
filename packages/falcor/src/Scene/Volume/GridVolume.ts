/**
 * Grid volume host mirroring Scene/Volume/GridVolume.h: per-slot grid
 * *sequences* plus the medium parameters that feed GridVolumeData. A sequence
 * plays back over the scene clock exactly as native does; the frame in effect
 * selects which grid every accessor returns.
 *
 * Placement mirrors native's Animatable base: a volume may carry a world
 * transform (its scene node's matrix, see SceneBuilder.addGridVolume's nodeID)
 * that is applied after each grid's own index -> world map. Without one the
 * volume sits where its grids' maps put it, exactly as before this was added.
 */

import { float4x4, inverse, mulMat, transformPoint } from "../../Utils/Math/Matrix.js";
import { float3 } from "../../Utils/Math/Vector.js";
import type { Grid } from "./Grid.js";

/** An axis-aligned box as min / max corners. */
export interface GridVolumeBounds {
    min: [number, number, number];
    max: [number, number, number];
}

export type GridSlot = "density" | "emission";

export class GridVolume {
    densityScale = 1;
    emissionScale = 1;
    albedo = new float3(1, 1, 1);
    anisotropy = 0;
    emissionTemperature = 0;
    /** Mirrors GridVolume::EmissionMode (Direct = 0, Blackbody = 1; the shaders read only Direct). */
    emissionMode = 0;
    private grids: Partial<Record<GridSlot, Grid[]>> = {};
    private frame = 0;
    private rate = 30;
    private start = 0;
    /** Mirrors mPlaybackEnabled (native defaults to playing). */
    playbackEnabled = true;
    /** Volume -> world transform (native Animatable / GridVolumeData::transform); null = identity. */
    private worldTransform: float4x4 | null = null;

    constructor(readonly name: string) {}

    setGrid(slot: GridSlot, grid: Grid): void {
        this.setGridSequence(slot, [grid]);
    }

    /** Mirrors GridVolume::setGridSequence. */
    setGridSequence(slot: GridSlot, grids: Grid[]): void {
        this.grids[slot] = grids;
        this.frame = Math.min(this.frame, Math.max(this.gridFrameCount - 1, 0));
    }

    getGridSequence(slot: GridSlot): Grid[] {
        return this.grids[slot] ?? [];
    }

    /** Mirrors GridVolume::getGrid: the sequence clamps to its last frame. */
    getGrid(slot: GridSlot): Grid | undefined {
        const sequence = this.grids[slot];
        if (!sequence || sequence.length === 0) return undefined;
        return sequence[Math.min(this.frame, sequence.length - 1)];
    }

    /** Mirrors GridVolume::getGridFrameCount (the longest slot's sequence). */
    get gridFrameCount(): number {
        return Math.max(0, ...Object.values(this.grids).map((g) => g?.length ?? 0));
    }

    get gridFrame(): number {
        return this.frame;
    }

    /** Mirrors GridVolume::setGridFrame. */
    set gridFrame(value: number) {
        this.frame = Math.min(Math.max(Math.trunc(value), 0), Math.max(this.gridFrameCount - 1, 0));
    }

    get frameRate(): number {
        return this.rate;
    }

    /** Mirrors GridVolume::setFrameRate (clamped to [1, 1000]). */
    set frameRate(value: number) {
        this.rate = Math.min(Math.max(value, 1), 1000);
    }

    get startFrame(): number {
        return this.start;
    }

    /** Mirrors GridVolume::setStartFrame. */
    set startFrame(value: number) {
        this.start = this.gridFrameCount > 0 ? Math.min(Math.max(Math.trunc(value), 0), this.gridFrameCount - 1) : 0;
    }

    /**
     * Mirrors GridVolume::updatePlayback.
     *
     * @returns true if the selected frame changed (the scene must rebind grids).
     */
    updatePlayback(currentTime: number): boolean {
        if (!this.playbackEnabled || this.gridFrameCount === 0) return false;
        const index = (this.start + Math.floor(Math.max(0, currentTime) * this.rate)) % this.gridFrameCount;
        if (index === this.frame) return false;
        this.frame = index;
        return true;
    }

    /** The density grid of the frame in effect. */
    get densityGrid(): Grid | undefined {
        return this.getGrid("density");
    }

    /** The emission grid of the frame in effect. */
    get emissionGrid(): Grid | undefined {
        return this.getGrid("emission");
    }

    /**
     * The volume -> world transform applied after each grid's index -> world map (mirrors
     * GridVolume::updateFromAnimation). Null, the default, means identity: the GPU data then holds the grid's
     * own matrices unchanged, bit for bit. The matrix must be invertible.
     */
    get transform(): float4x4 | null {
        return this.worldTransform;
    }

    set transform(value: float4x4 | null) {
        if (value !== null) {
            const finite = Array.from(value.data).every((x) => Number.isFinite(x));
            if (!finite) throw new RangeError(`GridVolume '${this.name}': the transform must be finite`);
            // inverse() throws on a singular matrix: a volume squashed flat has no index space to sample.
            inverse(value);
        }
        this.worldTransform = value === null ? null : value.clone();
    }

    /**
     * Index -> world matrix of the density grid in effect, row-major with translation in column 3
     * (GridVolumeData::transform after Scene::updateGridVolumes), or undefined without a density grid.
     */
    get indexToWorldMatrix(): number[] | undefined {
        const grid = this.densityGrid;
        if (!grid) return undefined;
        if (!this.worldTransform) return grid.indexToWorldMatrix;
        return Array.from(mulMat(this.worldTransform, float4x4.fromRows(rowsOf(grid.indexToWorldMatrix))).data);
    }

    /** World -> index matrix of the density grid in effect (GridVolumeData::invTransform), or undefined. */
    get worldToIndexMatrix(): number[] | undefined {
        const grid = this.densityGrid;
        if (!grid) return undefined;
        if (!this.worldTransform) return grid.worldToIndexMatrix;
        return Array.from(mulMat(float4x4.fromRows(rowsOf(grid.worldToIndexMatrix)), inverse(this.worldTransform)).data);
    }

    /**
     * Mirrors GridVolume::updateBounds: the union of the grids' world bounds, then (with a transform) the
     * axis-aligned box around its eight transformed corners. Null without grids.
     */
    get bounds(): GridVolumeBounds | null {
        const grids = [this.getGrid("density"), this.getGrid("emission")].filter((g) => g !== undefined);
        if (grids.length === 0) return null;
        const min: [number, number, number] = [Infinity, Infinity, Infinity];
        const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
        for (const g of grids) {
            const b = g.worldBounds;
            for (let k = 0; k < 3; k++) {
                min[k] = Math.min(min[k]!, b.min[k]!);
                max[k] = Math.max(max[k]!, b.max[k]!);
            }
        }
        return this.worldTransform ? transformBounds(this.worldTransform, { min, max }) : { min, max };
    }
}

/** The four rows of a row-major 4x4 matrix given as 16 numbers. */
function rowsOf(matrix: readonly number[]): number[][] {
    return [0, 1, 2, 3].map((row) => matrix.slice(row * 4, row * 4 + 4));
}

/** The axis-aligned box around the eight corners of `box` transformed by `matrix` (AABB::transform). */
function transformBounds(matrix: float4x4, box: GridVolumeBounds): GridVolumeBounds {
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let corner = 0; corner < 8; corner++) {
        const x = corner & 1 ? box.max[0] : box.min[0];
        const y = corner & 2 ? box.max[1] : box.min[1];
        const z = corner & 4 ? box.max[2] : box.min[2];
        const p = transformPoint(matrix, new float3(x, y, z));
        const coordinates = [p.x, p.y, p.z];
        for (let k = 0; k < 3; k++) {
            min[k] = Math.min(min[k]!, coordinates[k]!);
            max[k] = Math.max(max[k]!, coordinates[k]!);
        }
    }
    return { min, max };
}
