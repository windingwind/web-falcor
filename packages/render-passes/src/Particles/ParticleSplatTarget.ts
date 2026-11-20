/**
 * ParticleSplatTarget: the per-pixel accumulators behind ParticleSplatTarget.slangh, owned by an emitter-driven particle
 * pass. The shader side documents the layer contract (colour + depth for DepthComposite, 16.16 fixed-point atomics).
 */

import { Buffer, MemoryType, ResourceBindFlags, type Device, type ShaderVar } from "@web-falcor/falcor";

// Bytes per pixel: four uint32 accumulator channels (r, g, b, coverage) and one uint32 depth.
const kAccumulatorBytesPerPixel = 16;
const kDepthBytesPerPixel = 4;
const kStorageFlags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess;

/** Fixed-point scale of the accumulators; mirrors kFixedPointScale in ParticleSplatTarget.slangh. */
export const kSplatFixedPointScale = 65536;
/** Layer depth where nothing is drawn (largest float32); mirrors kNoParticleDepth in ParticleView.slang. */
export const kNoParticleDepth = 3.402823466e38;

/** Frame-sized accumulators of a particle layer. */
export class ParticleSplatTarget {
    private mAccumulators: Buffer | null = null;
    private mDepthBits: Buffer | null = null;

    constructor(
        private readonly mDevice: Device,
        private readonly mOwnerName: string,
    ) {}

    /** (Re)allocates the accumulators for a width x height frame; kept while the size stays. */
    prepare(width: number, height: number): void {
        const pixels = width * height;
        if (this.mAccumulators && this.mAccumulators.size === pixels * kAccumulatorBytesPerPixel) return;
        this.mAccumulators = this.createBuffer(pixels * kAccumulatorBytesPerPixel, "accumulators");
        this.mDepthBits = this.createBuffer(pixels * kDepthBytesPerPixel, "depthBits");
    }

    /** Binds the accumulators to a kernel that includes ParticleSplatTarget.slangh. */
    bind(root: ShaderVar): void {
        root["gAccumulators"] = this.mAccumulators!;
        root["gDepthBits"] = this.mDepthBits!;
    }

    private createBuffer(size: number, name: string): Buffer {
        return new Buffer(this.mDevice, {
            size,
            structSize: 4,
            bindFlags: kStorageFlags,
            memoryType: MemoryType.DeviceLocal,
            name: `${this.mOwnerName}::${name}`,
        });
    }
}
