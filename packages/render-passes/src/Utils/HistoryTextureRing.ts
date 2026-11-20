/**
 * Bounded multi-frame texture history for temporal filters and feedback graphs.
 * HistoryTracker remains responsible for scene/camera/cut detection. This helper
 * owns texture lifetime and makes a frame visible only after commit(), so a
 * pass cannot accidentally read its current write target as previous history.
 */

import {
    getFormatBytesPerBlock,
    ResourceBindFlags,
    ResourceFormat,
    type Device,
    type RenderContext,
    type Texture,
} from "@web-falcor/falcor";
import type { HistoryFrame } from "./History.js";

/** Texture history configuration. The budget includes the current write slot. */
export interface HistoryTextureRingOptions {
    /** Maximum number of committed previous frames returned by beginFrame(). */
    readonly capacity: number;
    /** Explicit packed texture-byte ceiling, not an estimate of driver overhead. */
    readonly maxBytes: number;
    /** Named attachments, for example color, depth and exact integer IDs. */
    readonly channels: Readonly<Record<string, ResourceFormat>>;
    readonly name?: string;
}

/** A committed frame. Treat metadata as immutable while retained in the ring. */
export interface HistoryTextureSnapshot<Metadata> {
    readonly frameIndex: number;
    readonly textures: Readonly<Record<string, Texture>>;
    readonly metadata: Metadata;
}

/** Targets for this frame plus committed history, newest first. */
export interface HistoryTextureWrite<Metadata> {
    readonly textures: Readonly<Record<string, Texture>>;
    readonly history: readonly HistoryTextureSnapshot<Metadata>[];
}

// These uncompressed formats support storage writes in WebGPU. Excluding depth,
// compressed and narrow float formats avoids a late device-validation failure.
const kHistoryFormats: readonly ResourceFormat[] = [
    ResourceFormat.RGBA32Float,
    ResourceFormat.RGBA16Float,
    ResourceFormat.R32Float,
    ResourceFormat.RGBA32Uint,
    ResourceFormat.R32Uint,
];

/** Explicit begin/commit/cancel ownership over K previous frames and one writer. */
export class HistoryTextureRing<Metadata = undefined> {
    private readonly mCapacity: number;
    private readonly mMaxBytes: number;
    private readonly mChannels: readonly (readonly [string, ResourceFormat])[];
    private readonly mName: string;
    private mSlots: Readonly<Record<string, Texture>>[] = [];
    private mHistory: HistoryTextureSnapshot<Metadata>[] = [];
    private mWidth = 0;
    private mHeight = 0;
    private mNextSlot = 0;
    private mPendingFrame: number | null = null;
    private mLastCommittedFrame: number | null = null;
    private mAllocatedBytes = 0;

    constructor(
        private readonly mDevice: Device,
        options: HistoryTextureRingOptions,
    ) {
        validatePositiveInteger(options.capacity, "capacity");
        validatePositiveInteger(options.maxBytes, "maxBytes");
        const channels = Object.entries(options.channels);
        if (channels.length === 0) throw new Error("HistoryTextureRing requires at least one channel");
        for (const [name, format] of channels) {
            if (name.length === 0) throw new Error("HistoryTextureRing channel names must not be empty");
            if (!kHistoryFormats.includes(format)) {
                throw new Error(`HistoryTextureRing channel '${name}' uses an unsupported storage format`);
            }
        }
        this.mCapacity = options.capacity;
        this.mMaxBytes = options.maxBytes;
        this.mChannels = channels;
        this.mName = options.name ?? "HistoryTextureRing";
    }

    /** Current packed allocation. Zero before first use and after dispose(). */
    get allocatedBytes(): number {
        return this.mAllocatedBytes;
    }

    /**
     * Prepare one frame. Supply HistoryTracker.begin()'s result exactly once per
     * execute. Resize/reset invalidates all snapshots. A seek without reset is
     * rejected rather than silently reading history from the wrong time.
     */
    beginFrame(ctx: RenderContext, width: number, height: number, frame: HistoryFrame): HistoryTextureWrite<Metadata> {
        if (this.mPendingFrame !== null) throw new Error("HistoryTextureRing must commit or cancel before beginFrame");
        validatePositiveInteger(width, "width");
        validatePositiveInteger(height, "height");
        if (!Number.isSafeInteger(frame.frameIndex) || frame.frameIndex < 0) {
            throw new Error("HistoryTextureRing frameIndex must be a nonnegative safe integer");
        }
        const resized = width !== this.mWidth || height !== this.mHeight;
        if (!frame.reset && !resized && this.mLastCommittedFrame !== null && frame.frameIndex !== this.mLastCommittedFrame + 1) {
            throw new Error("HistoryTextureRing nonconsecutive frame requires a history reset");
        }
        if (resized) this.allocate(ctx, width, height);
        if (resized || frame.reset) {
            for (const slot of this.mSlots) this.clearSlot(ctx, slot);
            this.mHistory = [];
            this.mNextSlot = 0;
            this.mLastCommittedFrame = null;
        } else {
            // Clearing a recycled writer makes partially written attachments
            // deterministic instead of exposing the contents of an older frame.
            this.clearSlot(ctx, this.mSlots[this.mNextSlot]!);
        }
        this.mPendingFrame = frame.frameIndex;
        return Object.freeze({
            textures: this.mSlots[this.mNextSlot]!,
            history: Object.freeze([...this.mHistory]),
        });
    }

    /** Publish a completed writer. Own/copy mutable metadata before passing it. */
    commit(metadata: Metadata): void {
        if (this.mPendingFrame === null) throw new Error("HistoryTextureRing commit requires beginFrame");
        this.mHistory.unshift(
            Object.freeze({
                frameIndex: this.mPendingFrame,
                textures: this.mSlots[this.mNextSlot]!,
                metadata,
            }),
        );
        this.mHistory.length = Math.min(this.mHistory.length, this.mCapacity);
        this.mLastCommittedFrame = this.mPendingFrame;
        this.mPendingFrame = null;
        this.mNextSlot = (this.mNextSlot + 1) % this.mSlots.length;
    }

    /** Discard an unfinished writer; committed history and slot order survive. */
    cancel(): void {
        this.mPendingFrame = null;
    }

    /** Release owned textures; the same object may be reused for a fresh shot. */
    dispose(ctx: RenderContext): void {
        // A recorded command may still reference a slot. Submit it before
        // destroying that resource; already submitted GPU work keeps its lifetime.
        if (this.mSlots.length > 0) ctx.submit();
        for (const slot of this.mSlots) {
            for (const texture of Object.values(slot)) texture.destroy();
        }
        this.mSlots = [];
        this.mHistory = [];
        this.mWidth = 0;
        this.mHeight = 0;
        this.mNextSlot = 0;
        this.mPendingFrame = null;
        this.mLastCommittedFrame = null;
        this.mAllocatedBytes = 0;
    }

    /** Validate the entire budget before discarding a previous allocation. */
    private allocate(ctx: RenderContext, width: number, height: number): void {
        const bytesPerPixel = this.mChannels.reduce((sum, [, format]) => sum + getFormatBytesPerBlock(format), 0);
        const bytes = width * height * bytesPerPixel * (this.mCapacity + 1);
        if (!Number.isSafeInteger(bytes) || bytes > this.mMaxBytes) {
            throw new Error(`HistoryTextureRing requires ${bytes} packed bytes, exceeding maxBytes ${this.mMaxBytes}`);
        }
        // Release first so resize never transiently holds two full ring budgets.
        this.dispose(ctx);
        const flags = ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess | ResourceBindFlags.RenderTarget;
        const created: Texture[] = [];
        try {
            for (let index = 0; index <= this.mCapacity; index++) {
                const slot: Record<string, Texture> = Object.create(null) as Record<string, Texture>;
                for (const [name, format] of this.mChannels) {
                    const texture = this.mDevice.createTexture2D(width, height, format, 1, 1, undefined, flags);
                    texture.name = `${this.mName}::${index}::${name}`;
                    slot[name] = texture;
                    created.push(texture);
                }
                this.mSlots.push(Object.freeze(slot));
            }
        } catch (error) {
            for (const texture of created) texture.destroy();
            this.mSlots = [];
            throw error;
        }
        this.mWidth = width;
        this.mHeight = height;
        this.mAllocatedBytes = bytes;
    }

    /** Clear unused pixels; validity comes from committed snapshots, not color. */
    private clearSlot(ctx: RenderContext, slot: Readonly<Record<string, Texture>>): void {
        for (const texture of Object.values(slot)) ctx.clearTexture(texture, [0, 0, 0, 0]);
    }
}

/** Avoid fractional dimensions, inexact byte budgets and impossible capacities. */
function validatePositiveInteger(value: number, field: string): void {
    if (!Number.isSafeInteger(value) || value <= 0) {
        throw new Error(`HistoryTextureRing ${field} must be a positive safe integer`);
    }
}
