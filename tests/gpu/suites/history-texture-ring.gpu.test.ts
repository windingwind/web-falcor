/** Multi-frame history tests use actual texture writes, wraparound and resets. */
import { ResourceFormat } from "@web-falcor/falcor";
import { HistoryTextureRing, HistoryTracker } from "@web-falcor/render-passes";
import { gpuTest, expectEq } from "../harness/registry.js";
import { read } from "./stylize-helpers.js";

// Two previous frames plus a writer, four float components and one uint ID.
const kWidth = 4;
const kHeight = 3;
const kCapacity = 2;
const kPackedBytes = kWidth * kHeight * (16 + 4) * (kCapacity + 1);

gpuTest("HistoryTextureRing.wrapAndAttachments", async ({ device }) => {
    const context = device.renderContext;
    const tracker = new HistoryTracker();
    const ring = new HistoryTextureRing<number>(device, {
        capacity: kCapacity,
        maxBytes: kPackedBytes,
        channels: { color: ResourceFormat.RGBA32Float, ids: ResourceFormat.R32Uint },
    });
    try {
        for (let index = 0; index < 7; index++) {
            const targets = ring.beginFrame(context, kWidth, kHeight, tracker.begin(null));
            expectEq(targets.history.length, Math.min(index, kCapacity), "bounded committed history");
            for (let age = 0; age < targets.history.length; age++) {
                const snapshot = targets.history[age]!;
                expectEq(snapshot.metadata, index - age - 1, "metadata tracks the correct frame");
                expectEq(snapshot.frameIndex, snapshot.metadata, "frame ordering");
                expectEq(snapshot.textures["color"] === targets.textures["color"], false, "no read/write alias");
                const pixels = await read(device, snapshot.textures["color"]!);
                expectEq(pixels[0], snapshot.metadata + 1, "committed color survives wraparound");
            }
            context.clearTexture(targets.textures["color"]!, [index + 1, 0, 0, 1]);
            context.clearTexture(targets.textures["ids"]!, [index + 10, 0, 0, 0]);
            ring.commit(index);
        }
        expectEq(ring.allocatedBytes, kPackedBytes, "packed allocation accounts for every attachment");
    } finally {
        ring.dispose(context);
    }
    expectEq(ring.allocatedBytes, 0, "explicit disposal releases accounting");
});

gpuTest("HistoryTextureRing.resetResizeAndCancel", async ({ device }) => {
    const context = device.renderContext;
    const tracker = new HistoryTracker();
    const ring = new HistoryTextureRing<number>(device, {
        capacity: 2,
        maxBytes: 4096,
        channels: { color: ResourceFormat.RGBA32Float },
    });
    try {
        let targets = ring.beginFrame(context, 4, 3, tracker.begin(null));
        context.clearTexture(targets.textures["color"]!, [9, 9, 9, 9]);
        ring.cancel();
        targets = ring.beginFrame(context, 4, 3, { frameIndex: 0, reset: false, reason: "" });
        expectEq(targets.history.length, 0, "cancel never publishes a writer");
        expectEq(
            (await read(device, targets.textures["color"]!)).every((value) => value === 0),
            true,
            "retry clears dirty writer",
        );
        context.clearTexture(targets.textures["color"]!, [7, 7, 7, 7]);
        ring.commit(0);
        tracker.reset();
        targets = ring.beginFrame(context, 4, 3, tracker.begin(null));
        expectEq(targets.history.length, 0, "explicit reset discards old frames");
        expectEq(
            (await read(device, targets.textures["color"]!)).every((value) => value === 0),
            true,
            "reset equals a fresh ring",
        );
        ring.commit(1);
        targets = ring.beginFrame(context, 5, 3, tracker.begin(null));
        expectEq(targets.history.length, 0, "resize discards mismatched history");
        expectEq(ring.allocatedBytes, 5 * 3 * 16 * 3, "resize updates the bounded allocation");
        ring.cancel();
    } finally {
        ring.dispose(context);
    }
});

gpuTest("HistoryTextureRing.rejectsUnsafeUse", async ({ device }) => {
    const context = device.renderContext;
    const ring = new HistoryTextureRing<undefined>(device, {
        capacity: 2,
        maxBytes: 192,
        channels: { color: ResourceFormat.RGBA32Float },
    });
    const throws = (action: () => void): boolean => {
        try {
            action();
            return false;
        } catch {
            return true;
        }
    };
    try {
        expectEq(
            throws(() => ring.beginFrame(context, 3, 3, { frameIndex: 0, reset: true, reason: "fresh" })),
            true,
            "reject over-budget allocation",
        );
        expectEq(ring.allocatedBytes, 0, "budget failure allocates nothing");
        ring.beginFrame(context, 2, 2, { frameIndex: 0, reset: true, reason: "fresh" });
        expectEq(
            throws(() => ring.beginFrame(context, 2, 2, { frameIndex: 1, reset: false, reason: "" })),
            true,
            "cannot overwrite unfinished writer",
        );
        ring.commit(undefined);
        expectEq(
            throws(() => ring.beginFrame(context, 2, 2, { frameIndex: 4, reset: false, reason: "" })),
            true,
            "seek must reset history",
        );
        expectEq(
            throws(() => ring.commit(undefined)),
            true,
            "commit requires an active writer",
        );
    } finally {
        ring.dispose(context);
    }
});
