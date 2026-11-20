/**
 * Read-only query result for Scene's optional animation-pose tracking.
 * Matrices are owned copies of the same node globals used by the existing
 * skinning/camera/light animation paths, not a second animation evaluator.
 */
import type { float4x4 } from "../../Utils/Math/Matrix.js";

/** Snapshot of an evaluated node; previous is absent on the first tracked pose. */
export interface AnimationNodePose {
    readonly world: float4x4;
    readonly previousWorld: float4x4 | null;
    /** Requested scene animation time; loop/hold rules are reflected in world. */
    readonly animationTime: number;
    readonly previousAnimationTime: number | null;
}
