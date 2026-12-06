/**
 * Host side of the visibility service (Visibility.slangh): picks VIS_MODE and binds the shadow-map data, so any compute
 * pass can query light visibility at arbitrary world positions.
 *
 * Usage in a pass:
 *   reflect():  VisibilityService.addInputs(r)                         // optional "shadowMap" input (CascadedShadowMap.shadowMap)
 *   execute():  const vis = VisibilityService.resolve(mode, renderData, scene, lightIndex);
 *               defines.addAll(vis.defines)  ->  create the ComputePass  ->  vis.bind(rootVar, params)
 *   shader:     #include "RenderPasses/RasterLighting/Visibility.slangh"  ...  visibility(posW, faceN, L, dist)
 * Modes: "None", "ShadowMap" (needs the CascadedShadowMap output and its per-frame data; falls back to "None" without them,
 * like DeferredLighting), "RayTraced" (software BVH, needs a scene).
 */

import { FieldFlags, ResourceBindFlags, type RenderData, type RenderPassReflection, type Scene, type ShaderVar } from "@web-falcor/falcor";
import { getCascadedShadowMapSourceInfo, kCascadeDataBytes, kCascadeDataField } from "./CascadedShadowMap.js";

export const kVisibilityModes = ["None", "ShadowMap", "RayTraced"] as const;
export type VisibilityMode = (typeof kVisibilityModes)[number];

export interface VisibilityParams {
    /** Constant shadow depth bias in world units (DeferredLighting default 0.002). */
    depthBias: number;
    /** Normal offset in shadow texels (DeferredLighting default 1.5). */
    normalBias: number;
    /** PCF kernel radius in texels (DeferredLighting default 1). */
    pcfRadius: number;
}

export const kDefaultVisibilityParams: VisibilityParams = { depthBias: 0.002, normalBias: 1.5, pcfRadius: 1 };

export interface ResolvedVisibility {
    /** The mode actually used (ShadowMap without a shadow map resolves to None). */
    mode: VisibilityMode;
    /** VIS_MODE define (0/1/2). */
    defines: Record<string, number>;
    /** The analytic light the visibility belongs to: the shadow-map light, else `lightIndex` (default: first directional). */
    lightIndex: number;
    /** Binds VisibilityCB / gVisShadowMap (ShadowMap mode; no-op otherwise). */
    bind(root: ShaderVar, params?: Partial<VisibilityParams>): void;
}

export class VisibilityService {
    /** Adds the optional shadow-map and cascadeData inputs (connect CascadedShadowMap.{shadowMap,cascadeData}). */
    static addInputs(r: RenderPassReflection, name = "shadowMap", cascadeName = kCascadeDataField): void {
        r.addInput(name, "CascadedShadowMap.shadowMap (ShadowMap visibility)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput(cascadeName, "CascadedShadowMap.cascadeData (320 B structured buffer)")
            .rawBuffer(kCascadeDataBytes)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
    }

    static parseMode(pass: string, v: string): VisibilityMode {
        if (!(kVisibilityModes as readonly string[]).includes(v)) throw new Error(`${pass}: unknown visibility mode '${v}' (${kVisibilityModes.join(", ")})`);
        return v as VisibilityMode;
    }

    static resolve(mode: VisibilityMode, renderData: RenderData, scene: Scene | null, lightIndex = -1, inputName = "shadowMap", cascadeName = kCascadeDataField): ResolvedVisibility {
        const cascadeBuf = renderData.getBuffer(cascadeName);
        const shadowMap = renderData.getTexture(inputName);
        const lights = scene?.activeLights ?? [];
        const firstDirectional = lights.findIndex((l) => l.type === 1);
        const hasValidCsm = !!shadowMap && !!cascadeBuf && cascadeBuf.size >= kCascadeDataBytes && !!scene;
        const used: VisibilityMode = mode === "ShadowMap" ? (hasValidCsm ? "ShadowMap" : "None") : mode === "RayTraced" && !scene ? "None" : mode;
        const csmInfo = used === "ShadowMap" ? getCascadedShadowMapSourceInfo(renderData, cascadeBuf!) : undefined;
        const light =
            used === "ShadowMap" && csmInfo?.active && csmInfo.lightIndex >= 0
                ? csmInfo.lightIndex
                : lightIndex >= 0
                    ? lightIndex
                    : firstDirectional;
        return {
            mode: used,
            defines: {
                VIS_MODE: used === "ShadowMap" ? 1 : used === "RayTraced" ? 2 : 0,
                ...(used === "ShadowMap" && { USE_CSM_BUFFER: 1 }),
            },
            lightIndex: light,
            bind(root: ShaderVar, params: Partial<VisibilityParams> = {}): void {
                if (used !== "ShadowMap") return;
                const p = { ...kDefaultVisibilityParams, ...params };
                const cam = scene!.camera;
                const pos = cam.getPosition(), tgt = cam.getTarget();
                const fwd = [tgt.x - pos.x, tgt.y - pos.y, tgt.z - pos.z];
                const len = Math.hypot(fwd[0]!, fwd[1]!, fwd[2]!);
                const cb = root["VisibilityCB"]!;
                root["gVisCascadeData"] = cascadeBuf!;
                cb["gVisPcfRadius"] = p.pcfRadius;
                cb["gVisDepthBias"] = p.depthBias;
                cb["gVisCamForward"] = fwd.map((x) => x / len);
                cb["gVisNormalBias"] = p.normalBias;
                root["gVisShadowMap"] = shadowMap!;
            },
        };
    }
}
