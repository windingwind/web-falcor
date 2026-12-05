/**
 * A221: every registered render pass rejects unknown property keys (R3). `kLenientUntilSwept` is the shrinking list of passes
 * that still ignore them; it only ever loses names (a pass that already rejects must not be listed, so a swept pass
 * cannot silently regress back onto the list). Passes that need a real device to construct are checked statically:
 * their source must call PropertyReader.rejectUnknown().
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { Properties, createPass, getRegisteredRenderPasses, type Device } from "@web-falcor/falcor";
import "../src/index.js";

const kStubDevice = { createSampler: () => ({}) } as unknown as Device;
const srcRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src");

/** Passes whose constructor cannot run on the stub device; they are verified by their source (see the second test). */
const kNeedsDevice = new Set(["FLIPPass", "SDFEditor", "SideBySidePass", "SimplePostFX", "SplitScreenPass"]);

/** Passes known to still ignore unknown properties. A221 empties this list batch by batch. */
const kLenientUntilSwept = new Set<string>([
    "FLIPPass",
    "SDFEditor",
    "SideBySidePass",
    "SimplePostFX",
    "SplitScreenPass",
    "AccumulatePass",
    "BSDFOptimizer",
    "BSDFViewer",
    "BlitPass",
    "CRT",
    "Clouds2D",
    "ColorMapPass",
    "Composite",
    "CrossFade",
    "DepthComposite",
    "Dissolve",
    "DissolveControl",
    "DitherV2",
    "ErrorMeasurePass",
    "FXAA",
    "FilmHalation",
    "FilmLightLeak",
    "GBufferRT",
    "GaussianBlur",
    "GradientFog",
    "GradientMap",
    "HiZBuild",
    "HoldFrames",
    "ImageLoader",
    "ImpactFrames",
    "InvalidPixelDetectionPass",
    "LensFlare",
    "LightCookiePattern",
    "LightShafts",
    "LightningLayer",
    "LightningLight",
    "ModulateIllumination",
    "MotionSpeedLines",
    "MotionStats",
    "OverlaySamplePass",
    "PaletteQuant",
    "PaperOverlay",
    "ParticleLayer",
    "PixelInspectorPass",
    "PixelateV2",
    "ProceduralNightSky",
    "RTXDIPass",
    "RainLayer",
    "RampShade",
    "RenderPassTemplate",
    "RimLight",
    "Ripples",
    "SSR",
    "SVGFPass",
    "SceneDebugger",
    "SceneLighting",
    "SelectiveBloom",
    "SelectiveColour",
    "SensorAOV",
    "SensorNoise",
    "ShadowTint",
    "StopMotion",
    "StyleAovs",
    "StylizedFocus",
    "TemporalBlend",
    "TestRtProgram",
    "TiltShift",
    "VBufferRT",
    "VHS",
    "VfxLayer",
    "VisibilityQuery",
    "VolumetricClouds",
    "WARDiffPathTracer",
    "WhittedRayTracer",
    "WorldRevealMask",
]);

function classify(type: string): "rejects" | "silent" | "needs-device" {
    if (kNeedsDevice.has(type)) return "needs-device";
    try {
        createPass(kStubDevice, type, new Properties({ __bogus__: 1 }));
        return "silent";
    } catch (error) {
        return /__bogus__/.test(String((error as Error).message)) ? "rejects" : "silent";
    }
}

function sourceOf(type: string): { file: string; text: string } | undefined {
    const walk = (directory: string): { file: string; text: string } | undefined => {
        for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
            const full = path.join(directory, entry.name);
            if (entry.isDirectory()) {
                const found = walk(full);
                if (found) return found;
            } else if (entry.name.endsWith(".ts")) {
                const text = fs.readFileSync(full, "utf8");
                if (new RegExp(`registerRenderPass\\(\\s*"${type}"`).test(text)) return { file: full, text };
            }
        }
        return undefined;
    };
    return walk(srcRoot);
}

describe("A221 property sweep", () => {
    const types = getRegisteredRenderPasses().sort();

    it("every constructible registered pass rejects unknown properties unless it is on the shrinking list", () => {
        const silent = types.filter((type) => classify(type) === "silent");
        expect(silent.filter((type) => !kLenientUntilSwept.has(type))).toEqual([]);
    });

    it("the lenient list holds only passes that really are lenient (it cannot go stale)", () => {
        const stale = [...kLenientUntilSwept].filter((type) => {
            const kind = classify(type);
            if (kind === "needs-device") return /rejectUnknown\(\)/.test(sourceOf(type)?.text ?? "");
            return kind !== "silent";
        });
        expect(stale).toEqual([]);
    });

    it("passes that need a device and are off the lenient list call rejectUnknown() in their source", () => {
        for (const type of kNeedsDevice) {
            if (kLenientUntilSwept.has(type)) continue;
            const owner = sourceOf(type);
            expect(owner, `${type} is registered`).toBeDefined();
            expect(owner!.text, `${owner!.file}: ${type} needs reader.rejectUnknown()`).toMatch(/rejectUnknown\(\)/);
        }
    });
});
