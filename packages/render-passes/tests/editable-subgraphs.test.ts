import { createRequire } from "node:module";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
    Properties,
    RenderGraph,
    createPass,
    initScripting,
    parseSubgraphSpec,
    runGraphScript,
    type Device,
    type PropertyValue,
    type SubgraphSpec,
} from "@web-falcor/falcor";
import { GlassRefraction, StereoViews, TrueWideAngleProjection } from "../src/index.js";

const kStubDevice = {
    createSampler: () => ({}),
} as unknown as Device;

describe("A424 (N4): SubgraphSpec validation and editable subgraphs", () => {
    it("rejects unknown keys, duplicate names, unknown pass types, bad edges, and missing outputs", () => {
        const valid: SubgraphSpec = {
            passes: [
                { name: "G", type: "GBufferRaster", properties: { samplePattern: "Center" } },
                { name: "L", type: "DeferredLighting", properties: { shadowMode: "None" } },
            ],
            edges: [["G.vbuffer", "L.vbuffer"]],
            outputs: { color: "L.color" },
        };
        expect(parseSubgraphSpec("Test", valid, ["color"])).toEqual(valid);

        expect(() => parseSubgraphSpec("Test", { ...valid, extraKey: 1 }, ["color"])).toThrow(/unknown property 'extraKey'/i);
        expect(() =>
            parseSubgraphSpec("Test", { ...valid, passes: [{ name: "G", type: "GBufferRaster", bogus: 1 }] }, ["color"]),
        ).toThrow(/unknown property 'bogus'/i);
        expect(() =>
            parseSubgraphSpec(
                "Test",
                {
                    passes: [
                        { name: "G", type: "GBufferRaster" },
                        { name: "G", type: "DeferredLighting" },
                    ],
                    edges: [],
                    outputs: { color: "G.normW" },
                },
                ["color"],
            ),
        ).toThrow(/duplicate pass name 'G'/i);
        expect(() =>
            parseSubgraphSpec(
                "Test",
                { passes: [{ name: "X", type: "NotARegisteredPass" }], edges: [], outputs: { color: "X.out" } },
                ["color"],
            ),
        ).toThrow(/unknown render pass type/i);
        expect(() =>
            parseSubgraphSpec("Test", { ...valid, edges: [["Missing.vbuffer", "L.vbuffer"]] }, ["color"]),
        ).toThrow(/unknown pass 'Missing'/i);
        expect(() =>
            parseSubgraphSpec("Test", { ...valid, outputs: { color: "L.color", extra: "G.posW" } }, ["color"]),
        ).toThrow(/unknown subgraph output channel 'extra'/i);
        expect(() => parseSubgraphSpec("Test", { ...valid, outputs: {} }, ["color"])).toThrow(/missing required output 'color'/i);
    });

    it("StereoViews: exposes editable getViewGraphSpec(), validates viewGraph atomically, and round-trips through exportScript()", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));

        const stereo = createPass(kStubDevice, "StereoViews", { eyePipeline: "PathTraced" }) as StereoViews;
        const spec = stereo.getViewGraphSpec();
        expect(spec.passes.map((p) => p.type)).toEqual(["VBufferRT", "PathTracer"]);
        expect(spec.outputs).toEqual({ color: "PT.color" });

        // Edit the subgraph: tweak PathTracer samplesPerPixel and append a ToneMapper pass.
        const edited: SubgraphSpec = {
            passes: [
                ...spec.passes.map((p) =>
                    p.name === "PT" ? { ...p, properties: { ...p.properties, samplesPerPixel: 2 } } : p,
                ),
                { name: "TM", type: "ToneMapper", properties: { operator: "AgX", exposureCompensation: 0.5 } },
            ],
            edges: [...spec.edges, ["PT.color", "TM.src"]],
            outputs: { color: "TM.dst" },
        };

        stereo.setProperties(new Properties({ viewGraph: edited as unknown as PropertyValue }));
        expect(stereo.getViewGraphSpec()).toEqual(edited);

        // Atomic failure: invalid inner pass property must throw and leave previous viewGraph untouched.
        const before = stereo.getProperties().toJSON();
        const badInner: SubgraphSpec = {
            passes: [{ name: "PT", type: "PathTracer", properties: { __bogusInnerProp__: 1 } }],
            edges: [],
            outputs: { color: "PT.color" },
        };
        expect(() =>
            stereo.setProperties(new Properties({ interpupillaryDistance: 0.1, viewGraph: badInner as unknown as PropertyValue })),
        ).toThrow(/unknown property '__bogusInnerProp__'/i);
        expect(stereo.getProperties().toJSON()).toEqual(before);

        // Round-trip through RenderGraph.exportScript() -> runGraphScript().
        const g = new RenderGraph(kStubDevice, "StereoEditable");
        g.addPass(stereo, "Stereo");
        g.markOutput("Stereo.sideBySide");
        const script = g.exportScript();
        const [imported] = await runGraphScript(kStubDevice, script);
        const importedStereo = imported!.getPass("Stereo") as StereoViews;
        expect(importedStereo.getViewGraphSpec()).toEqual(edited);
        expect(imported!.exportScript()).toBe(script);
    });

    it("TrueWideAngleProjection: exposes editable getViewGraphSpec(), validates viewGraph atomically, and round-trips through exportScript()", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));

        const wide = createPass(kStubDevice, "TrueWideAngleProjection", { fieldOfView: 200 }) as TrueWideAngleProjection;
        const spec = wide.getViewGraphSpec();
        expect(spec.outputs).toEqual({ color: "Translucency.dst", position: "GBuffer.posW" });
        expect(spec.passes.some((p) => p.type === "DeferredLighting")).toBe(true);

        // Edit the cube-face subgraph: minimal GBuffer + DeferredLighting (shadowMode None) + ToneMapper.
        const edited: SubgraphSpec = {
            passes: [
                { name: "GBuffer", type: "GBufferRaster", properties: { samplePattern: "Center" } },
                { name: "Lighting", type: "DeferredLighting", properties: { shadowMode: "None", envLighting: true } },
                { name: "TM", type: "ToneMapper", properties: { operator: "ACES" } },
            ],
            edges: [
                ["GBuffer.vbuffer", "Lighting.vbuffer"],
                ["Lighting.color", "TM.src"],
            ],
            outputs: { color: "TM.dst", position: "GBuffer.posW" },
        };
        wide.setProperties(new Properties({ viewGraph: edited as unknown as PropertyValue }));
        expect(wide.getViewGraphSpec()).toEqual(edited);

        // Atomic failure: missing required 'position' output rejects and preserves previous state.
        const before = wide.getProperties().toJSON();
        expect(() =>
            wide.setProperties(
                new Properties({
                    fieldOfView: 120,
                    viewGraph: { passes: edited.passes, edges: edited.edges, outputs: { color: "TM.dst" } } as unknown as PropertyValue,
                }),
            ),
        ).toThrow(/missing required output 'position'/i);
        expect(wide.getProperties().toJSON()).toEqual(before);

        // Round-trip through RenderGraph.exportScript() -> runGraphScript().
        const g = new RenderGraph(kStubDevice, "WideEditable");
        g.addPass(wide, "Wide");
        g.markOutput("Wide.dst");
        const script = g.exportScript();
        const [imported] = await runGraphScript(kStubDevice, script);
        const importedWide = imported!.getPass("Wide") as TrueWideAngleProjection;
        expect(importedWide.getViewGraphSpec()).toEqual(edited);
        expect(imported!.exportScript()).toBe(script);
    });

    it("GlassRefraction: getSubgraphSpec() inspects members and graph.detachPassGroup() unlocks free editing & script round-trip", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));

        const glass = createPass(kStubDevice, "GlassRefraction", { backgroundSource: "RayTraced", thickness: 0.2 }) as GlassRefraction;
        const spec = glass.getSubgraphSpec("Glass");
        expect(spec.passes.map((p) => p.name)).toEqual([
            "Glass__SurfaceSetup",
            "Glass",
            "Glass__ReceiverShading",
            "Glass__SharpHitLighting",
            "Glass__Resolve",
            "Glass__RoughBlur",
        ]);
        expect(spec.outputs.dst).toBe("Glass__RoughBlur.dst");

        const g = new RenderGraph(kStubDevice, "GlassEditable");
        g.addPass(createPass(kStubDevice, "GBufferRaster", {}), "G");
        g.addPass(createPass(kStubDevice, "DeferredLighting", { shadowMode: "None" }), "L");
        g.addPass(glass, "Glass");
        g.addEdge("G.vbuffer", "L.vbuffer");
        g.addEdge("G.vbuffer", "Glass.vbuffer");
        g.addEdge("L.color", "Glass.color");
        g.markOutput("Glass.dst");

        expect(g.isPassGroup("Glass")).toBe(true);
        const detached = g.detachPassGroup("Glass");
        expect(g.isPassGroup("Glass")).toBe(false);
        expect(detached.members).toContain("Glass__SurfaceSetup");
        expect(detached.outputs.dst).toBe("Glass__RoughBlur.dst");

        // Freely edit member properties and wire a post-pass directly onto Glass__RoughBlur.dst.
        g.getPass("Glass__SurfaceSetup")!.setProperties(new Properties({ strength: 0.65 }));
        g.addPass(createPass(kStubDevice, "ToneMapper", { operator: "AgX" }), "TM");
        g.addEdge("Glass__RoughBlur.dst", "TM.src");
        g.unmarkOutput("Glass__RoughBlur.dst");
        g.markOutput("TM.dst");

        const script = g.exportScript();
        expect(script).not.toContain("restorePassGroup");
        const [imported] = await runGraphScript(kStubDevice, script);
        expect(imported!.getPass("Glass__SurfaceSetup")!.getProperties().get("strength")).toBeCloseTo(0.65, 6);
        expect(imported!.getPass("TM")!.getProperties().get("operator")).toBe("AgX");
        expect(imported!.exportScript()).toBe(script);
    });
});
