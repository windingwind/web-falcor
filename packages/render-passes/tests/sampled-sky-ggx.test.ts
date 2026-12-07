import { createRequire } from "node:module";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
    Properties, RenderGraph, RenderPassReflection, ResourceFormat, createPass, initScripting, runGraphScript,
    type CompileData, type Device, type RenderContext,
} from "@web-falcor/falcor";
import "../src/index.js";

const device = { createSampler: () => ({}) } as unknown as Device;
const ctx = {} as RenderContext;

describe.each(["DeferredLighting", "ForwardAlphaBlend", "StyleShade", "GlassRefraction"])("%s sampled sky", type => {
    it("validates the sample count and seed atomically and round-trips both source profiles", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const pass = createPass(device, type);
        expect(pass.getProperties().toJSON()).toMatchObject({ skySpecularSamples: 256, skySpecularSeed: 0 });
        const graph = new RenderGraph(device, "SkyVisibilityTest");
        graph.addPass(pass, "Receiver");
        for (const required of [true,false]) {
            pass.setProperties(new Properties({ requirePrefiltered: required, skySpecularSamples: 16, skySpecularSeed: 4294967295 }));
            const script = graph.exportScript();
            const [restored] = await runGraphScript(device, script);
            expect(restored!.exportScript()).toEqual(script);
            const state = pass.getProperties().toJSON();
            for (const count of [3, 5, 16.5, 512]) {
                expect(() => pass.setProperties(new Properties({skySpecularSeed: 2, skySpecularSamples: count}))).toThrow(/skySpecularSamples/);
            }
            for (const seed of [-1, 0.5, 4294967296]) {
                expect(() => pass.setProperties(new Properties({skySpecularSeed: seed, skySpecularSamples: 8}))).toThrow(/skySpecularSeed/);
            }
            expect(pass.getProperties().toJSON()).toEqual(state);
        }
    });

    it("canonicalizes historical production settings", () => {
        for (const mode of ["Auto", "On"]) {
            const props = type === "StyleShade" ? {} : {envSpecularOcclusionMaxRoughness: 0.6, envSpecularOcclusionFade: true};
            const pass = createPass(device, type, {...props, envSpecularOcclusion: mode});
            for (const key of ["envSpecularOcclusion", "envSpecularOcclusionMaxRoughness", "envSpecularOcclusionFade"])
                expect(pass.getProperties().has(key)).toBe(false);
        }
    });

    it("imports Off through the named control and rejects the same input in production", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const pass = createPass(device, type, {directionalOcclusion:"Off"});
        const graph = new RenderGraph(device,"BistroUnitVisibility");
        graph.addPass(pass,"Receiver");
        const script = graph.exportScript();
        expect(script).toContain("envSpecularOcclusion");
        expect(script).not.toContain("directionalOcclusion");
        const [restored] = await runGraphScript(device,script);
        const shadingNode = type === "GlassRefraction" ? "Receiver__ReceiverShading" : "Receiver";
        expect(restored!.getPass(shadingNode)!.getProperties().get("envSpecularOcclusion")).toBe("Off");
        graph.name = "Production";
        expect(() => graph.exportScript()).toThrow(new RegExp(type+".*envSpecularOcclusion"));
        expect(() => pass.validateGraph(graph.name)).toThrow(/envSpecularOcclusion/);
        expect(() => pass.setProperties(new Properties({directionalOcclusion:"Off",envSpecularOcclusion:"On"}))).toThrow(/conflicting/);
    });

    it("validates the clip source, buffer stride, and receiver dimensions", () => {
        const opaque = type !== "ForwardAlphaBlend";
        const opts = type === "ForwardAlphaBlend" || type === "DeferredLighting" ? {shadowMode:"None"} : {};
        const pass = createPass(device,type,opts);
        const data: CompileData = {defaultTexDims:[8,8],connectedResources:new RenderPassReflection()};
        expect(pass.reflect(data).getField("clipBuffer")?.isInput()).toBe(true);
        const geometry = opaque ? "vbuffer" : "depth";
        const receiver = data.connectedResources!.addInput(geometry).texture2D(4,8)
            .format(opaque ? ResourceFormat.RGBA32Uint : ResourceFormat.D32Float);
        expect(() => pass.compile(ctx,data)).toThrow(new RegExp(geometry));
        receiver.width = 8;
        const clip = data.connectedResources!.addInput("clipBuffer").rawBuffer(17);
        expect(() => pass.compile(ctx,data)).toThrow(/16-byte/);
        clip.width = 16;
        data.inputSource = (field,node) => field === geometry ? {owner:"GB",type:"GBufferRaster",field} :
            field === "clipBuffer" ? {owner:node === "GB" ? "ClipA" : "ClipB",type:"Clip",field:"entries"} : undefined;
        expect(() => pass.compile(ctx,data)).toThrow(/clipBuffer.*source/);
        const unwiredReceiver: CompileData = {
            defaultTexDims: [8, 8],
            connectedResources: new RenderPassReflection(),
            inputSource: (field, node) =>
                field === geometry ? { owner: "GB", type: "GBufferRaster", field } :
                field === "clipBuffer" && node === "GB" ? { owner: "ClipA", type: "Clip", field: "entries" } : undefined,
        };
        unwiredReceiver.connectedResources!.addInput(geometry).texture2D(8, 8)
            .format(opaque ? ResourceFormat.RGBA32Uint : ResourceFormat.D32Float);
        expect(() => pass.compile(ctx, unwiredReceiver)).not.toThrow();
        if (type === "DeferredLighting") {
            const noSky = createPass(device, type, { shadowMode: "None", skyLighting: "Off" });
            expect(() => noSky.compile(ctx, data)).not.toThrow();
        }
    });
});

it("imports only the old typed sky edge and preserves the marked diffuse bent normal", () => {
    for (const type of ["StyleShade","DeferredLighting"]) {
        const graph = new RenderGraph(device,"Production");
        graph.addPass(createPass(device,"SkyVisibility",{directionalOcclusion:"BentNormal"}),"Sky");
        graph.addPass(createPass(device,type,{directionalOcclusion:"BentNormal"}),"Light");
        graph.addEdge("Sky.bentNormal","Light.bentNormal");
        graph.markOutput("Sky.bentNormal");
        expect(graph.getEdges()).toEqual([]);
        expect(graph.exportScript()).toContain("Sky.bentNormal");
        expect(graph.getPass("Light")!.getProperties().has("directionalOcclusion")).toBe(false);
    }
});


it("limits the historical transparent diffuse controls to named control graphs", () => {
    const blend = createPass(device, "ForwardAlphaBlend", {skyLighting: "LegacySkyIndirect"});
    const glass = createPass(device, "GlassRefraction", {legacyDiffuseDirections: true});
    for (const node of [blend, glass]) {
        expect(() => node.validateGraph("SkyVisibilityTest")).not.toThrow();
        expect(() => node.validateGraph("Production")).toThrow(/historical control graph/);
    }
});

describe("A383 SampledSkyGGX environment-CDF MIS contract", () => {
    it("validates EnvPrefilterPass.importanceResolution atomically and reflects envImportance mip hierarchy", () => {
        const env = createPass(device, "EnvPrefilterPass");
        expect(env.getProperties().has("importanceResolution")).toBe(false);
        const defField = env.reflect({ defaultTexDims: [8, 8] }).getField("envImportance")!;
        expect(defField.width).toBe(512);
        expect(defField.height).toBe(512);
        expect(defField.mipCount).toBe(10);

        env.setProperties(new Properties({ resolution: 128, importanceResolution: 256 }));
        expect(env.getProperties().get("importanceResolution")).toBe(256);
        const before = env.getProperties().toJSON();
        for (const bad of [-1, 16, 100, 4096, 64.5, "256"]) {
            expect(() => env.setProperties(new Properties({ resolution: 64, importanceResolution: bad as never }))).toThrow(
                /importanceResolution/,
            );
        }
        expect(env.getProperties().toJSON()).toEqual(before);
        env.setProperties(new Properties({ importanceResolution: 0 }));
        expect(env.getProperties().has("importanceResolution")).toBe(false);
    });

    it.each(["DeferredLighting", "ForwardAlphaBlend", "StyleShade", "GlassRefraction"])(
        "%s validates skySpecularSampling and envImportance mip-chain & producer pairing",
        async (type) => {
            await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
            const opts = type === "ForwardAlphaBlend" || type === "DeferredLighting" ? { shadowMode: "None" } : {};
            const pass = createPass(device, type, opts);
            expect(pass.getProperties().has("skySpecularSampling")).toBe(false);

            pass.setProperties(new Properties({ skySpecularSampling: "MIS" }));
            expect(pass.getProperties().get("skySpecularSampling")).toBe("MIS");
            const before = pass.getProperties().toJSON();
            expect(() => pass.setProperties(new Properties({ skySpecularSamples: 32, skySpecularSampling: "Stratified" }))).toThrow(
                /skySpecularSampling/,
            );
            expect(pass.getProperties().toJSON()).toEqual(before);

            const graph = new RenderGraph(device, "A383RoundTrip");
            graph.addPass(pass, "Receiver");
            const script = graph.exportScript();
            expect(script).toContain("skySpecularSampling");
            const [restored] = await runGraphScript(device, script);
            expect(restored!.exportScript()).toEqual(script);

            if (type === "GlassRefraction") return;
            const connected = new RenderPassReflection();
            const geometry = type === "ForwardAlphaBlend" ? "depth" : "vbuffer";
            connected
                .addInput(geometry)
                .texture2D(8, 8)
                .format(type === "ForwardAlphaBlend" ? ResourceFormat.D32Float : ResourceFormat.RGBA32Uint);
            const data: CompileData = {
                defaultTexDims: [8, 8],
                connectedResources: connected,
                inputSource: (field) => {
                    if (field === geometry) return { owner: "GB", type: "GBufferRaster", field };
                    if (field === "envPrefiltered" || field === "envIrradianceSH" || field === "envImportance") {
                        return { owner: "Env", type: "EnvPrefilterPass", field };
                    }
                    return undefined;
                },
            };
            expect(() => pass.compile(ctx, data)).toThrow(/envImportance/);
            connected.addInput("envPrefiltered").textureCube(32, 32, 4).format(ResourceFormat.RGBA16Float);
            connected.addInput("envIrradianceSH").rawBuffer(144);
            const imp = connected.addInput("envImportance").texture2D(64, 64, 1, 1).format(ResourceFormat.R32Float);
            expect(() => pass.compile(ctx, data)).toThrow(/complete mip chain/);
            imp.texture2D(64, 64, 1, 7);
            expect(() => pass.compile(ctx, data)).not.toThrow();

            const mismatchData: CompileData = {
                ...data,
                inputSource: (field) => {
                    if (field === geometry) return { owner: "GB", type: "GBufferRaster", field };
                    if (field === "envImportance") return { owner: "OtherEnv", type: "EnvPrefilterPass", field };
                    if (field === "envPrefiltered" || field === "envIrradianceSH") return { owner: "Env", type: "EnvPrefilterPass", field };
                    return undefined;
                },
            };
            expect(() => pass.compile(ctx, mismatchData)).toThrow(/share an EnvPrefilterPass producer/);
        },
    );
});
