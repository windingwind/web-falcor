import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
    initScripting, runGraphScript, createPass, Properties, ResourceFormat, RenderGraph, RenderPass, RenderPassReflection, type CompileData,
    type Device, type RenderContext, type RenderData,
} from "@web-falcor/falcor";
import "../src/index.js";

const device = { createSampler: () => ({}), limits: { maxBufferSize: 1 << 28,
    maxStorageBufferBindingSize: 1 << 27, maxComputeWorkgroupsPerDimension: 65535,
    maxTextureDimension2D: 8192 } } as unknown as Device;
const members = ["Surface","Trace","Receiver","Lighting","Resolve"];
const group = {members, extent:[64,64] as [number,number], order:"row-major" as const};

describe("Glass wavefront", () => {
    it("submits each tile with its own origin and reuses the five compiled passes", () => {
        const graph = new RenderGraph(device,"TwoTiles");
        const submitted: string[] = [];
        const commands: (()=>void)[] = [];
        const compiled: string[] = [];
        const ctx = {device,submit() { for (const command of commands.splice(0)) command(); }} as unknown as RenderContext;
        class Stage extends RenderPass {
            origin = -1;
            reflect() { return new RenderPassReflection(); }
            override compile() { compiled.push(this.name); }
            execute(_ctx: RenderContext, data: RenderData) {
                this.origin = data.tile!.origin[0];
                commands.push(() => submitted.push(this.name+"@"+this.origin));
            }
        }
        for (const name of members) graph.addPass(new Stage(device),name);
        expect(() => graph.addTileGroup({...group, tileSize:32})).toThrow(/unknown tile group property/);
        graph.addTileGroup(group);
        graph.onResize(65,1);
        graph.execute(ctx);
        expect(compiled).toEqual(members);
        expect(submitted).toEqual([0,64].flatMap(x => members.map(name=>name+"@"+x)));
    });

    it("accepts inherited frame dimensions and rejects a mismatched front texture", () => {
        const surface = createPass(device, "GlassSurfaceSetup");
        surface.name = "Surface";
        const compile = (width: number, height: number) => {
            const connectedResources = new RenderPassReflection();
            connectedResources.addInput("vbuffer", "").texture2D(width, height).format(ResourceFormat.RGBA32Uint);
            surface.compile({} as RenderContext, {defaultTexDims: [192,128], tileGroup: group, connectedResources});
        };
        expect(() => compile(0,0)).not.toThrow();
        expect(() => compile(192,128)).not.toThrow();
        expect(() => compile(191,128)).toThrow(/frame-sized/);
        expect(() => compile(192,127)).toThrow(/frame-sized/);
    });

    it.each([1,4,16])("allocates bounded and disjoint records for %i rays", rays => {
        const trace = createPass(device,"GlassTransport",{roughRays:rays});
        const data: CompileData = { defaultTexDims:[3840,2160], inputSource:()=>undefined };
        const hits = trace.reflect(data).getField("receiverHits")!;
        expect(hits.width).toBe(4096*(96 + 64*rays));
        const receiverInputs = new RenderPassReflection();
        receiverInputs.addConnectedField("receiverHits",hits);
        const receiver = createPass(device,"GlassReceiverShading");
        const traceInputs = {...data,connectedResources:receiverInputs,tileGroup:group,
            inputSource:()=>({owner:"Trace",type:"GlassTransport",field:"receiverHits"})};
        const records = receiver.reflect(traceInputs).getField("records")!;
        expect(records.width).toBe(4096*(96 + 480*rays));
        const connectedResources = new RenderPassReflection();
        connectedResources.addConnectedField("records",records);
        const lighting = createPass(device,"GlassSharpHitLighting");
        const inputs: CompileData = {...data,connectedResources,tileGroup:group,
            inputSource:()=>({owner:"Receiver",type:"GlassReceiverShading",field:"records"})};
        const lit = lighting.reflect(inputs).getField("litHits")!;
        expect(lit.width).toBe(4096*64*rays);
        expect(() => lighting.reflect({...inputs,inputSource:()=>({owner:"SecondTrace",type:"GlassRefractionTrace",field:"records"})})).toThrow(/GlassProducerMismatch/);
        expect(() => lighting.reflect(data)).toThrow(/GlassMissingEdge/);
        const tooSmall = {...device, limits:{...device.limits,maxStorageBufferBindingSize:records.width-1}} as Device;
        expect(() => createPass(tooSmall,"GlassReceiverShading").reflect(traceInputs)).toThrow(/GlassCapacityExceeded/);
    });

    it("round-trips marked outputs, execution edges and the screen background alias twice", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const graph = new RenderGraph(device,"WaveRoundTrip");
        graph.addPass(createPass(device,"GBufferRaster"),"G");
        graph.addPass(createPass(device,"GlassRefraction",{backgroundSource:"ScreenSpace"}),"First");
        graph.addPass(createPass(device,"GlassRefraction"),"Second");
        graph.addEdge("G.vbuffer","First.vbuffer");
        graph.addEdge("G.posW","First.color");
        graph.addEdge("First","Second");
        graph.addEdge("First.dst","Second.color");
        graph.addEdge("First.dst","Second.reflection");
        graph.markOutput("Second.dst");
        graph.markOutput("First.refractedPixel");
        let script = graph.exportScript();
        expect(script).toContain('g.addEdge("G.posW", "First.background")');
        for (let i=0;i<2;++i) {
            const [restored] = await runGraphScript(device,script);
            expect(restored!.exportScript()).toEqual(script);
            script = restored!.exportScript();
        }
    });

    it("keeps the edited render nodes across resize, marks, inputs, scene changes and import", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const graph = new RenderGraph(device,"GlassUiEdit");
        const legacy = createPass(device,"GlassRefraction");
        graph.addPass(legacy,"Glass");
        const members = graph.getPasses();
        const trace = members.find(m=>m.name === "Glass")!.pass;
        trace.setProperties(new Properties({roughRays:9}));
        const receiver = members.find(m=>m.name === "Glass__ReceiverShading")!.pass;
        receiver.setProperties(new Properties({skySpecularSeed:13}));
        legacy.setProperties(new Properties({shadowsThroughGlass:true}));
        expect(receiver.getProperties().getOpt("shadowsThroughGlass")).toBe(true);
        graph.onResize(65,64);
        graph.markOutput("Glass.dst");
        graph.markOutput("Glass.dst",8);
        graph.setScene(null);
        graph.setInput("Glass.color",{} as Parameters<typeof graph.setInput>[1]);
        for (const {name,pass} of members)
            expect(graph.getPass(name)).toBe(pass);
        expect(legacy.getProperties().getOpt("roughRays")).toBe(9);
        expect(() => graph.setInput("Glass",{} as Parameters<typeof graph.setInput>[1])).toThrow(/pass.field/);
        expect(() => graph.markOutput("Glass")).toThrow(/pass.field/);
        const script = graph.exportScript();
        const [copy] = await runGraphScript(device,script);
        expect(copy!.getPass("Glass")!.getProperties().getOpt("roughRays")).toBe(9);
        expect(copy!.getPass("Glass__ReceiverShading")!.getProperties().getOpt("skySpecularSeed")).toBe(13);
        expect(copy!.exportScript()).toBe(script);
    });

    it("migrates the previous three-member export with its clip fan-out and receiver settings", async () => {
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const script = `from falcor import *
g = RenderGraph("Previous")
g.addPass(createPass("GBufferRaster", {}), "G")
g.addPass(createPass("GlassRefractionTrace", {"backgroundSource":"ScreenSpace", "roughRays": 3, "skySpecularSeed": 17}), "Pane")
g.addPass(createPass("GlassSharpHitLighting", {}), "Pane__SharpHitLighting")
g.addPass(createPass("GlassRefractionResolve", {"tracedBackground": False}), "Pane__Resolve")
g.addTileGroup({"members":["Pane","Pane__SharpHitLighting","Pane__Resolve"],"extent":[64,64],"order":"row-major"})
g.addEdge("Pane.records", "Pane__SharpHitLighting.records")
g.addEdge("Pane.records", "Pane__Resolve.records")
g.addEdge("Pane__SharpHitLighting.litHits", "Pane__Resolve.litHits")
g.addEdge("G.clipBuffer", "Pane.clipBuffer")
g.addEdge("G.clipBuffer", "Pane__SharpHitLighting.clipBuffer")
g.markOutput("Pane__Resolve.dst")
g.restorePassGroup("Pane", "GlassRefraction", {"roughRays":3,"backgroundSource":"ScreenSpace","skySpecularSeed":17}, ["clipBuffer"])
m.addGraph(g)`;
        const [graph] = await runGraphScript(device,script);
        const exported = graph!.exportScript();
        expect(exported).toContain("Pane__ReceiverShading.clipBuffer");
        expect(graph!.getPass("Pane__ReceiverShading")!.getProperties().getOpt("skySpecularSeed")).toBe(17);
        const [again] = await runGraphScript(device,exported);
        expect(again!.exportScript()).toBe(exported);
    });

    it("rejects orphaned legacy Trace and invalid surface or transport contracts", () => {
        const ctx = {} as RenderContext;
        const data = {defaultTexDims:[65,65] as [number,number],tileGroup:group};
        expect(()=>createPass(device,"GlassRefractionTrace").compile(ctx,data)).toThrow(/GlassMigrationError/);
        expect(()=>createPass(device,"GlassSurfaceSetup",{unknown:true})).toThrow(/unknown/i);
        expect(()=>createPass(device,"GlassTransport",{unknown:true})).toThrow(/unknown/i);
        expect(()=>createPass(device,"GlassTransport",{roughRays:17})).toThrow(/roughRays/);
        const setup = createPass(device,"GlassSurfaceSetup"); setup.name = "Surface";
        expect(setup.reflect(data).getField("surfaces")!.width).toBe(4096*112);
        expect(()=>setup.compile(ctx,{...data,tileGroup:{...group,extent:[32,64]}})).toThrow(/GlassTileScopeMismatch/);
        const transport = createPass(device,"GlassTransport"); transport.name = "Trace";
        expect(()=>transport.compile(ctx,{...data,inputSource:port=>port==="surfaces"?{owner:"OtherSurface",type:"GlassSurfaceSetup",field:"surfaces"}:undefined})).toThrow(/GlassProducerMismatch/);
    });

    it("zeros the readable active flag for empty, inactive and partial-tile slots", () => {
        const shader = readFileSync(new URL("../src/Glass/GlassSurfaceSetup.cs.slang",import.meta.url),"utf8");
        const [empty] = shader.split("#else",2);
        expect(empty).toContain("gSurfaces[(id.y * 64u + id.x) * 7u] = uint4(0u)");
        // Bounds predicate does not skip the store to slot zero.
        expect(shader).toMatch(/bool active = false;\s*if \(all\(pixel < gFrameDim\)\) active = loadGlassSurface/);
        expect(shader).toMatch(/const uint flags = active \?[^;]+: 0u;\s*gSurfaces\[slot\] = uint4\(asuint\(glass.posW\), flags\)/);
    });

    it("restores four-node traced exports with blur, reflection and non-default member edits",async ()=>{
        await initScripting(path.dirname(createRequire(import.meta.url).resolve("pyodide/package.json")));
        const script = `from falcor import *
g = RenderGraph("OldGlass")
g.addPass(createPass("GBufferRaster", {}),"G")
g.addPass(createPass("GlassRefractionTrace", {"roughRays": 9, "strength": 0.6, "useReflectionInput": True}),"Pane")
g.addPass(createPass("GlassReceiverShading", {"skySpecularSeed": 19}),"Pane__ReceiverShading")
g.addPass(createPass("GlassSharpHitLighting", {}),"Pane__SharpHitLighting")
g.addPass(createPass("GlassRefractionResolve", {"tracedBackground": True}),"Pane__Resolve")
g.addPass(createPass("GlassRoughBlur", {}),"Pane__RoughBlur")
g.addTileGroup({"members":["Pane","Pane__ReceiverShading","Pane__SharpHitLighting","Pane__Resolve"],"extent":[64,64],"order":"row-major"})
g.addEdge("Pane.receiverHits","Pane__ReceiverShading.receiverHits")
g.addEdge("Pane__ReceiverShading.records","Pane__SharpHitLighting.records")
g.addEdge("Pane__ReceiverShading.records","Pane__Resolve.records")
g.addEdge("Pane__SharpHitLighting.litHits","Pane__Resolve.litHits")
g.addEdge("Pane__Resolve.dst","Pane__RoughBlur.sharp")
g.addEdge("Pane__Resolve.blurPartial","Pane__RoughBlur.blurPartial")
g.addEdge("Pane__Resolve.blurFactor","Pane__RoughBlur.blurFactor")
g.addEdge("Pane__Resolve.blurBackground","Pane__RoughBlur.blurBackground")
g.addEdge("G.posW","Pane.reflection")
g.markOutput("Pane__RoughBlur.dst")
g.restorePassGroup("Pane","GlassRefraction",{"roughRays":9,"strength":0.6,"skySpecularSeed":19},["reflection"])
m.addGraph(g)`;
        const [g] = await runGraphScript(device,script);
        expect(g!.getPass("Pane")!.type).toBe("GlassTransport");
        expect(g!.getPass("Pane")!.getProperties().getOpt("roughRays")).toBe(9);
        expect(g!.getPass("Pane__SurfaceSetup")!.getProperties().getOpt("strength")).toBe(0.6);
        expect(g!.getPass("Pane__ReceiverShading")!.getProperties().getOpt("skySpecularSeed")).toBe(19);
        const exported=g!.exportScript();
        expect(exported).toContain('"G.posW", "Pane.reflection"');
        const [again]=await runGraphScript(device,exported);
        expect(again!.exportScript()).toBe(exported);
    });

    it("reports a generated node ID collision", () => {
        const graph = new RenderGraph(device,"Collision");
        graph.addPass(createPass(device,"GlassRefraction"),"Glass");
        expect(()=>graph.addPass(createPass(device,"GlassRoughBlur"),"Glass__Resolve")).toThrow(/GlassMigrationError.*Glass__Resolve/);
    });

    it("maps legacy edges to visible producers and preserves runtime property edits", () => {
        const pass = createPass(device,"GlassRefraction");
        const graph = new RenderGraph(device,"Migration");
        graph.addPass(pass,"Glass");
        for (const port of ["dst","transmission","refractedPixel"]) graph.markOutput("Glass."+port);
        const traced = graph.exportScript();
        for (const type of ["GlassSurfaceSetup","GlassTransport","GlassReceiverShading","GlassSharpHitLighting","GlassRefractionResolve","GlassRoughBlur"])
            expect(traced).toContain(type);
        expect(traced).toContain("Glass__RoughBlur.dst");
        pass.setProperties(new Properties({backgroundSource:"ScreenSpace"}));
        const screen = graph.exportScript();
        expect(screen).not.toContain("GlassRoughBlur");
        expect(screen).toContain("Glass__Resolve.dst");
        expect(screen).toContain("Glass__Resolve.transmission");
        expect(screen).toContain("Glass__Resolve.refractedPixel");
    });
});
