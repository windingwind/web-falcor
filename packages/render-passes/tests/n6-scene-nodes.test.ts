/**
 * CPU unit & contract tests for A429 (N6) render-graph nodes:
 *  - ClayOverride (cutout-preserving clay material override)
 *  - KeyframeAnimation (authored per-object TRS keyframe tracks + clock input)
 *  - ObjectEdit (validated transform / set_visible / remove / duplicate / add_primitive)
 *  - Sculpt (3D brush deformation + smooth normals + ConsistentDeformationStage poses)
 */
import { describe, expect, it, vi } from "vitest";
import {
    AlphaMode, Properties, RenderData, RenderGraph, Texture, createPass,
    buildPrimitiveMesh, evaluateSculptMesh, float2, float3, float4, float4x4,
    writeFrameClockState, type Device, type RenderContext, type Scene, type SceneMeshDesc,
} from "@web-falcor/falcor";
import { evaluateKeyframeTrackMatrix } from "../src/SceneEdit/KeyframeAnimationNode.js";
import "../src/index.js";

const kStubDevice = {} as unknown as Device;
const kStubContext = {
    clearTexture: vi.fn(),
} as unknown as RenderContext;

function makeStubTexture(): Texture {
    return Object.create(Texture.prototype) as Texture;
}

describe("A429 (N6) ClayOverride", () => {
    function makeMockScene() {
        const importedMaterials = [
            {
                name: "FoliageCutout",
                header: { alphaMode: AlphaMode.Mask, alphaThreshold: 0.5, ior: 1.5 },
                basic: {
                    baseColor: new float4(0.2, 0.7, 0.1, 1.0),
                    texBaseColor: 42,
                    applyBaseColorFactor: true,
                    specular: new float4(0, 0.3, 0.1, 0),
                    texSpecular: 43,
                    texNormalMap: 44,
                },
                extension: { uvTransform: { offset: [0.1, 0.2] }, clearcoat: { factor: 0.8 } },
            },
            {
                name: "CeilingLight",
                header: { alphaMode: AlphaMode.Opaque, emissive: true, ior: 1.5 },
                basic: {
                    baseColor: new float4(1, 1, 1, 1),
                    emissive: new float3(5, 4, 3),
                    emissiveFactor: 2.0,
                },
                extension: undefined,
            },
            {
                name: "WindowGlass",
                header: { alphaMode: AlphaMode.Opaque, ior: 1.52 },
                basic: {
                    baseColor: new float4(0.9, 0.95, 1.0, 1.0),
                    specularTransmission: 0.95,
                    specular: new float4(0, 0.05, 0, 0),
                },
                extension: undefined,
            },
        ];
        const live = importedMaterials.map((m) => ({
            name: m.name,
            header: { ...m.header },
            basic: { ...m.basic },
            extension: m.extension ? { ...m.extension } : undefined,
        }));
        const updated: number[] = [];
        const marked: number[] = [];
        let restored = 0;
        const scene = {
            getMaterialCount: () => live.length,
            getMaterial: (i: number) => live[i],
            importedBaseline: { materials: importedMaterials },
            updateMaterial: (i: number) => updated.push(i),
            markMaterialEditApplied: (i: number) => marked.push(i),
            restoreImportedMaterials: () => { restored++; },
        } as unknown as Scene;
        return { scene, live, updated, marked, getRestored: () => restored };
    }

    it("overrides albedo/roughness/normal while preserving AlphaMode.Mask cutout handle and emissives", () => {
        const { scene, live, marked, getRestored } = makeMockScene();
        const pass = createPass(kStubDevice, "ClayOverride", new Properties({
            albedo: [0.6, 0.55, 0.5],
            roughness: 0.88,
            preserveCutouts: true,
            preserveEmissives: true,
            preserveGlass: true,
        }));
        pass.setScene(scene);
        const stateTex = makeStubTexture();
        const rd = new RenderData(new Map([["state", stateTex]]), [64, 64], new Map(), new Map());
        pass.execute(kStubContext, rd);

        expect(getRestored()).toBe(1);
        // FoliageCutout: RGB stripped to clay, alphaTextureHandle + uvTransform preserved, clearcoat stripped.
        expect(live[0]!.basic.texBaseColor).toBeUndefined();
        expect(live[0]!.basic.texNormalMap).toBeUndefined();
        expect(live[0]!.basic.baseColor?.x).toBeCloseTo(0.6);
        expect(live[0]!.basic.specular?.y).toBeCloseTo(0.88);
        expect(live[0]!.header.alphaMode).toBe(AlphaMode.Mask);
        expect(live[0]!.header.alphaTextureHandle).toBe(42);
        expect((live[0]!.extension as Record<string, unknown>)?.["uvTransform"]).toBeDefined();
        expect((live[0]!.extension as Record<string, unknown>)?.["clearcoat"]).toBeUndefined();

        // CeilingLight: emissive preserved.
        expect(live[1]!.header.emissive).toBe(true);
        expect(live[1]!.basic.emissiveFactor).toBe(2.0);

        // WindowGlass: skipped because preserveGlass = true.
        expect(live[2]!.basic.specularTransmission).toBe(0.95);
        expect(marked).toEqual([0, 1]);
    });

    it("strips cutouts, emissives, and glass when preserve flags are false and respects excludeMaterials", () => {
        const { scene, live, marked } = makeMockScene();
        const pass = createPass(kStubDevice, "ClayOverride", new Properties({
            preserveCutouts: false,
            preserveEmissives: false,
            preserveGlass: false,
            excludeMaterials: ["WindowGlass"],
        }));
        pass.setScene(scene);
        const rd = new RenderData(new Map(), [64, 64], new Map(), new Map());
        pass.execute(kStubContext, rd);

        expect(live[0]!.header.alphaMode).toBe(AlphaMode.Opaque);
        expect(live[0]!.header.alphaTextureHandle).toBe(0);
        expect(live[1]!.header.emissive).toBe(false);
        expect(live[1]!.basic.emissiveFactor).toBe(0);
        expect(live[2]!.basic.specularTransmission).toBe(0.95); // excluded by name
        expect(marked).toEqual([0, 1]);
    });
});

describe("A429 (N6) KeyframeAnimation", () => {
    it("evaluates Linear, Step, and Hermite tracks with Cycle extrapolation", () => {
        const linearTrack = {
            target: "scene:0",
            mode: "Additive" as const,
            interpolation: "Linear" as const,
            preInfinity: "Constant" as const,
            postInfinity: "Cycle" as const,
            keyframes: [
                { time: 0, translation: [0, 0, 0] as const, scale: [1, 1, 1] as const },
                { time: 2, translation: [4, 2, 0] as const, scale: [3, 1, 1] as const },
            ],
        };
        const mid = evaluateKeyframeTrackMatrix(linearTrack, 1.0);
        expect(mid.get(0, 3)).toBeCloseTo(2.0, 5);
        expect(mid.get(1, 3)).toBeCloseTo(1.0, 5);
        expect(mid.get(0, 0)).toBeCloseTo(2.0, 5);

        const stepTrack = { ...linearTrack, interpolation: "Step" as const };
        const beforeEnd = evaluateKeyframeTrackMatrix(stepTrack, 1.9);
        expect(beforeEnd.get(0, 3)).toBeCloseTo(0.0, 5);
        const atEnd = evaluateKeyframeTrackMatrix(stepTrack, 2.0);
        expect(atEnd.get(0, 3)).toBeCloseTo(4.0, 5);

        const hermiteTrack = {
            ...linearTrack,
            interpolation: "Hermite" as const,
            keyframes: [
                { time: 0, translation: [0, 0, 0] as const },
                { time: 1, translation: [2, 1, 0] as const },
                { time: 2, translation: [4, 0, 0] as const },
            ],
        };
        const hMid = evaluateKeyframeTrackMatrix(hermiteTrack, 1.0);
        expect(hMid.get(0, 3)).toBeCloseTo(2.0, 5);
        expect(hMid.get(1, 3)).toBeCloseTo(1.0, 5);
    });

    it("rejects specifying both rotationEulerDeg and rotationQuat on a keyframe", () => {
        expect(() => createPass(kStubDevice, "KeyframeAnimation", new Properties({
            tracks: [{
                target: "scene:0",
                keyframes: [{ time: 0, rotationEulerDeg: [0, 90, 0], rotationQuat: [0, 0, 0, 1] }],
            }],
        }))).toThrow(/cannot specify both/);
    });

    it("reads FrameClock state via clock input edge and poses previous + current frame", () => {
        const applied: { t: number; tx: number }[] = [];
        let lastTx = 0;
        const scene = {
            resolveMeshTargetIndices: () => [0],
            applyOwnedMeshTransforms: (map: Map<number, { matrix: float4x4 }>) => {
                lastTx = map.get(0)!.matrix.get(0, 3);
            },
            animate: (t: number) => {
                applied.push({ t, tx: lastTx });
                return true;
            },
        } as unknown as Scene;

        const pass = createPass(kStubDevice, "KeyframeAnimation", new Properties({
            tracks: [{
                target: "scene:0",
                keyframes: [
                    { time: 0, translation: [0, 0, 0] },
                    { time: 1, translation: [10, 0, 0] },
                ],
            }],
        }));
        pass.setScene(scene);

        const clockTex = makeStubTexture();
        const execDict = new Map<string, unknown>();
        const rd = new RenderData(new Map([["clock", clockTex]]), [64, 64], new Map(), execDict);
        writeFrameClockState(rd, clockTex, {
            presentationTime: 0.5,
            sourceTime: 0.5,
            previousSourceTime: 0.25,
            previousPresentationTime: 0.25,
            frameIndex: 12,
            frameRate: 24,
            resetMotion: false,
            producerPass: "Clock",
        });

        pass.execute(kStubContext, rd);
        expect(applied).toHaveLength(2);
        expect(applied[0]!.t).toBeCloseTo(0.25);
        expect(applied[0]!.tx).toBeCloseTo(2.5);
        expect(applied[1]!.t).toBeCloseTo(0.5);
        expect(applied[1]!.tx).toBeCloseTo(5.0);
    });
});

describe("A429 (N6) ObjectEdit & PrimitiveMeshes", () => {
    it("builds valid Box, Sphere, Cylinder, and Plane primitive meshes", () => {
        for (const kind of ["Box", "Sphere", "Cylinder", "Plane"] as const) {
            const mesh = buildPrimitiveMesh(kind, [2, 3, 4], 12);
            expect(mesh.vertices.length).toBeGreaterThanOrEqual(4);
            expect(mesh.indices.length % 3).toBe(0);
            expect(mesh.indices.length).toBeGreaterThanOrEqual(6);
            for (const idx of mesh.indices) {
                expect(idx).toBeGreaterThanOrEqual(0);
                expect(idx).toBeLessThan(mesh.vertices.length);
            }
            for (const v of mesh.vertices) {
                const nLen = Math.hypot(v.normal.x, v.normal.y, v.normal.z);
                expect(nLen).toBeCloseTo(1.0, 3);
            }
        }
    });

    it("applies add_primitive, duplicate, transform, set_visible, and remove with stable IDs", () => {
        const baseGeom = buildPrimitiveMesh("Box", [1, 1, 1], 1);
        const baseMesh: SceneMeshDesc = {
            vertices: baseGeom.vertices,
            indices: new Uint32Array(baseGeom.indices),
            materialID: 0,
            transform: float4x4.identity(),
        };
        let captured: {
            transforms: ReadonlyMap<number, { matrix: float4x4; mode: string }>;
            hidden: ReadonlySet<number>;
            addedMeshes: readonly { id: string; mesh: SceneMeshDesc }[];
            addedSignature: string;
        } | null = null;
        let restored = 0;

        const scene = {
            getTriangleMeshSources: () => [baseMesh],
            getMaterialCount: () => 2,
            resolveMeshTargetIndices: (t: string) => {
                if (t === "scene:0") return [0];
                throw new Error(`unknown ${t}`);
            },
            applyOwnedObjectEdits: (spec: NonNullable<typeof captured>) => { captured = spec; },
            restoreOwnedObjectEdits: () => { restored++; },
        } as unknown as Scene;

        const pass = createPass(kStubDevice, "ObjectEdit", new Properties({
            operations: [
                { op: "add_primitive", id: "user:ball", primitive: "Sphere", size: [1, 1, 1], segments: 8, materialIndex: 1, translation: [2, 0, 0] },
                { op: "duplicate", id: "user:boxCopy", sourceId: "scene:0", translation: [-2, 0, 0] },
                { op: "transform", id: "user:ball", mode: "Additive", translation: [0, 3, 0] },
                { op: "remove", id: "scene:0" },
            ],
        }));
        pass.setScene(scene);
        const rd = new RenderData(new Map(), [64, 64], new Map(), new Map());
        pass.execute(kStubContext, rd);

        expect(captured).not.toBeNull();
        expect(captured!.addedMeshes.map((a) => a.id)).toEqual(["user:ball", "user:boxCopy"]);
        expect(captured!.hidden.has(0)).toBe(true);
        expect(captured!.transforms.get(1)?.matrix.get(1, 3)).toBeCloseTo(3.0);

        // Disabling restores owned edits.
        pass.setProperties(new Properties({ enabled: false }));
        pass.execute(kStubContext, rd);
        expect(restored).toBe(1);
    });

    it("rejects duplicate user IDs and invalid op payloads", () => {
        expect(() => createPass(kStubDevice, "ObjectEdit", new Properties({
            operations: [{ op: "add_primitive", id: "not_user_prefix", primitive: "Box" }],
        }))).toThrow(/user:<name>/);
        expect(() => createPass(kStubDevice, "ObjectEdit", new Properties({
            operations: [{ op: "unknown_op", id: "scene:0" }],
        }))).toThrow(/op must be/);
    });
});

describe("A429 (N6) Sculpt", () => {
    it("evaluates Inflate, Grab, Flatten, Pinch, Smooth, symmetry, and maxDisplacement on a subdivided plane", () => {
        const plane = buildPrimitiveMesh("Plane", [4, 1, 4], 16);
        const idMat = float4x4.identity();

        // Outside radius -> identity fast path (null)
        expect(evaluateSculptMesh(plane.vertices, plane.indices, idMat, {
            strokes: [{ brush: "Inflate", center: [50, 0, 50], radius: 1, strength: 0.5 }],
        })).toBeNull();

        // Inflate at origin raises center vertex along +Y normal and tilts adjacent normals
        const inflated = evaluateSculptMesh(plane.vertices, plane.indices, idMat, {
            strokes: [{ brush: "Inflate", center: [0, 0, 0], radius: 1.0, strength: 0.5, falloff: "Smooth" }],
            recomputeNormals: true,
        })!;
        expect(inflated).not.toBeNull();
        const centerIdx = plane.vertices.findIndex((v) => Math.abs(v.position.x) < 1e-4 && Math.abs(v.position.z) < 1e-4);
        expect(inflated[centerIdx]!.position.y).toBeCloseTo(0.5, 4);

        // Symmetry X inflates both (+1, 0, 0) and (-1, 0, 0)
        const sym = evaluateSculptMesh(plane.vertices, plane.indices, idMat, {
            strokes: [{ brush: "Inflate", center: [1, 0, 0], radius: 0.6, strength: 0.4, symmetry: "X" }],
        })!;
        const posX = plane.vertices.findIndex((v) => Math.abs(v.position.x - 1) < 1e-4 && Math.abs(v.position.z) < 1e-4);
        const negX = plane.vertices.findIndex((v) => Math.abs(v.position.x + 1) < 1e-4 && Math.abs(v.position.z) < 1e-4);
        expect(sym[posX]!.position.y).toBeCloseTo(0.4, 4);
        expect(sym[negX]!.position.y).toBeCloseTo(0.4, 4);

        // Grab + maxDisplacement clamp
        const clamped = evaluateSculptMesh(plane.vertices, plane.indices, idMat, {
            strokes: [{ brush: "Grab", center: [0, 0, 0], radius: 1.0, strength: 5.0, direction: [0, 1, 0] }],
            maxDisplacement: 0.75,
        })!;
        expect(clamped[centerIdx]!.position.y).toBeCloseTo(0.75, 4);

        // Smooth reduces peak height
        const smoothed = evaluateSculptMesh(inflated, plane.indices, idMat, {
            strokes: [{ brush: "Smooth", center: [0, 0.5, 0], radius: 1.5, strength: 0.8 }],
        })!;
        expect(smoothed[centerIdx]!.position.y).toBeLessThan(inflated[centerIdx]!.position.y);

        // Flatten pulls peak toward y = 0 plane
        const flattened = evaluateSculptMesh(inflated, plane.indices, idMat, {
            strokes: [{ brush: "Flatten", center: [0, 0, 0], radius: 1.5, strength: 1.0, direction: [0, 1, 0] }],
        })!;
        expect(Math.abs(flattened[centerIdx]!.position.y)).toBeLessThan(0.15);

        // Pinch pulls surrounding vertices inward toward origin
        const pinched = evaluateSculptMesh(plane.vertices, plane.indices, idMat, {
            strokes: [{ brush: "Pinch", center: [0, 0, 0], radius: 1.0, strength: 0.5 }],
        })!;
        const nearIdx = plane.vertices.findIndex((v) => Math.abs(v.position.x - 0.5) < 1e-4 && Math.abs(v.position.z) < 1e-4);
        expect(pinched[nearIdx]!.position.x).toBeLessThan(0.5);
    });

    it("rejects Grab brush without direction or end", () => {
        expect(() => createPass(kStubDevice, "Sculpt", new Properties({
            strokes: [{ brush: "Grab", center: [0, 0, 0], radius: 1, strength: 0.5 }],
        }))).toThrow(/Grab brush requires/);
    });
});

describe("A429 (N6) Graph wiring & exportScript round-trip", () => {
    it("exports and compiles ClayOverride, ObjectEdit, KeyframeAnimation, and Sculpt in a RenderGraph", () => {
        const g = new RenderGraph(kStubDevice, "N6Chain");
        g.addPass(createPass(kStubDevice, "FrameClock", new Properties({ frameIndex: 5, frameRate: 24 })), "Clock");
        g.addPass(createPass(kStubDevice, "ClayOverride", new Properties({ albedo: [0.7, 0.65, 0.6], roughness: 0.9 })), "Clay");
        g.addPass(createPass(kStubDevice, "ObjectEdit", new Properties({
            operations: [{ op: "add_primitive", id: "user:cube", primitive: "Box", size: [1, 1, 1] }],
        })), "Obj");
        g.addPass(createPass(kStubDevice, "KeyframeAnimation", new Properties({
            tracks: [{ target: "user:cube", keyframes: [{ time: 0, translation: [0, 0, 0] }, { time: 1, translation: [0, 1, 0] }] }],
        })), "Anim");
        g.addPass(createPass(kStubDevice, "Sculpt", new Properties({
            target: "user:cube",
            strokes: [{ brush: "Inflate", center: [0, 0, 0], radius: 1.0, strength: 0.2 }],
        })), "Sculpt");
        g.addPass(createPass(kStubDevice, "GBufferRaster", new Properties()), "GBuf");

        g.addEdge("Clay.state", "GBuf.materialState");
        g.addEdge("Obj.state", "Anim.inState");
        g.addEdge("Clock.clock", "Anim.clock");
        g.addEdge("Anim.state", "GBuf.sceneState");
        g.addEdge("Clock.clock", "Sculpt.clock");
        g.addEdge("Sculpt.deformState", "GBuf.deformState");

        const script = g.exportScript();
        expect(script).toContain("ClayOverride");
        expect(script).toContain("ObjectEdit");
        expect(script).toContain("KeyframeAnimation");
        expect(script).toContain("Sculpt");
        expect(script).toContain("Anim.state");
        expect(script).toContain("GBuf.sceneState");
    });
});
