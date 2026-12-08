/**
 * D146 read-only `library/` generator and `card`/`skill` shortcuts (A463).
 *
 * Generates the project's read-only reference directory directly from the engine's
 * `V2R.catalog()` output:
 *   library/INDEX.md                       — compact stage-grouped node index
 *   library/TROUBLESHOOTING.md             — symptom -> fix table (adapted from eng/v2rh symptom-fix.md)
 *   library/cards/<Type>.txt               — per-node card (ports, defaults, D146 createPass example)
 *   library/template/README.md             — custom pass checklist for `graph_and_passes`
 *   library/template/ChannelMixExample.ts  — minimal TypeScript RenderPass template
 *   library/template/ChannelMixExample.cs.slang — minimal Slang compute shader template
 *
 * `card` and `skill` are thin read-only shortcuts over `library/`.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
import { skillNames } from "./guidance.mjs";
import { kDefaultDeniedNodeTypes } from "./scope.js";

/** One reflected I/O port entry from `V2R.catalog()`. */
export interface CatalogField {
    readonly name: string;
    readonly desc?: string;
    readonly io: string;
    readonly type?: string;
    readonly format?: string;
    readonly optional?: boolean;
    readonly persistent?: boolean;
    readonly w?: number;
    readonly h?: number;
}

/** One registered RenderPass entry from `V2R.catalog()`. */
export interface CatalogEntry {
    readonly type: string;
    readonly desc?: string;
    readonly params?: Readonly<Record<string, unknown>>;
    readonly fields?: readonly CatalogField[];
    readonly createError?: string;
    readonly paramsError?: string;
    readonly reflectError?: string;
}

/** Optional node-filtering policy (aligned with A461 `project.json` editableScope fields). */
export interface LibraryNodeFilter {
    readonly allowedNodeTypes?: readonly string[];
    readonly deniedNodeTypes?: readonly string[];
    /** Camera/geometry edit nodes are denied by default unless explicitly allowed per item. */
    readonly denyCameraGeometryByDefault?: boolean;
}

export type PassStage =
    | "geometry"
    | "scene_edit"
    | "lighting"
    | "shadow_ao"
    | "sky_volume"
    | "hdr_post"
    | "tone"
    | "npr_grade"
    | "aa"
    | "post"
    | "utility";

const kStageOrder: readonly PassStage[] = [
    "geometry",
    "scene_edit",
    "lighting",
    "shadow_ao",
    "sky_volume",
    "hdr_post",
    "tone",
    "npr_grade",
    "aa",
    "post",
    "utility",
];

const kStageLabels: Readonly<Record<PassStage, string>> = {
    geometry: "1. Geometry & V-Buffer",
    scene_edit: "2. Scene, Camera, Light & Material Edits",
    lighting: "3. Lighting & Path Tracing",
    shadow_ao: "4. Shadows, Visibility & AO",
    sky_volume: "5. Sky, Environment & Volumetrics",
    hdr_post: "6. HDR Post & Lens",
    tone: "7. Tone Mapping & Exposure",
    npr_grade: "8. Colour Grading & Stylisation (NPR)",
    aa: "9. Anti-Aliasing & Temporal",
    post: "10. Final Post-Processing",
    utility: "11. Utility & Compositing",
};

const kExplicitStage: Readonly<Record<string, PassStage>> = {
    GBufferRaster: "geometry",
    GBufferRT: "geometry",
    VBufferRaster: "geometry",
    VBufferRT: "geometry",
    FrameClock: "scene_edit",
    CameraEdit: "scene_edit",
    ObjectEdit: "scene_edit",
    LightEdit: "scene_edit",
    LightAnimation: "scene_edit",
    MaterialEdit: "scene_edit",
    ClayOverride: "scene_edit",
    KeyframeAnimation: "scene_edit",
    Sculpt: "scene_edit",
    WorldBend: "scene_edit",
    PhysicsMeshWriteback: "scene_edit",
    DeferredLighting: "lighting",
    ForwardAlphaBlend: "lighting",
    ForwardTranslucency: "lighting",
    PathTracer: "lighting",
    MinimalPathTracer: "lighting",
    WhittedRayTracer: "lighting",
    RTXDIPass: "lighting",
    AccumulatePass: "lighting",
    LocalSpecular: "lighting",
    SurfaceWetness: "lighting",
    CascadedShadowMap: "shadow_ao",
    ShadowVisibility: "shadow_ao",
    SkyVisibility: "shadow_ao",
    SSAO: "shadow_ao",
    SVGFPass: "shadow_ao",
    NRD: "shadow_ao",
    PhysicalSky: "sky_volume",
    EnvPrefilterPass: "sky_volume",
    EnvMapPass: "sky_volume",
    FroxelFog: "sky_volume",
    VolumetricClouds: "sky_volume",
    WaterSurface: "sky_volume",
    Bloom: "hdr_post",
    DepthOfField: "hdr_post",
    Dof: "hdr_post",
    MotionBlur: "hdr_post",
    ToneMapper: "tone",
    TonemapAces: "tone",
    TonemapFilmic: "tone",
    TonemapReinhard: "tone",
    Exposure: "tone",
    ColorBalance: "npr_grade",
    Curves: "npr_grade",
    Lut: "npr_grade",
    StyleShade: "npr_grade",
    Toon: "npr_grade",
    Posterise: "npr_grade",
    Palette: "npr_grade",
    Outline: "npr_grade",
    Xdog: "npr_grade",
    Sketch: "npr_grade",
    Gooch: "npr_grade",
    Halftone: "npr_grade",
    Hatching: "npr_grade",
    Kuwahara: "npr_grade",
    Painterly: "npr_grade",
    Watercolor: "npr_grade",
    Pixelate: "npr_grade",
    Dither: "npr_grade",
    FXAA: "aa",
    TAA: "aa",
    Vignette: "post",
    Grain: "post",
    ChromaticAberration: "post",
    Sharpen: "post",
    Blur: "post",
    GaussianBlur: "post",
    SimplePostFX: "post",
};

/** Classifies a registered RenderPass type into its pipeline stage. */
export function classifyPassStage(type: string): PassStage {
    const direct = kExplicitStage[type];
    if (direct) return direct;
    if (/^(GBuffer|VBuffer)/i.test(type)) return "geometry";
    if (/(Edit|Clock|Anim|Sculpt|Bend|Physics)/i.test(type)) return "scene_edit";
    if (/(PathTracer|Lighting|RayTracer|RTXDI|Forward)/i.test(type)) return "lighting";
    if (/(Shadow|Visibility|AO|SVGF|NRD)/i.test(type)) return "shadow_ao";
    if (/(Sky|Env|Fog|Cloud|Volume|Water)/i.test(type)) return "sky_volume";
    if (/(Tonemap|ToneMapper|Exposure)/i.test(type)) return "tone";
    if (/(Bloom|Dof|DepthOfField|MotionBlur)/i.test(type)) return "hdr_post";
    if (/(FXAA|TAA|Temporal)/i.test(type)) return "aa";
    if (/(Color|Lut|Curve|Toon|Outline|Sketch|Hatch|Halftone|Kuwahara|Paint|Pixel|Dither|Poster|Style|Gooch)/i.test(type)) {
        return "npr_grade";
    }
    if (/(Blur|Grain|Vignette|Sharpen|Chromatic|PostFX)/i.test(type)) return "post";
    return "utility";
}

/** Filters catalog entries according to allowed/denied node type rules. */
export function filterCatalogEntries(
    entries: readonly CatalogEntry[],
    filter?: LibraryNodeFilter,
): CatalogEntry[] {
    const allowed = filter?.allowedNodeTypes ? new Set(filter.allowedNodeTypes) : null;
    const denied = new Set(filter?.deniedNodeTypes ?? []);
    if (filter?.denyCameraGeometryByDefault !== false && !allowed) {
        for (const t of kDefaultDeniedNodeTypes) {
            denied.add(t);
        }
    }
    // If allowedNodeTypes explicitly includes a default-denied node, honor the explicit allowlist.
    return entries
        .filter((e) => !e.createError)
        .filter((e) => (allowed ? allowed.has(e.type) : true))
        .filter((e) => !denied.has(e.type))
        .sort((a, b) => a.type.localeCompare(b.type));
}

function splitPorts(fields: readonly CatalogField[] | undefined): { inputs: CatalogField[]; outputs: CatalogField[] } {
    const inputs: CatalogField[] = [];
    const outputs: CatalogField[] = [];
    for (const f of fields ?? []) {
        const parts = f.io.split("+");
        if (parts.includes("in")) inputs.push(f);
        if (parts.includes("out")) outputs.push(f);
    }
    return { inputs, outputs };
}

function formatParamType(val: unknown): string {
    if (typeof val === "boolean") return "bool";
    if (typeof val === "number") return Number.isInteger(val) ? "int/float" : "float";
    if (typeof val === "string") return "string";
    if (Array.isArray(val)) return `array[${val.length}]`;
    if (val === null) return "null";
    return typeof val;
}

/** Formats one compact per-node card (adapted from eng/v2rh/cards_view/*.txt, D146 TS API). */
export function formatNodeCard(entry: CatalogEntry): string {
    const stage = classifyPassStage(entry.type);
    const { inputs, outputs } = splitPorts(entry.fields);
    const lines: string[] = [];
    lines.push(`${entry.type}  (stage: ${stage})`);
    if (entry.desc) lines.push(entry.desc);

    const inList = inputs.length > 0
        ? inputs.map((f) => `${f.name}${f.optional ? "?" : ""}`).join(", ")
        : "(none)";
    const outList = outputs.length > 0
        ? outputs.map((f) => f.name).join(", ")
        : "(none)";
    lines.push(`inputs: ${inList}   (? = optional)`);
    lines.push(`outputs: ${outList}`);

    const paramEntries = Object.entries(entry.params ?? {});
    if (paramEntries.length > 0) {
        lines.push("params:");
        for (const [k, v] of paramEntries) {
            lines.push(`  ${k}: ${formatParamType(v)} = ${JSON.stringify(v)}`);
        }
    } else {
        lines.push("params: (none)");
    }

    // D146 TypeScript usage snippet (no JSON-IR).
    const sampleParams = Object.fromEntries(paramEntries.slice(0, 4));
    const paramsLiteral = paramEntries.length > 0 ? `, ${JSON.stringify(sampleParams)}` : "";
    lines.push("example (graph.ts):");
    lines.push(`  g.addPass(createPass(ctx.device, ${JSON.stringify(entry.type)}${paramsLiteral}), "P");`);
    for (const f of inputs.filter((p) => !p.optional).slice(0, 3)) {
        lines.push(`  g.addEdge("<Upstream>.${f.name}", "P.${f.name}");`);
    }
    if (outputs.length > 0) {
        lines.push(`  // output port: "P.${outputs[0]!.name}"`);
    }
    return `${lines.join("\n")}\n`;
}

/** Formats the compact stage-grouped `library/INDEX.md`. */
export function formatLibraryIndex(entries: readonly CatalogEntry[]): string {
    const byStage = new Map<PassStage, CatalogEntry[]>();
    for (const s of kStageOrder) byStage.set(s, []);
    for (const e of entries) {
        byStage.get(classifyPassStage(e.type))!.push(e);
    }

    const lines: string[] = [
        "# Render Pass Library Index",
        "",
        "Read-only index generated from the engine `catalog()`. Read a node's full card with",
        "`card <Type>` or `read library/cards/<Type>.txt` before wiring it in `graph.ts`.",
        "Optional inputs are marked `?`.",
        "",
    ];

    for (const stage of kStageOrder) {
        const list = byStage.get(stage)!;
        if (list.length === 0) continue;
        lines.push(`## ${kStageLabels[stage]}`);
        lines.push("");
        for (const e of list) {
            const { inputs, outputs } = splitPorts(e.fields);
            const inStr = inputs.map((f) => `${f.name}${f.optional ? "?" : ""}`).join(", ") || "-";
            const outStr = outputs.map((f) => f.name).join(", ") || "-";
            const desc = (e.desc ?? "").split("\n")[0]?.trim();
            lines.push(`- **${e.type}**: \`in(${inStr}) -> out(${outStr})\`${desc ? ` — ${desc}` : ""}`);
        }
        lines.push("");
    }
    return `${lines.join("\n")}\n`;
}

/** D146 troubleshooting guide (adapted from eng/v2rh/skills/packs/symptom-fix.md; JSON-IR removed). */
export const kTroubleshootingDoc = `# Troubleshooting (Symptom -> Fix)

## Rendered images

| Symptom | First thing to check |
|---|---|
| Output unchanged from starting graph | Your new pass is not on the path to \`g.markOutput(...)\`; verify edges and output port |
| Black image | Missing lighting pass, raw geometry buffer marked as output, or exposure far too low |
| White / blown-out image | Two tone mappers chained, exposure too high, or additive blend too strong |
| Right structure, wrong brightness | Adjust \`ToneMapper.exposureCompensation\` or light intensity first |
| Right brightness, wrong colours | Place colour grading (\`ColorBalance\`, \`Curves\`, \`Lut\`) *after* tone mapping |
| Hard vs missing shadows | Check \`DeferredLighting.shadowMode\` and \`CascadedShadowMap\` edges |
| Missing soft indirect light | Use \`PathTracer\` + \`AccumulatePass\` or wire \`SkyVisibility\` into \`DeferredLighting\` |
| Noisy / grainy image | Path-traced or grain passes vary by sample count; judge structure and tone, not pixel noise |
| NaN / Inf reported in \`run.json\` or \`look\` | Division by zero, \`log\`/\`pow\` of a negative number, or uninitialised shader variable |
| Constant / flat image | Custom pass output not written, missing bounds check, or disconnected input texture |

## Graph & tool errors

| Error | Cause & fix |
|---|---|
| Write rejected on \`scene/\`, \`refs/\`, \`artifacts/\`, \`library/\`, \`project.json\` | Those paths are read-only; edit only \`graph.ts\` (and \`passes/\` in \`graph_and_passes\` scope) |
| Unknown port or unconnected required input | Read \`library/cards/<Type>.txt\` (or \`card <Type>\`); every input without \`?\` must be connected |
| Cycle in render graph | Data flows forward only; remove edges from later passes back to earlier ones |
| \`params_only\` topology violation | Do not add, remove, rename, or rewire passes/edges in \`params_only\` scope; only edit allowed parameters |
| Disallowed node type | Node is blocked by \`allowedNodeTypes\` / \`deniedNodeTypes\` (e.g. \`CameraEdit\`, \`ObjectEdit\`) |
| Disallowed import in \`graph.ts\` or \`passes/\` | Import only \`@web-falcor/falcor\`, \`@web-falcor/render-passes\`, or local \`./passes/<Name>.js\` / \`./<Name>.cs.slang?raw\` |
| \`embedded numeric literal count ... exceeds budget\` | Replace hardcoded arrays/patches with compact procedural shader logic or parameters |
| Slang compile or GPU runtime error | Check \`run.json\` \`errors\`; verify \`cbuffer CB\` field names and \`gSrc\`/\`gDst\` names match \`root[...]\` bindings |
`;

/** Minimal custom pass README for `library/template/README.md` (adapted from eng/v2rh l3-new-pass.md). */
export const kTemplateReadme = `# Custom Render Pass Template (\`graph_and_passes\`)

Use this template when the effect cannot be built from existing library nodes and \`project.json\`
has \`editableScope.mode === "graph_and_passes"\`.

## Rules

1. Create two files under \`passes/\`: \`passes/<Type>.ts\` and \`passes/<Type>.cs.slang\`.
2. Choose a new \`<Type>\` name that does not collide with any registered library pass.
3. Import only \`@web-falcor/falcor\`, \`@web-falcor/render-passes\`, and your own shader
   (\`./<Type>.cs.slang?raw\`).
4. Call \`registerRenderPass("<Type>", ...)\` once, or export the class and instantiate it directly in \`graph.ts\`.
5. Declare every input/output port in \`reflect()\`, bind every \`cbuffer CB\` field and texture in
   \`execute()\`, and keep the \`if (any(pixel >= frameDim)) return;\` guard in the compute shader.
6. Rename the class, filenames, \`kShaderPath\`, and registered name together.

## Wiring in \`graph.ts\`

\`\`\`ts
import "./passes/MyEffect.js";
// ...
g.addPass(createPass(ctx.device, "MyEffect", { amount: 0.8, mode: "Matrix" }), "FX");
g.addEdge("TM.dst", "FX.src");
g.markOutput("FX.dst");
\`\`\`
`;

/** Minimal TypeScript RenderPass template (adapted from eng/v2rh/skills/templates/ChannelMixExample.ts). */
export const kTemplateTs = `/// <reference types="vite/client" />
/**
 * ChannelMixExample: minimal D146 custom RenderPass template (passes/<Type>.ts + passes/<Type>.cs.slang).
 * Rename the class, filenames, shader path, and registerRenderPass name together.
 *
 * Inputs : src (linear or display colour).
 * Outputs: dst (RGBA32Float, frame size).
 */
import {
    ComputePass,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
} from "@web-falcor/falcor";

import kShaderSource from "./ChannelMixExample.cs.slang?raw";

const kShaderPath = "Plugins/ChannelMixExample/ChannelMixExample.cs.slang";

export enum MixMode {
    Matrix = 0,
    Luminance = 1,
}

export class ChannelMixExample extends RenderPass {
    private mAmount = 1;
    private mMode = MixMode.Matrix;
    private mPass: ComputePass | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        this.mAmount = Math.min(1, Math.max(0, props.get("amount", this.mAmount)));
        const modeName = props.get("mode", MixMode[this.mMode]);
        this.mMode = MixMode[modeName as keyof typeof MixMode] ?? MixMode.Matrix;
    }

    override getProperties(): Properties {
        return new Properties({ amount: this.mAmount, mode: MixMode[this.mMode] });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflection = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflection.addInput("src", "Input colour").bindFlags(ResourceBindFlags.ShaderResource);
        reflection
            .addOutput("dst", "Mixed colour")
            .texture2D(width, height)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource);
        return reflection;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const src = renderData.getTexture("src");
        const dst = renderData.getTexture("dst");
        if (!src || !dst) return;

        this.mPass ??= ComputePass.create(this.device, {
            modules: [{ sources: [{ string: kShaderSource, path: kShaderPath }] }],
        });
        const root = this.mPass.getRootVar();
        root["CB"]["frameDim"] = [dst.width, dst.height];
        root["CB"]["amount"] = this.mAmount;
        root["CB"]["mode"] = this.mMode;
        root["gSrc"] = src;
        root["gDst"] = dst;
        this.mPass.execute(ctx, dst.width, dst.height);
    }
}

registerRenderPass("ChannelMixExample", (device, props) => new ChannelMixExample(device, props), {
    desc: "Minimal 3x3 channel mix template",
});
`;

/** Minimal Slang compute shader template (adapted from eng/v2rh/skills/templates/ChannelMixExample.cs.slang). */
export const kTemplateSlang = `/** ChannelMixExample.cs.slang: per-pixel 3x3 channel mix of gSrc into gDst, blended by amount. */

static const uint kModeMatrix = 0;
static const uint kModeLuminance = 1;
static const float3 kLuminanceWeights = float3(0.2126f, 0.7152f, 0.0722f);

cbuffer CB
{
    uint2 frameDim;
    float amount;
    uint mode;
}

Texture2D<float4> gSrc;
RWTexture2D<float4> gDst;

float3 mixChannels(float3 color)
{
    const float3x3 mixMatrix = float3x3(
        0.90f, 0.08f, 0.02f,
        0.05f, 0.90f, 0.05f,
        0.02f, 0.08f, 0.90f);
    return mul(mixMatrix, color);
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID)
{
    const uint2 pixel = dispatchThreadId.xy;
    if (any(pixel >= frameDim)) return;

    const float4 color = gSrc[pixel];
    const float3 mixed = mode == kModeLuminance ? dot(color.rgb, kLuminanceWeights).xxx : mixChannels(color.rgb);
    gDst[pixel] = float4(lerp(color.rgb, mixed, amount), color.a);
}
`;

export interface GeneratedLibrarySummary {
    readonly libraryDir: string;
    readonly cardCount: number;
    readonly nodeTypes: readonly string[];
    readonly files: readonly string[];
}

// Source discovery is confined to the two public engine source trees.
const kSourceRoots = ["../../packages/render-passes/src/", "../../packages/falcor/src/"];

function indexPassSources(): Map<string, string> {
    const byType = new Map<string, string>();
    const ambiguous = new Set<string>();
    const walk = (dir: string) => {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
            const path = resolve(dir, entry.name);
            if (entry.isDirectory()) walk(path);
            if (!entry.isFile() || !entry.name.endsWith(".ts")) continue;
            const source = readFileSync(path, "utf8");
            for (const [, literal, variable] of source.matchAll(/\bregisterRenderPass\(\s*(?:["'](\w+)["']|(\w+))\s*,/g)) {
                const type = literal ?? source.match(new RegExp(`\\bconst ${variable}\\s*=\\s*["'](\\w+)["']`))?.[1];
                if (!type) continue;
                if (byType.has(type) && byType.get(type) !== source) ambiguous.add(type);
                byType.set(type, source);
            }
        }
    };
    for (const root of kSourceRoots) walk(fileURLToPath(new URL(root, import.meta.url)));
    for (const type of ambiguous) byType.delete(type);
    return byType;
}

// Scan only library payloads at generation. Do not copy item files into this directory.
function checkLibraryPayload(content: string): void {
    if (/(?:^|[/"'` ])[\w.-]*(?:held[-_]?out[-_]?refs|v2r_heldout_manifests)(?:[/"'` ]|$)|(?:fx[\\/]private|graph\.ir\.json)/im.test(content)) {
        throw new Error("Generated library contains a private or legacy workspace reference.");
    }
}

/**
 * Generates the read-only `library/` directory under `projectDir` from `V2R.catalog()` entries.
 * Removes stale card files so `library/cards/` always mirrors the filtered catalog exactly.
 */
export function generateLibrary(
    projectDir: string,
    catalogEntries: readonly CatalogEntry[],
    filter?: LibraryNodeFilter,
): GeneratedLibrarySummary {
    const libraryDir = resolve(projectDir, "library");
    const cardsDir = resolve(libraryDir, "cards");
    const sourcesDir = resolve(libraryDir, "sources");
    const skillsDir = resolve(libraryDir, "skills");
    const templateDir = resolve(libraryDir, "template");
    if (existsSync(cardsDir)) rmSync(cardsDir, { recursive: true, force: true });
    rmSync(sourcesDir, { recursive: true, force: true });
    rmSync(skillsDir, { recursive: true, force: true });
    mkdirSync(cardsDir, { recursive: true });
    mkdirSync(sourcesDir, { recursive: true });
    mkdirSync(skillsDir, { recursive: true });
    mkdirSync(templateDir, { recursive: true });

    const filtered = filterCatalogEntries(catalogEntries, filter);
    const files: string[] = [];

    const payloads = new Map<string, string>();
    const writeRel = (rel: string, content: string) => payloads.set(rel, content);

    writeRel("library/INDEX.md", formatLibraryIndex(filtered));
    writeRel("library/TROUBLESHOOTING.md", kTroubleshootingDoc);
    writeRel("library/template/README.md", kTemplateReadme);
    writeRel("library/template/ChannelMixExample.ts", kTemplateTs);
    writeRel("library/template/ChannelMixExample.cs.slang", kTemplateSlang);

    for (const name of skillNames) {
        writeRel(`library/skills/${name}.md`, readFileSync(new URL(`./skills/${name}.md`, import.meta.url), "utf8"));
    }
    const sources = indexPassSources();
    for (const entry of filtered) {
        writeRel(`library/cards/${entry.type}.txt`, formatNodeCard(entry));
        const source = sources.get(entry.type);
        if (source !== undefined) writeRel(`library/sources/${entry.type}.ts`, source);
    }
    for (const content of payloads.values()) checkLibraryPayload(content);
    for (const [rel, content] of payloads) {
        writeFileSync(resolve(projectDir, rel), content, "utf8");
        files.push(rel);
    }

    return {
        libraryDir: "library",
        cardCount: filtered.length,
        nodeTypes: filtered.map((e) => e.type),
        files,
    };
}

export interface CardShortcutResult {
    readonly ok: boolean;
    readonly type: string;
    readonly path?: string;
    readonly content?: string;
    readonly error?: string;
}

/** Thin `card <Type>` shortcut reading directly from `library/cards/<Type>.txt`. */
export function readCardShortcut(projectDir: string, passType: string): CardShortcutResult {
    const clean = passType.trim();
    if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(clean)) {
        return { ok: false, type: clean, error: `Invalid pass type name '${passType}'.` };
    }
    const rel = `library/cards/${clean}.txt`;
    const abs = resolve(projectDir, rel);
    if (!existsSync(abs)) {
        return {
            ok: false,
            type: clean,
            error: `No card found at '${rel}'. Check 'library/INDEX.md' for available node types.`,
        };
    }
    return { ok: true, type: clean, path: rel, content: readFileSync(abs, "utf8") };
}

export interface SkillShortcutResult {
    readonly ok: boolean;
    readonly name?: string;
    readonly available?: readonly string[];
    readonly path?: string;
    readonly content?: string;
    readonly error?: string;
}

const kSkillMap: Readonly<Record<string, string>> = {
    ...Object.fromEntries(skillNames.map((name) => [name, `library/skills/${name}.md`])),
    index: "library/INDEX.md",
    troubleshooting: "library/TROUBLESHOOTING.md",
    template: "library/template/README.md",
    "template-ts": "library/template/ChannelMixExample.ts",
    "template-slang": "library/template/ChannelMixExample.cs.slang",
};

/** Thin `skill [name]` shortcut listing or reading docs from `library/`. */
export function readSkillShortcut(projectDir: string, name?: string): SkillShortcutResult {
    const available = Object.entries(kSkillMap)
        .filter(([, rel]) => existsSync(resolve(projectDir, rel)))
        .map(([k]) => k);

    if (!name || !name.trim()) {
        const cardsDir = resolve(projectDir, "library/cards");
        const cardCount = existsSync(cardsDir)
            ? readdirSync(cardsDir).filter((f) => f.endsWith(".txt")).length
            : 0;
        return {
            ok: true,
            available,
            content: `Available library shortcuts: ${available.join(", ") || "(library/ not generated)"} (${cardCount} node cards under library/cards/).`,
        };
    }
    const key = name.trim().toLowerCase();
    const rel = kSkillMap[key];
    if (!rel) {
        return {
            ok: false,
            name: key,
            available,
            error: `Unknown skill '${name}'. Available: ${available.join(", ")}.`,
        };
    }
    const abs = resolve(projectDir, rel);
    if (!existsSync(abs)) {
        return { ok: false, name: key, available, error: `Library file '${rel}' not found.` };
    }
    return { ok: true, name: key, path: rel, content: readFileSync(abs, "utf8") };
}
