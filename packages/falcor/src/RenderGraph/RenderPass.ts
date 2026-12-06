/**
 * Render pass base + plugin registry mirroring Falcor/RenderGraph/RenderPass.h
 * and the Plugin system (ES-module self-registration replaces DLL plugins).
 */

import type { OverlayDrawList } from "../Utils/UI/OverlayDrawList.js";
import type { Device } from "../Core/API/Device.js";
import type { RenderContext } from "../Core/API/RenderContext.js";
import { Texture } from "../Core/API/Texture.js";
import { Buffer } from "../Core/API/Buffer.js";
import type { Resource } from "../Core/API/Resource.js";
import type { ResourceFormat } from "../Core/API/Formats.js";
import { Properties } from "../Utils/Properties.js";
import { PluginManager } from "../Core/Plugin.js";
import { RenderPassReflection } from "./RenderPassReflection.js";
import type { Scene } from "../Scene/Scene.js";
import type { UIWidgets } from "./UIWidgets.js";
import { RuntimeError } from "../Core/Error.js";

import type { RenderTile, TileGroup } from "./TileGroup.js";

export interface PassExpansion {
    /** Import contract for a previously exported group. The live graph always uses the current layout. */
    previousLayout?(): PassExpansion;
    configure(connected: ReadonlySet<string>): void;
    passes: [string, RenderPass][];
    edges: [string, string][];
    inputs: Record<string, string[]>;
    outputs: Record<string, string>;
    group: TileGroup;
}

export interface CompileData {
    tileGroup?: TileGroup;
    /** Published properties of a producer in this graph. */
    passProperties?(name: string): Properties | undefined;
    /** Default output dimensions (mirrors RenderPassHelpers::IOSize default). */
    defaultTexDims: [number, number];
    /** Format given to Unknown-format outputs (mirrors CompileData::defaultTexFormat). */
    defaultTexFormat?: ResourceFormat;
    /**
     * Reflection of the resources connected to this pass's inputs, keyed by the
     * input field name (mirrors CompileData::connectedResources). Passes like
     * GaussianBlur shape their outputs from the incoming format/dimensions.
     */
    connectedResources?: RenderPassReflection;
    /** Source of an input on this pass or on a named upstream pass. External inputs retain resource identity. */
    inputSource?(field: string, pass?: string): { owner: string | Resource; type: string; field: string } | undefined;
}

/** Resource dictionary passed to execute (mirrors Falcor::RenderData). */
export class RenderData {
    constructor(
        private readonly resources: Map<string, Resource>,
        public readonly defaultTexDims: [number, number],
        /** Graph-wide key/value store (mirrors InternalDictionary; e.g. PRNG dimension). */
        public readonly dictionary: Map<string, unknown> = new Map(),
        /** Metadata shared by passes during only the current graph execution. */
        public readonly executionDictionary: Map<string, unknown> = new Map(),
        public readonly tile?: RenderTile,
    ) {}

    /** Falcor refresh flags are shared for this graph execution and begin clear next frame. */
    get refreshFlags(): RenderPassRefreshFlags {
        return (this.executionDictionary.get(kRenderPassRefreshFlags) as RenderPassRefreshFlags | undefined)
            ?? RenderPassRefreshFlags.None;
    }

    addRefreshFlags(flags: RenderPassRefreshFlags): void {
        this.executionDictionary.set(kRenderPassRefreshFlags, this.refreshFlags | flags);
    }

    /** Mirrors RenderData::getResource (textures and raw buffers). */
    getResource(name: string): Resource | undefined {
        return this.resources.get(name);
    }

    /** Mirrors RenderData::getTexture; undefined when unbound or a buffer field. */
    getTexture(name: string): Texture | undefined {
        const r = this.resources.get(name);
        return r instanceof Texture ? r : undefined;
    }

    /** Raw-buffer fields (Field.rawBuffer). */
    getBuffer(name: string): Buffer | undefined {
        const r = this.resources.get(name);
        return r instanceof Buffer ? r : undefined;
    }
}

/** Dictionary key: PRNG dimensions consumed upstream of a tracer (mirrors kRenderPassPRNGDimension). */
export const kRenderPassPRNGDimension = "prngDimension";
/** Dictionary key: the G-buffer's adjustShadingNormals, for passes that load its hits (kRenderPassGBufferAdjustShadingNormals). */
export const kRenderPassGBufferAdjustShadingNormals = "_gbufferAdjustShadingNormals";
/** Mirrors Falcor RenderPassStandardFlags.h. */
export const kRenderPassRefreshFlags = "_refreshFlags";

export enum RenderPassRefreshFlags {
    None = 0x0,
    LightingChanged = 0x1,
    RenderOptionsChanged = 0x2,
}

export abstract class RenderPass {
    expandGraph?(id: string, changed: () => void, imported?: ReadonlyMap<string, RenderPass>): PassExpansion;
    name = "";
    /** Registry type string, set by createPass (used by RenderGraph.exportScript). */
    type = "";
    /** Creation properties (exportScript fallback for passes without getProperties). */
    creationProps: Properties | null = null;

    constructor(public readonly device: Device) {}

    /** Python `desc`: the plugin description (§9: the web registry keeps none). */
    get desc(): string {
        return "";
    }
    /** Python `properties` / `getDictionary()`: the current properties (a Map, which Python subscripts like a dict). */
    get properties(): Map<string, unknown> {
        return new Map(Object.entries(this.getProperties().toJSON()));
    }
    getDictionary(): Map<string, unknown> {
        return this.properties;
    }
    /** Python `set_properties(dict)`. */
    set_properties(dict: unknown): void {
        const proxy = dict as { toJs?: (o: object) => unknown };
        const plain = typeof proxy?.toJs === "function" ? (proxy.toJs({ dict_converter: Object.fromEntries }) as Record<string, never>) : (dict as Record<string, never>);
        this.setProperties(new Properties(plain ?? {}));
    }

    /** Mirrors RenderPass::reflect. */
    /** Validate graph-scoped render controls before compilation or export. */
    validateGraph(_name: string): void {}

    abstract reflect(compileData: CompileData): RenderPassReflection;

    /** Mirrors RenderPass::execute. */
    abstract execute(ctx: RenderContext, renderData: RenderData): void;

    /** Mirrors RenderPass::compile (called when graph recompiles). */
    compile(_ctx: RenderContext, _compileData: CompileData): void {}

    /** Set by requestRecompile; the owning RenderGraph consumes it at the next execute. */
    recompileRequested = false;

    /** Mirrors RenderPass::requestRecompile: the graph recompiles before its next execute. */
    requestRecompile(): void {
        this.recompileRequested = true;
    }

    /**
     * Async initialization (asset loading etc.) — web divergence (docs §9):
     * native Falcor blocks on file IO in constructors. Awaited by RenderGraph.init().
     */
    async initAsync(): Promise<void> {}

    protected scene: Scene | null = null;

    /** Mirrors RenderPass::setScene. */
    setScene(scene: Scene | null): void {
        this.scene = scene;
    }

    setProperties(_props: Properties): void {}

    /** Mirrors RenderPass::onOptionsChange (global Settings options updated). */
    onOptionsChange(_options: Record<string, unknown>): void {}

    getProperties(): Properties {
        return new Properties();
    }

    /** Adds this pass's live controls to a UI panel (mirrors RenderPass::renderUI). */
    renderUI(_ui: UIWidgets): void {}

    /** Draws over the presented frame, even with the pass UI closed (mirrors RenderPass::renderOverlayUI). */
    renderOverlayUI(_drawList: OverlayDrawList): void {}
}

export type RenderPassFactory = (device: Device, props: Properties) => RenderPass;

/** RenderPass's plugin info (native RenderPass::PluginInfo). */
export interface RenderPassInfo {
    desc: string;
    /** Defaults to true. If false, later registrations using this recipe type throw. */
    replaceable?: boolean;
}

/** Mirrors the plugin registration done in each pass's registerPlugin(): a RenderPass class in the PluginManager. */
export function registerRenderPass(type: string, factory: RenderPassFactory, info: RenderPassInfo = { desc: "" }): void {
    PluginManager.instance().registerClass(RenderPass, type, info, factory, 0, info.replaceable);
}

/** Mirrors createPass() from the scripting API. */
export function createPass(device: Device, type: string, props: Properties | Record<string, unknown> = {}): RenderPass {
    const properties = props instanceof Properties ? props : new Properties(props as Record<string, never>);
    const pass = PluginManager.instance().createClass<RenderPassFactory>(RenderPass, type, device, properties);
    if (!pass) throw new RuntimeError(`Unknown render pass type '${type}'. Registered: ${getRegisteredRenderPasses().join(", ")}`);
    pass.name = type;
    pass.type = type;
    pass.creationProps = properties;
    return pass;
}

/**
 * Mirrors loadRenderPassLibrary / PluginManager::loadPlugin for the web: dynamically
 * imports a JS module whose top level calls registerRenderPass(); returns the pass
 * types it added. Native loads .dll/.so plugins from the plugins directory instead.
 */
export async function loadRenderPassLibrary(url: string): Promise<string[]> {
    return (await loadPluginLibrary(url)).renderPasses;
}

/**
 * Mirrors PluginManager::loadPlugin: imports a JS plugin module, which may register render passes and importers
 * (`registerRenderPass`, `registerImporter`); returns what it added.
 */
export async function loadPluginLibrary(url: string): Promise<{ renderPasses: string[]; importers: string[] }> {
    const { registerImporter, getRegisteredImporterExtensions } = await import("../Scene/Importer/ImporterRegistry.js");
    // Plugins may import the package or use this hook (blob:/data: modules can't resolve bare specifiers).
    (globalThis as { webFalcorPlugins?: unknown }).webFalcorPlugins = { registerRenderPass, registerImporter };
    const { before, after } = await PluginManager.instance().loadLibrary(
        () => import(/* @vite-ignore */ url),
        () => ({ renderPasses: getRegisteredRenderPasses(), importers: getRegisteredImporterExtensions() }),
    );
    return {
        renderPasses: after.renderPasses.filter((type) => !before.renderPasses.includes(type)),
        importers: after.importers.filter((ext) => !before.importers.includes(ext)),
    };
}

export function getRegisteredRenderPasses(): string[] {
    return PluginManager.instance().getInfos(RenderPass).map(([type]) => type);
}
