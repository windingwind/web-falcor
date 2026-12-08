/**
 * EnvMapPass (A369 / A212): first-class HDRI / environment render-graph node.
 *
 * Mirrors Cycles' World `ShaderNodeTexEnvironment` + `Mapping` + `Background` node contract:
 *  - Reads either an optional incoming lat-long Texture2D (`envIn`) or `Scene.envMap` (falling back
 *    to `backgroundColor` when neither is bound).
 *  - Applies graph-driven `intensity`, `tint`, and `rotation` (XYZ degrees, matching `EnvMap.setRotation`).
 *  - Outputs:
 *      - `env` (optional Texture2D, `envWidth` x `envWidth/2`, equirectangular lat-long): feeds
 *        `EnvPrefilterPass.envMap`, `DeferredLighting.envMap`, or `ProceduralNightSky.envIn`.
 *      - `dst` (optional Texture2D, screen-sized RGBA32Float): camera-view HDRI background composited
 *        behind scene geometry (`posW.w == 0`).
 */

import {
    AssetResolver,
    ComputePass,
    EnvMap,
    FieldFlags,
    FieldType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    RuntimeError,
    Sampler,
    TextureAddressingMode,
    TextureFilteringMode,
    inverse,
    matrixFromRotationXYZ,
    mulMat,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";
import { addTexInput, dummyTexture } from "../Stylize/StyleCommon.js";
import {
    defaultEnvTextureFormat,
    isSupportedEnvTextureFormat,
    validateEnvTextureField,
    validateEnvTextureResource,
} from "../RasterLighting/EnvPrefilterPass.js";

const kShaderFile = "RenderPasses/Sky/EnvMapPass.cs.slang";
export const kDefaultEnvMapPassWidth = 256;
const kMinEnvWidth = 32;
const kMaxEnvWidth = 2048;

export interface EnvMapPassParams {
    intensity: number;
    tint: [number, number, number];
    /** Rotation in degrees around X, Y, Z (same convention as EnvMap.setRotation). */
    rotation: [number, number, number];
    /** Fallback constant sky radiance when neither `envIn` nor `Scene.envMap` is present. */
    backgroundColor: [number, number, number];
    envWidth: number;
    /** Optional HDRI file path (.hdr / .exr) loaded via AssetResolver + EnvMap.createFromUrl (overridden by `envIn`). */
    envFile?: string;
}

export const kDefaultEnvMapPass: EnvMapPassParams = {
    intensity: 1,
    tint: [1, 1, 1],
    rotation: [0, 0, 0],
    backgroundColor: [0, 0, 0],
    envWidth: kDefaultEnvMapPassWidth,
};

const norm3 = (v: readonly number[]): [number, number, number] => {
    const l = Math.hypot(v[0]!, v[1]!, v[2]!) || 1;
    return [v[0]! / l, v[1]! / l, v[2]! / l];
};

const rad = (deg: number) => (deg * Math.PI) / 180;

export class EnvMapPass extends RenderPass {
    private p: EnvMapPassParams = {
        intensity: kDefaultEnvMapPass.intensity,
        tint: [...kDefaultEnvMapPass.tint],
        rotation: [...kDefaultEnvMapPass.rotation],
        backgroundColor: [...kDefaultEnvMapPass.backgroundColor],
        envWidth: kDefaultEnvMapPass.envWidth,
    };
    private screenPass: ComputePass | null = null;
    private envPass: ComputePass | null = null;
    private sampler: Sampler | null = null;
    private mEnvFile = "";
    private mLoadedEnv: EnvMap | null = null;
    private mLoadedEnvFile = "";
    private mReady = false;
    private mReloadChain: Promise<void> = Promise.resolve();
    /** Resolves when an asynchronous envFile reload triggered by setProperties() finishes. */
    reloadPromise: Promise<void> = Promise.resolve();
    /** Last reload error for the active envFile, if any. */
    lastReloadError: Error | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    get params(): EnvMapPassParams {
        return {
            intensity: this.p.intensity,
            tint: [...this.p.tint],
            rotation: [...this.p.rotation],
            backgroundColor: [...this.p.backgroundColor],
            envWidth: this.p.envWidth,
        };
    }

    override getProperties(): Properties {
        return new Properties({
            intensity: this.p.intensity,
            tint: [...this.p.tint],
            rotation: [...this.p.rotation],
            backgroundColor: [...this.p.backgroundColor],
            ...(this.p.envWidth !== kDefaultEnvMapPassWidth ? { envWidth: this.p.envWidth } : {}),
            ...(this.mEnvFile ? { envFile: this.mEnvFile } : {}),
        });
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader("EnvMapPass", props);
        const intensity = reader.number("intensity", this.p.intensity, 0, Infinity);
        const tint = reader.vector3("tint", this.p.tint, 0, Infinity);
        const rotation = reader.vector3("rotation", this.p.rotation, -Infinity, Infinity);
        const backgroundColor = reader.vector3("backgroundColor", this.p.backgroundColor, 0, Infinity);
        const envWidth = reader.integer("envWidth", this.p.envWidth, kMinEnvWidth, kMaxEnvWidth);
        if ((envWidth & 1) !== 0) {
            throw new Error(`EnvMapPass: envWidth must be an even integer in [${kMinEnvWidth}, ${kMaxEnvWidth}] (got ${envWidth})`);
        }
        const envFile = reader.structured("envFile", this.mEnvFile, (value) => {
            if (typeof value !== "string") throw new Error("EnvMapPass: envFile must be a string");
            return value;
        });
        reader.rejectUnknown();
        const envSizeChanged = envWidth !== this.p.envWidth;
        const envFileChanged = envFile !== this.mEnvFile;
        this.p = { intensity, tint, rotation, backgroundColor, envWidth };
        this.mEnvFile = envFile;
        if (envFileChanged) {
            this.mLoadedEnv = null;
            this.mLoadedEnvFile = "";
            this.lastReloadError = null;
            if (!envFile) {
                this.reloadPromise = Promise.resolve();
            } else if (this.mReady) {
                const target = envFile;
                const job = this.mReloadChain.then(async () => {
                    if (this.mEnvFile !== target) return;
                    await this.loadEnvFile(target);
                });
                this.mReloadChain = job.catch(() => {});
                this.reloadPromise = job;
            }
        }
        if (envSizeChanged) this.requestRecompile();
    }

    override async initAsync(): Promise<void> {
        this.mReady = true;
        if (!this.mEnvFile) {
            this.mLoadedEnv = null;
            this.mLoadedEnvFile = "";
            this.lastReloadError = null;
            return;
        }
        if (this.mLoadedEnv && this.mLoadedEnvFile === this.mEnvFile) return;
        await this.loadEnvFile(this.mEnvFile);
    }

    /** Backwards-compatible alias for initAsync(). */
    async init(): Promise<void> {
        return this.initAsync();
    }

    private async loadEnvFile(filename: string): Promise<void> {
        try {
            const resolved = await AssetResolver.getDefaultResolver().resolvePath(filename);
            const url = resolved || filename;
            const loaded = await EnvMap.createFromUrl(this.device, url);
            if (this.mEnvFile !== filename) return;
            this.mLoadedEnv = loaded;
            this.mLoadedEnvFile = filename;
            this.lastReloadError = null;
        } catch (err) {
            const wrapped = new RuntimeError(`EnvMapPass: failed to load envFile '${filename}': ${(err as Error).message}`);
            if (this.mEnvFile === filename) {
                this.mLoadedEnv = null;
                this.mLoadedEnvFile = "";
                this.lastReloadError = wrapped;
            }
            throw wrapped;
        }
    }

    override renderUI(ui: UIWidgets): void {
        ui.slider("Intensity", this.p.intensity, 0, 10, 0.01, (v) => (this.p.intensity = v));
        ui.slider("Rotation Y (deg)", this.p.rotation[1], -180, 180, 1, (v) => (this.p.rotation[1] = v));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        const envFmt = defaultEnvTextureFormat(this.device);
        const connEnvIn = compileData.connectedResources?.getField("envIn");
        const inFmt = connEnvIn && isSupportedEnvTextureFormat(connEnvIn.format_, this.device) ? connEnvIn.format_ : envFmt;
        addTexInput(r, "color", "Scene color (optional)", true);
        addTexInput(r, "posW", "World position, w = 0 marks background (optional)", true);
        r.addInput("cameraState", "Optional CameraEdit / CameraShake / DollyZoom ordering dependency")
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addInput("envIn", "Optional lat-long HDRI input (overrides envFile and Scene.envMap)")
            .texture2D(0, 0, 1, 0)
            .format(inFmt)
            .bindFlags(ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("dst", "Camera-view HDRI background behind scene geometry")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        r.addOutput("env", "Transformed equirectangular lat-long environment map (feeds EnvPrefilterPass.envMap)")
            .texture2D(this.p.envWidth, Math.max(1, this.p.envWidth >> 1))
            .format(envFmt)
            .bindFlags(ResourceBindFlags.UnorderedAccess | ResourceBindFlags.ShaderResource)
            .flags(FieldFlags.Optional);
        return r;
    }

    override compile(_ctx: RenderContext, compileData: CompileData): void {
        validateEnvTextureField(
            "EnvMapPass",
            "envIn",
            compileData.connectedResources?.getField("envIn"),
            FieldType.Texture2D,
            this.device,
        );
    }

    override execute(ctx: RenderContext, rd: RenderData): void {
        const dst = rd.getTexture("dst");
        const envOut = rd.getTexture("env");
        if (!dst && !envOut) return;

        const color = rd.getTexture("color");
        const posW = rd.getTexture("posW");
        const envIn = rd.getTexture("envIn");
        validateEnvTextureResource("EnvMapPass", "envIn", envIn, ResourceType.Texture2D, this.device);

        let fileEnv: EnvMap | null = null;
        if (!envIn && this.mEnvFile) {
            if (this.lastReloadError) throw this.lastReloadError;
            if (!this.mLoadedEnv || this.mLoadedEnvFile !== this.mEnvFile) {
                throw new RuntimeError(
                    `EnvMapPass: envFile '${this.mEnvFile}' is not loaded yet (await graph.init() or pass.reloadPromise)`,
                );
            }
            fileEnv = this.mLoadedEnv;
        }
        const sceneEnv = envIn || fileEnv ? null : (this.scene?.getEnvMap() ?? null);
        const activeEnv = fileEnv ?? sceneEnv;
        const sourceTex = envIn ?? activeEnv?.texture ?? null;

        // Compose world -> env-local rotation: pass rotation applied in world space, then activeEnv's own rotation.
        const invPass = inverse(matrixFromRotationXYZ(rad(this.p.rotation[0]), rad(this.p.rotation[1]), rad(this.p.rotation[2])));
        const invMat = activeEnv
            ? mulMat(inverse(matrixFromRotationXYZ(rad(activeEnv.rotationDeg[0]), rad(activeEnv.rotationDeg[1]), rad(activeEnv.rotationDeg[2]))), invPass)
            : invPass;
        const m = invMat.toArray();
        const scale = this.p.intensity * (activeEnv ? activeEnv.intensity : 1);
        const tint: [number, number, number] = [
            scale * this.p.tint[0] * (activeEnv ? activeEnv.tint[0] : 1),
            scale * this.p.tint[1] * (activeEnv ? activeEnv.tint[1] : 1),
            scale * this.p.tint[2] * (activeEnv ? activeEnv.tint[2] : 1),
        ];

        this.sampler ??= new Sampler(this.device, {
            magFilter: TextureFilteringMode.Linear,
            minFilter: TextureFilteringMode.Linear,
            mipFilter: TextureFilteringMode.Linear,
            addressModeU: TextureAddressingMode.Wrap,
            addressModeV: TextureAddressingMode.Clamp,
            addressModeW: TextureAddressingMode.Clamp,
        });

        const bindCommon = (root: ReturnType<ComputePass["getRootVar"]>, cb: ReturnType<ComputePass["getRootVar"]>) => {
            cb["gHasEnv"] = sourceTex ? 1 : 0;
            cb["gInvRow0"] = [m[0]!, m[1]!, m[2]!, 0];
            cb["gInvRow1"] = [m[4]!, m[5]!, m[6]!, 0];
            cb["gInvRow2"] = [m[8]!, m[9]!, m[10]!, 0];
            cb["gScaleTint"] = [tint[0], tint[1], tint[2], 0];
            cb["gBgColor"] = [...this.p.backgroundColor, 0];
            root["gEnvTex"] = sourceTex ?? dummyTexture(this.device);
            root["gEnvSampler"] = this.sampler!;
        };

        if (dst) {
            // Dedicated ComputePass (own constant buffer) so simultaneous dst + env dispatches in one encoder never alias.
            const pass = (this.screenPass ??= ComputePass.create(this.device, { path: kShaderFile }));
            const root = pass.getRootVar();
            const W = dst.width, H = dst.height;
            let fwd: [number, number, number] = [0, 0, -1];
            let up: [number, number, number] = [0, 1, 0];
            let tanY = Math.tan(Math.PI / 8);
            let aspect = W / H;
            if (this.scene) {
                const cam = this.scene.camera;
                const cp = cam.getPosition(), ct = cam.getTarget(), cu = cam.getUpVector();
                fwd = norm3([ct.x - cp.x, ct.y - cp.y, ct.z - cp.z]);
                up = [cu.x, cu.y, cu.z];
                tanY = Math.tan(0.5 * cam.getFovY());
                aspect = cam.getAspectRatio();
            }
            const right = norm3([fwd[1] * up[2] - fwd[2] * up[1], fwd[2] * up[0] - fwd[0] * up[2], fwd[0] * up[1] - fwd[1] * up[0]]);
            const trueUp = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
            const cb = root["CB"]!;
            cb["gFrameDim"] = [W, H];
            cb["gHasColor"] = color ? 1 : 0;
            cb["gHasPos"] = posW ? 1 : 0;
            cb["gMode"] = 0;
            cb["gCamRight"] = [right[0] * tanY * aspect, right[1] * tanY * aspect, right[2] * tanY * aspect, 0];
            cb["gCamUp"] = [trueUp[0]! * tanY, trueUp[1]! * tanY, trueUp[2]! * tanY, 0];
            cb["gCamFwd"] = [fwd[0], fwd[1], fwd[2], 0];
            bindCommon(root, cb);
            root["gColor"] = color ?? dummyTexture(this.device);
            root["gPosW"] = posW ?? dummyTexture(this.device);
            root["gDst"] = dst;
            pass.execute(ctx, W, H);
        }

        if (envOut) {
            const pass = (this.envPass ??= ComputePass.create(this.device, { path: kShaderFile }));
            const root = pass.getRootVar();
            const EW = envOut.width, EH = envOut.height;
            const cb = root["CB"]!;
            cb["gFrameDim"] = [EW, EH];
            cb["gHasColor"] = 0;
            cb["gHasPos"] = 0;
            cb["gMode"] = 1;
            cb["gCamRight"] = [1, 0, 0, 0];
            cb["gCamUp"] = [0, 1, 0, 0];
            cb["gCamFwd"] = [0, 0, -1, 0];
            bindCommon(root, cb);
            root["gColor"] = dummyTexture(this.device);
            root["gPosW"] = dummyTexture(this.device);
            root["gDst"] = envOut;
            pass.execute(ctx, EW, EH);
        }
    }
}

registerRenderPass("EnvMapPass", (device, props) => new EnvMapPass(device, props), {
    desc: "HDRI / environment graph node: rotation, intensity and tint to lat-long env edge and camera background",
});
