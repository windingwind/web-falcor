import {
    FieldFlags,
    LightType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    buildEnvImportanceMap,
    createEnvImportanceSetup,
    float3,
    registerRenderPass,
    transformVector,
    type AnalyticLight,
    type Buffer,
    type ComputePass,
    type Device,
    type RenderContext,
    type RenderData,
    type Scene,
    type Texture,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kName = "PathLightSampler";
const kHeaderBytes = 16;
const kEntryBytes = 16;

export enum PathLightSamplerMode {
    Power,
    Uniform,
}

export const pathLightBufferSize = (maxLights: number): number => kHeaderBytes + kEntryBytes * maxLights;

function luminance(r: number, g: number, b: number): number {
    return Math.max(0, r) * 0.2126 + Math.max(0, g) * 0.7152 + Math.max(0, b) * 0.0722;
}

function estimatedPower(light: AnalyticLight, sceneArea: number): number {
    const { x, y, z } = light.intensity;
    const intensity = luminance(x, y, z);
    switch (light.type) {
        case LightType.Point: {
            const angle = light.openingAngle ?? Math.PI;
            return intensity * 4 * Math.PI * Math.sin(angle / 2) ** 2;
        }
        case LightType.Directional:
        case LightType.Distant:
            return intensity * sceneArea;
        case LightType.Rect:
        case LightType.Disc:
        case LightType.Sphere: {
            const m = light.transMat;
            const tx = m ? transformVector(m, new float3(1, 0, 0)) : new float3(1, 0, 0);
            const ty = m ? transformVector(m, new float3(0, 1, 0)) : new float3(0, 1, 0);
            const areaXY = Math.hypot(tx.y * ty.z - tx.z * ty.y, tx.z * ty.x - tx.x * ty.z, tx.x * ty.y - tx.y * ty.x);
            if (light.type === LightType.Rect) return intensity * Math.PI * 4 * areaXY;
            if (light.type === LightType.Disc) return intensity * Math.PI ** 2 * areaXY;
            const tz = m ? transformVector(m, new float3(0, 0, 1)) : new float3(0, 0, 1);
            const x = Math.hypot(tx.x, tx.y, tx.z), y = Math.hypot(ty.x, ty.y, ty.z), z = Math.hypot(tz.x, tz.y, tz.z);
            return intensity * 4 * Math.PI ** 2 * ((x * y) ** 1.6 / 3 + (y * z) ** 1.6 / 3 + (z * x) ** 1.6 / 3) ** (1 / 1.6);
        }
    }
}

/** Packs a scene-wide distribution and a conditional CDF in the active analytic-light indexing. */
export function packPathLightDistribution(
    capacity: number,
    analyticPower: readonly number[],
    environmentPower: number,
    emissivePower: number,
    mode: PathLightSamplerMode,
): ArrayBuffer {
    if (analyticPower.length > capacity) throw new Error("PathLightSampler: analytic light count exceeds the reflected capacity");
    const positive = (power: number) => Number.isFinite(power) && power > 0 ? power : 0;
    const entries = analyticPower.map((power, index) => ({ index, power: positive(power) })).filter(({ power }) => power > 0);
    // Small intervals come first so a very bright emitter cannot round them away as the CDF approaches 1.
    entries.sort((a, b) => a.power - b.power);
    const totalPower = entries.reduce((sum, { power }) => sum + power, 0);
    const groupPower = [positive(environmentPower), positive(emissivePower), totalPower];
    const uniform = mode === PathLightSamplerMode.Uniform;
    const groupWeights = uniform ? groupPower.map((power) => Number(power > 0)) : groupPower;
    const weightSum = groupWeights.reduce((sum, power) => sum + power, 0);

    const data = new ArrayBuffer(pathLightBufferSize(capacity));
    const view = new DataView(data);
    groupWeights.forEach((power, type) => view.setFloat32(type * 4, weightSum > 0 ? power / weightSum : 0, true));
    view.setUint32(12, entries.length, true);
    let cumulativePower = 0;
    let previousCdf = 0;
    entries.forEach(({ power, index }, i) => {
        cumulativePower += power;
        const cdf = Math.fround(uniform ? (i + 1) / entries.length : cumulativePower / totalPower);
        const offset = kHeaderBytes + i * kEntryBytes;
        view.setFloat32(offset, cdf, true);
        view.setFloat32(offset + 4, cdf - previousCdf, true);
        view.setUint32(offset + 8, index, true);
        previousCdf = cdf;
    });
    return data;
}

/** Publishes light-selection probabilities consumed by PathTracer over a raw-buffer edge. */
export class PathLightSampler extends RenderPass {
    private mode = PathLightSamplerMode.Power;
    private previousOutput?: Buffer;
    private previousEnvironment?: Scene["envMap"];
    private previousKey = "";
    private environmentResolution = 512;
    private previousImportance?: Texture;
    private importanceSource?: Scene["envMap"];
    private setup?: ComputePass;

    constructor(device: Device, properties: Properties) {
        super(device);
        this.setProperties(properties);
    }

    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kName, properties);
        const mode = reader.enumeration("mode", this.mode, PathLightSamplerMode);
        const resolution = reader.integer("environmentResolution", this.environmentResolution, 2, 2048);
        if ((resolution & (resolution - 1)) !== 0) throw new Error("PathLightSampler: environmentResolution must be a power of two");
        reader.rejectUnknown();
        this.mode = mode;
        if (resolution !== this.environmentResolution) {
            this.environmentResolution = resolution;
            this.requestRecompile();
        }
    }

    override getProperties(): Properties {
        return new Properties({ mode: PathLightSamplerMode[this.mode]!, environmentResolution: this.environmentResolution });
    }

    override reflect(): RenderPassReflection {
        const reflection = new RenderPassReflection();
        reflection.addOutput("distribution", "Light category probabilities and conditional analytic light CDF")
            .rawBuffer(pathLightBufferSize(this.scene?.getLightCount() ?? 0))
            .bindFlags(ResourceBindFlags.ShaderResource);
        const size = this.environmentResolution;
        reflection.addOutput("environmentImportance", "Equal-area luminance hierarchy for environment direction sampling")
            .texture2D(size, size, 1, Math.log2(size) + 1)
            .format(ResourceFormat.R32Float)
            .bindFlags(ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget | ResourceBindFlags.UnorderedAccess)
            .flags(FieldFlags.Optional);
        return reflection;
    }

    override execute(context: RenderContext, data: RenderData): void {
        const output = data.getBuffer("distribution")!;
        const scene = this.scene;
        const env = scene?.useEnvLight ? scene.envMap : null;
        const importance = data.getTexture("environmentImportance");
        if (env && importance && (importance !== this.previousImportance || env !== this.importanceSource)) {
            this.setup ??= createEnvImportanceSetup(this.device);
            buildEnvImportanceMap(this.setup, context, env, importance);
            this.previousImportance = importance;
            this.importanceSource = env;
        }
        const radius = scene?.bounds.valid ? scene.bounds.radius : 0;
        // A degenerate scene still needs a finite comparison measure for unbounded lights.
        const sceneArea = Math.PI * (radius > 0 ? radius * radius : 1);
        const key = `${this.mode}|${scene?.updateVersion}|${scene?.emissiveVersion}|${scene?.useAnalyticLights}|${scene?.useEmissiveLights}|${sceneArea}|${env?.intensity}|${env?.tint.join(",")}`;
        if (output === this.previousOutput && env === this.previousEnvironment && key === this.previousKey) return;

        const powers = scene?.useAnalyticLights ? scene.activeLights.map((light) => estimatedPower(light, sceneArea)) : [];
        const envPower = env ? env.intensity * sceneArea * luminance(
            env.integratedRadiance[0] * env.tint[0],
            env.integratedRadiance[1] * env.tint[1],
            env.integratedRadiance[2] * env.tint[2],
        ) : 0;
        const emissivePower = scene?.useEmissiveLights ? scene.getEmissiveFluxes().reduce((sum, power) => sum + power, 0) : 0;
        output.setBlob(packPathLightDistribution(scene?.getLightCount() ?? 0, powers, envPower, emissivePower, this.mode));
        this.previousOutput = output;
        this.previousEnvironment = env;
        this.previousKey = key;
    }
}

registerRenderPass(kName, (device, properties) => new PathLightSampler(device, properties), {
    desc: "Scene-wide analytic, emissive and environment light selection for path tracing",
});
