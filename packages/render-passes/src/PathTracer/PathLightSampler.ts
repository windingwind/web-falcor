import {
    FieldFlags,
    LightType,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    RuntimeError,
    buildEnvImportanceMap,
    createEnvImportanceSetup,
    float3,
    packedLightView,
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
import {
    kPathLightDistributionVersion, kPathLightHeaderBytes, kPathLightNoIndex, kPathLightRowBytes,
    kPathLightUnboundedIndex, pathLightBufferSize, pathLightTreeOffset, writePathLightTree,
} from "./PathLightTree.js";

export { pathLightBufferSize } from "./PathLightTree.js";

const kName = "PathLightSampler";
const kPathLightABI = "PathLightSampler.distributionABI";

interface DistributionABI {
    version: number;
    mode: PathLightSamplerMode;
    capacity: number;
    activeCount: number;
    scene: Scene | null;
}

function distributions(data: RenderData): Map<Buffer, DistributionABI> {
    let resources = data.executionDictionary.get(kPathLightABI) as Map<Buffer, DistributionABI> | undefined;
    if (!resources) {
        resources = new Map();
        data.executionDictionary.set(kPathLightABI, resources);
    }
    return resources;
}

export function readPathLightDistribution(data: RenderData, buffer: Buffer, scene: Scene): PathLightSamplerMode {
    const abi = distributions(data).get(buffer);
    const capacity = scene.getLightCount();
    if (!abi || abi.version !== kPathLightDistributionVersion ||
        abi.mode < PathLightSamplerMode.Power || abi.mode > PathLightSamplerMode.Tree ||
        abi.scene !== scene || abi.capacity !== capacity ||
        abi.activeCount !== (scene.useAnalyticLights ? scene.activeLights.length : 0) ||
        buffer.size !== pathLightBufferSize(capacity)) {
        throw new RuntimeError("PathTracer: invalid lightDistribution ABI for the current Scene");
    }
    return abi.mode;
}

export enum PathLightSamplerMode {
    Power,
    Uniform,
    Tree,
}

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
            // A401: a spot light with a radius keeps its cone, as Point does (USD/Falcor spheres leave openingAngle unset).
            const cone = light.openingAngle === undefined ? 1 : Math.sin(Math.min(light.openingAngle, Math.PI) / 2) ** 2;
            return cone * intensity * 4 * Math.PI ** 2 * ((x * y) ** 1.6 / 3 + (y * z) ** 1.6 / 3 + (z * x) ** 1.6 / 3) ** (1 / 1.6);
        }
    }
}

/** Packs category weights, a conditional CDF, and Tree data in active Scene indexing. */
export function packPathLightDistribution(
    capacity: number,
    analyticPower: readonly number[],
    environmentPower: number,
    emissivePower: number,
    mode: PathLightSamplerMode,
    lights?: readonly AnalyticLight[],
): ArrayBuffer {
    if (mode !== PathLightSamplerMode.Power && mode !== PathLightSamplerMode.Uniform && mode !== PathLightSamplerMode.Tree) {
        throw new RuntimeError("PathLightSampler: invalid light distribution mode");
    }
    if (analyticPower.length > capacity || (mode === PathLightSamplerMode.Tree && lights?.length !== analyticPower.length)) {
        throw new RuntimeError("PathLightSampler: analytic lights do not match the reflected distribution layout");
    }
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
    view.setUint32(16, kPathLightDistributionVersion, true);
    view.setUint32(20, mode, true);
    view.setUint32(24, capacity, true);
    view.setUint32(28, analyticPower.length, true);
    view.setUint32(40, pathLightTreeOffset(capacity), true);

    for (let index = 0; index < capacity; index++) {
        view.setUint32(kPathLightHeaderBytes + index * kPathLightRowBytes + 12, kPathLightNoIndex, true);
    }
    const tree = mode === PathLightSamplerMode.Tree ? writePathLightTree(view, capacity, entries, lights!) : undefined;
    const rows = tree?.unbounded ?? entries;
    view.setUint32(12, rows.length, true);
    if (tree) {
        view.setUint32(32, tree.nodeCount, true);
        view.setFloat32(36, tree.unboundedProbability, true);
    }

    const rowPower = tree ? rows.reduce((sum, { power }) => sum + power, 0) : totalPower;
    let cumulativePower = 0;
    let previousCdf = 0;
    rows.forEach(({ power, index }, i) => {
        cumulativePower += power;
        const regular = (i + 1) / rows.length;
        const weighted = tree ? 0.875 * cumulativePower / rowPower + 0.125 * regular : cumulativePower / rowPower;
        const cdf = Math.fround(uniform ? regular : weighted);
        const offset = kPathLightHeaderBytes + i * kPathLightRowBytes;
        view.setFloat32(offset, cdf, true);
        view.setFloat32(offset + 4, cdf - previousCdf, true);
        view.setUint32(offset + 8, index, true);
        if (cdf > previousCdf) {
            view.setUint32(kPathLightHeaderBytes + index * kPathLightRowBytes + 12, tree ? kPathLightUnboundedIndex + i : i, true);
        }
        previousCdf = cdf;
    });
    return data;
}

/** Publishes light-selection probabilities consumed by PathTracer over a raw-buffer edge. */
export class PathLightSampler extends RenderPass {
    private mode = PathLightSamplerMode.Power;
    private previousOutput?: Buffer;
    private previousScene?: Scene | null;
    private previousABI?: DistributionABI;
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
        if (mode !== this.mode) {
            this.mode = mode;
            this.requestRecompile();
        }
        if (resolution !== this.environmentResolution) {
            this.environmentResolution = resolution;
            this.requestRecompile();
        }
    }

    override getProperties(): Properties {
        return new Properties({ mode: PathLightSamplerMode[this.mode]!, environmentResolution: this.environmentResolution });
    }

    override reflect(): RenderPassReflection {
        const sizeBytes = pathLightBufferSize(this.scene?.getLightCount() ?? 0);
        const limits = this.device.gpuDevice.limits;
        if (sizeBytes > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)) {
            throw new RuntimeError(`PathLightSampler: distribution requires ${sizeBytes} bytes and exceeds the device buffer limit`);
        }
        const reflection = new RenderPassReflection();
        reflection.addOutput("distribution", "Versioned light category probabilities, analytic CDF and optional tree")
            .rawBuffer(sizeBytes)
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
        if (output === this.previousOutput && scene === this.previousScene && env === this.previousEnvironment && key === this.previousKey) {
            distributions(data).set(output, this.previousABI!);
            return;
        }

        const lights = scene?.useAnalyticLights ? scene.activeLights.map(packedLightView) : [];
        const powers = lights.map((light) => estimatedPower(light, sceneArea));
        const envPower = env ? env.intensity * sceneArea * luminance(
            env.integratedRadiance[0] * env.tint[0],
            env.integratedRadiance[1] * env.tint[1],
            env.integratedRadiance[2] * env.tint[2],
        ) : 0;
        const emissivePower = scene?.useEmissiveLights ? scene.getEmissiveFluxes().reduce((sum, power) => sum + power, 0) : 0;
        const capacity = scene?.getLightCount() ?? 0;
        output.setBlob(packPathLightDistribution(capacity, powers, envPower, emissivePower, this.mode, lights));
        const abi = { version: kPathLightDistributionVersion, mode: this.mode, capacity, activeCount: lights.length, scene };
        distributions(data).set(output, abi);
        this.previousABI = abi;
        this.previousScene = scene;
        this.previousOutput = output;
        this.previousEnvironment = env;
        this.previousKey = key;
    }
}

registerRenderPass(kName, (device, properties) => new PathLightSampler(device, properties), {
    desc: "Scene-wide analytic, emissive and environment light selection for path tracing",
});
