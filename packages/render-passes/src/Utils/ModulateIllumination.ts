/**
 * Illumination compositing pass mirroring Source/RenderPasses/ModulateIllumination.
 * All inputs optional; is_valid_* defines come from connected textures ANDed
 * with the use* flags (native getValidResourceDefines semantics).
 */

import {
    ComputePass,
    FieldFlags,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    IOSize,
    calculateIOSize,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
} from "@web-falcor/falcor";
import { PropertyReader } from "./PropertyReader.js";

const kPassName = "ModulateIllumination";
const kFixedSizeMax = 16384;

/** fixedOutputSize: [w, h] or {x, y}, positive integers. */
function parseFixedSize(value: unknown): [number, number] {
    const pair = Array.isArray(value) ? value : value && typeof value === "object" ? [(value as { x?: unknown }).x, (value as { y?: unknown }).y] : null;
    const valid = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 1 && v <= kFixedSizeMax;
    if (!pair || pair.length !== 2 || !valid(pair[0]) || !valid(pair[1])) throw new Error(`expected two integers in [1, ${kFixedSizeMax}], got ${JSON.stringify(value)}`);
    return [pair[0], pair[1]];
}

const kShaderFile = "RenderPasses/ModulateIllumination/ModulateIllumination.cs.slang";

/** [input name, shader texture name, use-flag property] (kInputChannels). */
const kChannels: [string, string, string][] = [
    ["emission", "gEmission", "useEmission"],
    ["diffuseReflectance", "gDiffuseReflectance", "useDiffuseReflectance"],
    ["diffuseRadiance", "gDiffuseRadiance", "useDiffuseRadiance"],
    ["specularReflectance", "gSpecularReflectance", "useSpecularReflectance"],
    ["specularRadiance", "gSpecularRadiance", "useSpecularRadiance"],
    ["deltaReflectionEmission", "gDeltaReflectionEmission", "useDeltaReflectionEmission"],
    ["deltaReflectionReflectance", "gDeltaReflectionReflectance", "useDeltaReflectionReflectance"],
    ["deltaReflectionRadiance", "gDeltaReflectionRadiance", "useDeltaReflectionRadiance"],
    ["deltaTransmissionEmission", "gDeltaTransmissionEmission", "useDeltaTransmissionEmission"],
    ["deltaTransmissionReflectance", "gDeltaTransmissionReflectance", "useDeltaTransmissionReflectance"],
    ["deltaTransmissionRadiance", "gDeltaTransmissionRadiance", "useDeltaTransmissionRadiance"],
    ["residualRadiance", "gResidualRadiance", "useResidualRadiance"],
];

export class ModulateIllumination extends RenderPass {
    private use = new Map<string, boolean>();
    private pass: ComputePass | null = null;
    private passKey = "";
    private outputSize = IOSize.Default;
    private fixedOutputSize: [number, number] = [512, 512];

    constructor(device: Device, props: Properties) {
        super(device);
        for (const [, , flag] of kChannels) this.use.set(flag, true);
        this.apply(props);
    }

    override setProperties(props: Properties): void {
        // The output size shapes the reflected output, so a change recompiles the graph (as the UI dropdown does).
        if (this.apply(props)) this.requestRecompile();
    }

    /** Validates every property, then assigns; returns whether the output size changed. */
    private apply(props: Properties): boolean {
        const reader = new PropertyReader(kPassName, props);
        const use = new Map<string, boolean>();
        for (const [, , flag] of kChannels) use.set(flag, reader.boolean(flag, this.use.get(flag)!));
        const outputSize = reader.enumeration("outputSize", this.outputSize, IOSize);
        const fixedOutputSize = reader.structured("fixedOutputSize", this.fixedOutputSize, parseFixedSize);
        reader.rejectUnknown();
        const sizeChanged = outputSize !== this.outputSize || fixedOutputSize[0] !== this.fixedOutputSize[0] || fixedOutputSize[1] !== this.fixedOutputSize[1];
        this.use = use;
        this.outputSize = outputSize;
        this.fixedOutputSize = fixedOutputSize;
        return sizeChanged;
    }

    override getProperties(): Properties {
        const props = new Properties();
        for (const [, , flag] of kChannels) props.set(flag, this.use.get(flag)!);
        props.set("outputSize", IOSize[this.outputSize]!);
        if (this.outputSize === IOSize.Fixed) props.set("fixedOutputSize", this.fixedOutputSize);
        return props;
    }

    /** Mirrors ModulateIllumination::renderUI: one toggle per input term (defines; the pass key rebuilds). */
    override renderUI(ui: UIWidgets): void {
        for (const [, , flag] of kChannels) {
            const label = flag.slice(3).replace(/([a-z])([A-Z])/g, "$1 $2");
            ui.checkbox(label, this.use.get(flag)!, (v) => this.use.set(flag, v));
        }
        ui.dropdown("Output size", ["Default", "Fixed", "Full", "Half", "Quarter", "Double"], IOSize[this.outputSize]!, (v) => {
            this.outputSize = IOSize[v as keyof typeof IOSize];
            this.requestRecompile();
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        for (const [name] of kChannels) {
            r.addInput(name, name).bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        }
        const [w, h] = calculateIOSize(this.outputSize, this.fixedOutputSize, compileData.defaultTexDims);
        r.addOutput("output", "output")
            .bindFlags(ResourceBindFlags.UnorderedAccess)
            .format(ResourceFormat.RGBA32Float)
            .texture2D(w, h);
        return r;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const output = renderData.getTexture("output")!;

        const defines: Record<string, number> = {};
        for (const [name, texname, flag] of kChannels) {
            defines[`is_valid_${texname}`] = renderData.getTexture(name) && this.use.get(flag) ? 1 : 0;
        }
        const key = JSON.stringify(defines);
        if (!this.pass || this.passKey !== key) {
            this.pass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.passKey = key;
        }

        const root = this.pass.getRootVar();
        root["CB"]["frameDim"] = [output.width, output.height];
        for (const [name, texname, flag] of kChannels) {
            const tex = renderData.getTexture(name);
            if (tex && this.use.get(flag)) root[texname] = tex;
        }
        root["gOutput"] = output;
        this.pass.execute(ctx, output.width, output.height);
    }
}

registerRenderPass("ModulateIllumination", (device, props) => new ModulateIllumination(device, props));
