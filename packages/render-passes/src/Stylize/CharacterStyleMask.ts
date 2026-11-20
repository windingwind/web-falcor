/**
 * CharacterStyleMask: writes the character style record (CharacterStyleBindings) of the visible surface per pixel, so
 * screen-space character passes (hair highlights, face shadows, outline compositing) can key on parts without decoding
 * the V-buffer and the material table themselves.
 *
 * Outputs (RGBA32Float; background pixels are 0):
 *  - style        : r = part (CharacterPart value), g = outline width multiplier, b = head binding index + 1
 *                   (0 = no head), a = 1 on geometry;
 *  - hair         : r = hair strand axis (HairStrandAxis value), g = hair shift, a = 1 on hair pixels only;
 *  - outlineColor : rgb = linear outline colour, a = 1 on geometry.
 * All outputs are optional; nothing is dispatched while none is connected.
 *
 * Input : vbuffer (GBufferRaster / VBufferRaster).
 * Params: bindings (the property form of CharacterStyleBindings.fromValue; default: none, every material unbound).
 * Stateless apart from the uploaded material table, which follows the bindings and the scene's material count.
 */

import {
    ComputePass,
    Properties,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    RuntimeError,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type RenderData,
    type Texture,
} from "@web-falcor/falcor";
import { CharacterStyleBindings, CharacterStyleBuffer } from "./CharacterStyleBindings.js";
import { addColorOutput, dummyTexture } from "./StyleCommon.js";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kPassName = "CharacterStyleMask";
const kShaderFile = "RenderPasses/Stylize/CharacterStyleMask.cs.slang";

/** Output channel and the shader texture that writes it. */
interface MaskOutput {
    readonly name: string;
    readonly shaderVariable: string;
    readonly description: string;
}

const kOutputs: readonly MaskOutput[] = [
    { name: "style", shaderVariable: "gStyle", description: "Part (r), outline width multiplier (g), head index + 1 (b)" },
    { name: "hair", shaderVariable: "gHair", description: "Hair strand axis (r) and hair shift (g) on hair pixels" },
    { name: "outlineColor", shaderVariable: "gOutlineColor", description: "Linear outline colour (rgb)" },
];

/** Per-pixel character style record from the V-buffer; see the file comment. */
export class CharacterStyleMask extends RenderPass {
    private mBindings: CharacterStyleBindings = CharacterStyleBindings.kEmpty;
    private readonly mStyleBuffer: CharacterStyleBuffer;
    private mPass: ComputePass | null = null;
    private mPassDefines = "";

    constructor(device: Device, properties: Properties) {
        super(device);
        this.mStyleBuffer = new CharacterStyleBuffer(device);
        this.setProperties(properties);
    }

    /** Validates the whole update before applying it; an invalid value throws and keeps the previous bindings. */
    override setProperties(properties: Properties): void {
        const reader = new PropertyReader(kPassName, properties);
        const bindings = reader.structured("bindings", this.mBindings, (value) => CharacterStyleBindings.fromValue(value));
        reader.rejectUnknown();
        this.mBindings = bindings;
    }

    override getProperties(): Properties {
        return new Properties({ bindings: this.mBindings.toValue() });
    }

    /** Replaces the bindings (the programmatic equivalent of the `bindings` property). */
    setBindings(bindings: CharacterStyleBindings): void {
        this.mBindings = bindings;
    }

    get bindings(): CharacterStyleBindings {
        return this.mBindings;
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const reflector = new RenderPassReflection();
        const [width, height] = compileData.defaultTexDims;
        reflector.addInput("vbuffer", "Visibility buffer").bindFlags(ResourceBindFlags.ShaderResource);
        for (const output of kOutputs) addColorOutput(reflector, output.name, output.description, width, height, true);
        return reflector;
    }

    override execute(renderContext: RenderContext, renderData: RenderData): void {
        const vbuffer = renderData.getTexture("vbuffer");
        if (!vbuffer) return;
        const targets = kOutputs.map((output) => renderData.getTexture(output.name));
        if (targets.every((target) => target === undefined)) return;
        if (!this.scene) throw new RuntimeError(`${kPassName}: requires a scene`);

        const defines = this.scene.getSceneDefines();
        if (!this.mPass || defines.key() !== this.mPassDefines) {
            this.mPass = ComputePass.create(this.device, { path: kShaderFile, defines });
            this.mPassDefines = defines.key();
        }
        const table = this.mStyleBuffer.update(this.scene, this.mBindings);
        const root = this.mPass.getRootVar();
        this.scene.bindShaderData(root);
        root["CB"]!["gFrameDim"] = [vbuffer.width, vbuffer.height];
        root["CB"]!["gStyleCount"] = table.styleCount;
        root["gVBuffer"] = vbuffer;
        root["gStyles"] = table.buffer;
        kOutputs.forEach((output, index) => {
            // Unconnected outputs get their own placeholder, so no texture is bound twice as a storage target.
            const target: Texture = targets[index] ?? dummyTexture(this.device, `${kPassName}:${output.name}`);
            root[output.shaderVariable] = target;
        });
        this.mPass.execute(renderContext, vbuffer.width, vbuffer.height);
    }
}

registerRenderPass(kPassName, (device, properties) => new CharacterStyleMask(device, properties), {
    desc: "Per-pixel character part, outline width and colour, hair strand data and head index from CharacterStyleBindings",
});
