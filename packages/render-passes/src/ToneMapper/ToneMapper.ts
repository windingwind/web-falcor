/**
 * Tone mapping pass mirroring Source/RenderPasses/ToneMapper, with Web-Falcor's colour-pipeline changes (A188, P0-6):
 *
 *  - Auto exposure is a graph edge, not a hidden sub-pass. With autoExposure = true the pass declares a required 1x1
 *    'exposure' input (texel .r = linear exposure) that AutoExposureHistogramPass (histogram metering, EV clamp,
 *    temporal adaptation) or AutoExposureMeanPass (Falcor's log-luminance mean) provides; compile() fails without it.
 *    With autoExposure = false the manual physical exposure (filmSpeed, fNumber, shutter) applies and there is no
 *    'exposure' input.
 *  - useSceneMetadata defaults to false. When a script opts in, the active scene's camera metadata overrides filmSpeed /
 *    fNumber / shutter for rendering; the authored property values are kept separately, so disabling it or switching
 *    to a scene with fewer fields falls back to them field by field, and getProperties() always reports the authored
 *    values. Opting in while a scene without any of the three fields is attached (or attaching such a scene while opted
 *    in) is an error, checked before anything changes (native: default true and a silent overwrite of the settings).
 *  - The 'exposure' input must be a 1x1 single-layer single-sample RGBA32Float Texture2D, from an edge or an external
 *    binding; compile() rejects anything else.
 *  - exposureFormula selects Falcor's manual exposure filmSpeed / (100 * shutter * fNumber^2) ("FalcorLegacy", the
 *    default) or the photographic EV100 calibration with the 1/1.2 lens/vignetting constant (Lagarde 2014, as in
 *    Filament): 1 / (1.2 * 2^EV100), EV100 = log2(fNumber^2 * shutter * 100 / filmSpeed) ("EV100Standard").
 *  - Operators after upstream's six: AgX and AgXPunchy, the AgX (Filament analytic approximation): Filament's
 *    Apache-2.0 fit of the AgX sigmoid, not Blender-identical (vs Blender 4.4.3 AgX: greys within 8/255, PSNR > 33 dB
 *    over saturated colours); and PBRNeutral (Khronos PBR Neutral, matches Blender's view within 2.5/255).
 *  - Properties are validated (PropertyReader): out-of-range values and unknown names throw and leave the pass unchanged.
 *    'exposureValue' (log2(shutter * fNumber^2)) is validated but ignored in a property dictionary, like native's parser
 *    (A309/A310: the Whitted image test passes it); only the python-style setter `exposureValue` / setExposureValue() applies it.
 *
 * Operators 0..5, the colour transform and the manual exposure match native (upstream image tests in graph-script).
 */

import {
    IOSize,
    calculateIOSize,
    Fbo,
    FullScreenPass,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    FieldType,
    ResourceBindFlags,
    ResourceFormat,
    Texture,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type Scene,
    type UIWidgets,
    RuntimeError,
} from "@web-falcor/falcor";

import { PropertyReader } from "../Utils/PropertyReader.js";
import {
    evalAgXBlenderOcioCpu,
    generateAgXLutTables,
    getAgXLutTables,
    kAgXBaseLutSize,
    kAgXBlenderLookLabels,
    kAgXLumCompLutSize,
    type AgXLookName,
} from "./AgXLut.js";
import { calculateWhiteBalanceTransformRGB_Rec709, invertMat3, mulMat3Vec, type Mat3 } from "./ColorUtils.js";

export {
    evalAgXBlenderOcioCpu,
    generateAgXLutTables,
    getAgXLutTables,
    kAgXBaseLutSize,
    kAgXBlenderLookLabels,
    kAgXLumCompLutSize,
    type AgXLookName,
};

const kPassName = "ToneMapper";
const kShaderFile = "RenderPasses/ToneMapper/ToneMapperDisplay.ps.slang";

/** Upstream ToneMapperOperator (0..5) plus Web-Falcor's display transforms (ToneMapperDisplay.ps.slang). */
export enum ToneMapOperator {
    Linear = 0,
    Reinhard = 1,
    ReinhardModified = 2,
    HejiHableAlu = 3,
    HableUc2 = 4,
    Aces = 5,
    /** AgX (Filament analytic approximation); not Blender-identical. */
    AgX = 6,
    /** AgX (Filament analytic approximation) with Filament's Punchy look. */
    AgXPunchy = 7,
    /** Khronos PBR Neutral. */
    PBRNeutral = 8,
}

/** Mirrors ToneMapper::ExposureMode. */
export enum ExposureMode {
    AperturePriority = 0,
    ShutterPriority = 1,
}

/** Calibration of the manual physical exposure. */
export enum ExposureFormula {
    /** Falcor's filmSpeed / (100 * shutter * fNumber^2). */
    FalcorLegacy = 0,
    /** 1 / (1.2 * 2^EV100) with EV100 = log2(fNumber^2 * shutter * 100 / filmSpeed) (Lagarde 2014; Filament, UE). */
    EV100Standard = 1,
}

/** AgX evaluation mode (A411 / G55). Default stays Analytic for the frozen v1 contract. */
export enum AgXMode {
    /** Filament's Apache-2.0 analytic polynomial approximation (frozen v1 default). */
    Analytic = 0,
    /** Blender 4.4.3 OpenColorIO AgX pipeline over deterministically generated 37^3 + 57^3 tetrahedral 3D LUTs. */
    BlenderOCIO = 1,
}

/** Blender 4.4.3 OpenColorIO AgX looks (active when agxMode === "BlenderOCIO"). */
export enum AgXLook {
    None = 0,
    Punchy = 1,
    Greyscale = 2,
    VeryHighContrast = 3,
    HighContrast = 4,
    MediumHighContrast = 5,
    BaseContrast = 6,
    MediumLowContrast = 7,
    LowContrast = 8,
    VeryLowContrast = 9,
}

// Native clamps (ToneMapper.cpp); property updates outside them are rejected, the python setters clamp like native.
const kExposureCompensationMin = -12, kExposureCompensationMax = 12;
const kFilmSpeedMin = 1, kFilmSpeedMax = 6400;
const kFNumberMin = 0.1, kFNumberMax = 100;
const kShutterMin = 0.1, kShutterMax = 10000;
const kExposureValueMin = Math.log2(kShutterMin * kFNumberMin * kFNumberMin), kExposureValueMax = Math.log2(kShutterMax * kFNumberMax * kFNumberMax);
const kWhitePointMin = 1905, kWhitePointMax = 25000;
const kWhiteMaxLuminanceMin = 1e-4, kWhiteMaxLuminanceMax = 1e6;
const kWhiteScaleMin = 0.001, kWhiteScaleMax = 1e6;
const kFixedSizeMax = 16384;
/** Lens and vignetting attenuation of the photographic exposure calibration (Lagarde & de Rousiers 2014, §4.6). */
const kEV100LensAttenuation = 1.2;
const kIdentity3: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

const clampTo = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** fixedOutputSize: [w, h] or {x, y}, positive integers. */
function parseFixedSize(value: unknown): [number, number] {
    const pair = Array.isArray(value) ? value : value && typeof value === "object" ? [(value as { x?: unknown }).x, (value as { y?: unknown }).y] : null;
    const valid = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 1 && v <= kFixedSizeMax;
    if (!pair || pair.length !== 2 || !valid(pair[0]) || !valid(pair[1])) throw new Error(`expected two integers in [1, ${kFixedSizeMax}], got ${JSON.stringify(value)}`);
    return [pair[0], pair[1]];
}

/** The scene's camera exposure metadata, clamped like native; throws when it has none of the three fields. */
function sceneExposureOverrides(scene: Scene): { filmSpeed?: number; fNumber?: number; shutter?: number } {
    const meta = scene.metadata;
    if (meta?.filmISO === undefined && meta?.fNumber === undefined && meta?.shutterSpeed === undefined) {
        throw new Error(
            `${kPassName}: useSceneMetadata is true but the scene has no camera exposure metadata (filmISO, fNumber, shutterSpeed); set useSceneMetadata = false and the exposure properties instead`,
        );
    }
    return {
        filmSpeed: meta.filmISO === undefined ? undefined : clampTo(meta.filmISO, kFilmSpeedMin, kFilmSpeedMax),
        fNumber: meta.fNumber === undefined ? undefined : clampTo(meta.fNumber, kFNumberMin, kFNumberMax),
        shutter: meta.shutterSpeed === undefined ? undefined : clampTo(meta.shutterSpeed, kShutterMin, kShutterMax),
    };
}

export class ToneMapper extends RenderPass {
    private mOperator = ToneMapOperator.Aces;
    private mAgxMode = AgXMode.Analytic;
    private mAgxLook = AgXLook.None;
    private mExposureCompensation = 0;
    private mAutoExposure = false;
    /** Authored film speed, f-number and shutter (getProperties); the scene metadata may override them per field. */
    private mFNumber = 1;
    private mShutter = 1;
    private mFilmSpeed = 100;
    private mExposureMode = ExposureMode.AperturePriority;
    private mExposureFormula = ExposureFormula.FalcorLegacy;
    private mWhiteBalance = false;
    private mWhitePoint = 6500;
    private whiteBalanceTransform: Mat3 = kIdentity3;
    private sourceWhite: [number, number, number] = [1, 1, 1];
    private mWhiteMaxLuminance = 1.0;
    private mWhiteScale = 11.2;
    private mClamp = true;
    private outputFormat = ResourceFormat.RGBA8UnormSrgb;
    /** Set by the 'outputFormat' property (native's Unknown default is omitted from getProperties). */
    private outputFormatSet = false;
    /** Let the active scene's camera metadata override film speed, f-number and shutter (explicit opt-in). */
    private useSceneMetadata = false;
    private outputSize = IOSize.Default;
    /** Native kFixedOutputSize default (used when outputSize == Fixed). */
    private fixedOutputSize: [number, number] = [512, 512];
    private pass: FullScreenPass | null = null;
    private agxBaseLut: Texture | null = null;
    private agxLumCompLut: Texture | null = null;
    private fbo = new Fbo();

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
    }

    override setProperties(props: Properties): void {
        const reader = new PropertyReader(kPassName, props);
        const outputSize = reader.enumeration("outputSize", this.outputSize, IOSize);
        const fixedOutputSize = reader.structured("fixedOutputSize", this.fixedOutputSize, parseFixedSize);
        const outputFormatSet = props.has("outputFormat") || this.outputFormatSet;
        const outputFormat = reader.enumeration("outputFormat", this.outputFormat, ResourceFormat);
        const useSceneMetadata = reader.boolean("useSceneMetadata", this.useSceneMetadata);
        const exposureCompensation = reader.number("exposureCompensation", this.mExposureCompensation, kExposureCompensationMin, kExposureCompensationMax);
        const autoExposure = reader.boolean("autoExposure", this.mAutoExposure);
        const filmSpeed = reader.number("filmSpeed", this.mFilmSpeed, kFilmSpeedMin, kFilmSpeedMax);
        const whiteBalance = reader.boolean("whiteBalance", this.mWhiteBalance);
        const whitePoint = reader.number("whitePoint", this.mWhitePoint, kWhitePointMin, kWhitePointMax);
        const operator = reader.enumeration("operator", this.mOperator, ToneMapOperator);
        const agxMode = reader.enumeration("agxMode", this.mAgxMode, AgXMode);
        const agxLook = reader.enumeration("agxLook", this.mAgxLook, AgXLook);
        const clamp = reader.boolean("clamp", this.mClamp);
        const whiteMaxLuminance = reader.number("whiteMaxLuminance", this.mWhiteMaxLuminance, kWhiteMaxLuminanceMin, kWhiteMaxLuminanceMax);
        const whiteScale = reader.number("whiteScale", this.mWhiteScale, kWhiteScaleMin, kWhiteScaleMax);
        const fNumber = reader.number("fNumber", this.mFNumber, kFNumberMin, kFNumberMax);
        const shutter = reader.number("shutter", this.mShutter, kShutterMin, kShutterMax);
        const exposureMode = reader.enumeration("exposureMode", this.mExposureMode, ExposureMode);
        const exposureFormula = reader.enumeration("exposureFormula", this.mExposureFormula, ExposureFormula);
        // Native's parseProperties has no 'exposureValue' case, so a dictionary value never changes the exposure there (the
        // upstream WhittedRayTracer graph passes 1.0 and its golden is rendered at the default shutter). Still validated, never applied.
        reader.number("exposureValue", NaN, kExposureValueMin, kExposureValueMax);
        reader.rejectUnknown();
        if (useSceneMetadata && this.scene) sceneExposureOverrides(this.scene); // throws before any change

        if (outputSize !== this.outputSize || fixedOutputSize[0] !== this.fixedOutputSize[0] || fixedOutputSize[1] !== this.fixedOutputSize[1] || outputFormat !== this.outputFormat || autoExposure !== this.mAutoExposure) {
            this.requestRecompile(); // reflected I/O changes
        }
        if (
            operator !== this.mOperator ||
            agxMode !== this.mAgxMode ||
            agxLook !== this.mAgxLook ||
            clamp !== this.mClamp ||
            autoExposure !== this.mAutoExposure
        ) {
            this.pass = null; // shader defines
        }
        this.outputSize = outputSize;
        this.fixedOutputSize = fixedOutputSize;
        this.outputFormat = outputFormat;
        this.outputFormatSet = outputFormatSet;
        this.useSceneMetadata = useSceneMetadata;
        this.mExposureCompensation = exposureCompensation;
        this.mAutoExposure = autoExposure;
        this.mFilmSpeed = filmSpeed;
        this.mWhiteBalance = whiteBalance;
        this.mWhitePoint = whitePoint;
        this.mOperator = operator;
        this.mAgxMode = agxMode;
        this.mAgxLook = agxLook;
        this.mClamp = clamp;
        this.mWhiteMaxLuminance = whiteMaxLuminance;
        this.mWhiteScale = whiteScale;
        this.mFNumber = fNumber;
        this.mShutter = shutter;
        this.mExposureMode = exposureMode;
        this.mExposureFormula = exposureFormula;
        this.updateWhiteBalanceTransform();
    }

    override getProperties(): Properties {
        // Native's key order, then Web-Falcor's additions.
        const props: NonNullable<ConstructorParameters<typeof Properties>[0]> = { outputSize: IOSize[this.outputSize]! };
        if (this.outputSize === IOSize.Fixed) props.fixedOutputSize = this.fixedOutputSize;
        if (this.outputFormatSet) props.outputFormat = ResourceFormat[this.outputFormat]!;
        Object.assign(props, {
            useSceneMetadata: this.useSceneMetadata,
            exposureCompensation: this.mExposureCompensation,
            autoExposure: this.mAutoExposure,
            filmSpeed: this.mFilmSpeed,
            whiteBalance: this.mWhiteBalance,
            whitePoint: this.mWhitePoint,
            operator: ToneMapOperator[this.mOperator]!,
            clamp: this.mClamp,
            whiteMaxLuminance: this.mWhiteMaxLuminance,
            whiteScale: this.mWhiteScale,
            fNumber: this.mFNumber,
            shutter: this.mShutter,
            exposureMode: ExposureMode[this.mExposureMode]!,
            exposureFormula: ExposureFormula[this.mExposureFormula]!,
        });
        if (this.mAgxMode !== AgXMode.Analytic) props.agxMode = AgXMode[this.mAgxMode]!;
        if (this.mAgxLook !== AgXLook.None) props.agxLook = AgXLook[this.mAgxLook]!;
        return new Properties(props);
    }

    /**
     * Python properties (ToneMapper's pybind11 binding over its setters; enums by name; values clamp like native).
     * filmSpeed / fNumber / shutter / exposureValue read the values in effect (scene metadata included) and write the
     * authored ones.
     */
    get exposureCompensation(): number {
        return this.mExposureCompensation;
    }
    set exposureCompensation(v: number) {
        this.mExposureCompensation = clampTo(v, kExposureCompensationMin, kExposureCompensationMax);
    }
    get autoExposure(): boolean {
        return this.mAutoExposure;
    }
    set autoExposure(v: boolean) {
        this.setProperties(new Properties({ autoExposure: v }));
    }
    get exposureValue(): number {
        const { fNumber, shutter } = this.effectiveCamera();
        return Math.log2(shutter * fNumber * fNumber);
    }
    set exposureValue(v: number) {
        this.setExposureValue(v);
    }
    get filmSpeed(): number {
        return this.effectiveCamera().filmSpeed;
    }
    set filmSpeed(v: number) {
        this.mFilmSpeed = clampTo(v, kFilmSpeedMin, kFilmSpeedMax);
    }
    get whiteBalance(): boolean {
        return this.mWhiteBalance;
    }
    set whiteBalance(v: boolean) {
        this.mWhiteBalance = v;
        this.updateWhiteBalanceTransform();
    }
    get whitePoint(): number {
        return this.mWhitePoint;
    }
    set whitePoint(v: number) {
        this.setWhitePoint(v);
    }
    get operator(): string {
        return ToneMapOperator[this.mOperator]!;
    }
    set operator(name: string) {
        const op = ToneMapOperator[name as keyof typeof ToneMapOperator];
        if (op === undefined) throw new RuntimeError(`Invalid enum name '${name}'`);
        this.setProperties(new Properties({ operator: name }));
    }
    get agxMode(): string {
        return AgXMode[this.mAgxMode]!;
    }
    set agxMode(name: string) {
        const mode = AgXMode[name as keyof typeof AgXMode];
        if (mode === undefined) throw new RuntimeError(`Invalid enum name '${name}'`);
        this.setProperties(new Properties({ agxMode: name }));
    }
    get agxLook(): string {
        return AgXLook[this.mAgxLook]!;
    }
    set agxLook(name: string) {
        const look = AgXLook[name as keyof typeof AgXLook];
        if (look === undefined) throw new RuntimeError(`Invalid enum name '${name}'`);
        this.setProperties(new Properties({ agxLook: name }));
    }
    get clamp(): boolean {
        return this.mClamp;
    }
    set clamp(v: boolean) {
        this.setProperties(new Properties({ clamp: v }));
    }
    get whiteMaxLuminance(): number {
        return this.mWhiteMaxLuminance;
    }
    set whiteMaxLuminance(v: number) {
        this.mWhiteMaxLuminance = clampTo(v, kWhiteMaxLuminanceMin, kWhiteMaxLuminanceMax);
    }
    get whiteScale(): number {
        return this.mWhiteScale;
    }
    set whiteScale(v: number) {
        this.mWhiteScale = clampTo(v, kWhiteScaleMin, kWhiteScaleMax);
    }
    get fNumber(): number {
        return this.effectiveCamera().fNumber;
    }
    set fNumber(v: number) {
        this.setFNumber(v);
    }
    get shutter(): number {
        return this.effectiveCamera().shutter;
    }
    set shutter(v: number) {
        this.setShutter(v);
    }
    get exposureMode(): string {
        return ExposureMode[this.mExposureMode]!;
    }
    set exposureMode(name: string) {
        const mode = ExposureMode[name as keyof typeof ExposureMode];
        if (mode === undefined) throw new RuntimeError(`Invalid enum name '${name}'`);
        this.mExposureMode = mode;
    }

    /** Attaching a scene while useSceneMetadata is on requires its camera exposure metadata (checked before attaching). */
    override setScene(scene: Scene | null): void {
        if (scene && this.useSceneMetadata) sceneExposureOverrides(scene);
        super.setScene(scene);
    }

    /** Film speed, f-number and shutter in effect: the authored values, overridden per field by the scene's metadata. */
    effectiveCamera(): { filmSpeed: number; fNumber: number; shutter: number } {
        const overrides = this.useSceneMetadata && this.scene ? sceneExposureOverrides(this.scene) : {};
        return {
            filmSpeed: overrides.filmSpeed ?? this.mFilmSpeed,
            fNumber: overrides.fNumber ?? this.mFNumber,
            shutter: overrides.shutter ?? this.mShutter,
        };
    }

    /** Mirrors ToneMapper::setFNumber / setShutter / setExposureValue. */
    setFNumber(fNumber: number): void {
        this.mFNumber = clampTo(fNumber, kFNumberMin, kFNumberMax);
    }
    setShutter(shutter: number): void {
        this.mShutter = clampTo(shutter, kShutterMin, kShutterMax);
    }
    setExposureValue(ev: number): void {
        const value = clampTo(ev, kExposureValueMin, kExposureValueMax);
        if (this.mExposureMode === ExposureMode.AperturePriority) {
            this.mShutter = clampTo(Math.pow(2, value) / (this.mFNumber * this.mFNumber), kShutterMin, kShutterMax);
        } else {
            this.mFNumber = clampTo(Math.sqrt(Math.pow(2, value) / this.mShutter), kFNumberMin, kFNumberMax);
        }
    }
    getExposureValue(): number {
        return this.exposureValue;
    }
    setWhitePoint(kelvin: number): void {
        this.mWhitePoint = clampTo(kelvin, kWhitePointMin, kWhitePointMax);
        this.updateWhiteBalanceTransform();
    }
    /** Mirrors updateWhiteBalanceTransform (also derives the source white shown in the UI). */
    private updateWhiteBalanceTransform(): void {
        this.whiteBalanceTransform = this.mWhiteBalance ? calculateWhiteBalanceTransformRGB_Rec709(this.mWhitePoint) : kIdentity3;
        this.sourceWhite = mulMat3Vec(invertMat3(this.whiteBalanceTransform), [1, 1, 1]);
    }

    /** Linear scale of the manual physical exposure (1 when the 'exposure' edge provides it). */
    manualExposureScale(): number {
        if (this.mAutoExposure) return 1;
        const { filmSpeed, fNumber, shutter } = this.effectiveCamera();
        const falcor = filmSpeed / 100 / (shutter * fNumber * fNumber);
        return this.mExposureFormula === ExposureFormula.EV100Standard ? falcor / kEV100LensAttenuation : falcor;
    }

    override renderUI(ui: UIWidgets): void {
        // Native GBufferBase/ImageLoader/ToneMapper/... "Output size" controls: I/O size changes recompile the graph.
        ui.dropdown("Output size", ["Default", "Fixed", "Full", "Half", "Quarter", "Double"], IOSize[this.outputSize]!, (v) => this.setProperties(new Properties({ outputSize: v })));
        ui.slider("Size in pixels (width)", this.fixedOutputSize[0], 32, 4096, 1, (v) => this.setProperties(new Properties({ fixedOutputSize: [Math.round(v), this.fixedOutputSize[1]] })));
        ui.slider("Size in pixels (height)", this.fixedOutputSize[1], 32, 4096, 1, (v) => this.setProperties(new Properties({ fixedOutputSize: [this.fixedOutputSize[0], Math.round(v)] })));
        const exposure = ui.group("Exposure");
        exposure.slider("Exposure Compensation", this.mExposureCompensation, kExposureCompensationMin, kExposureCompensationMax, 0.1, (v) => (this.exposureCompensation = v));
        exposure.checkbox("Auto Exposure ('exposure' edge)", this.mAutoExposure, (v) => this.setProperties(new Properties({ autoExposure: v })));
        exposure.checkbox("Use scene metadata", this.useSceneMetadata, (v) => this.setProperties(new Properties({ useSceneMetadata: v })));
        exposure.dropdown("Exposure formula", ["FalcorLegacy", "EV100Standard"], ExposureFormula[this.mExposureFormula]!, (v) => this.setProperties(new Properties({ exposureFormula: v })));
        exposure.dropdown("Exposure mode", ["AperturePriority", "ShutterPriority"], ExposureMode[this.mExposureMode]!, (v) => (this.exposureMode = v));
        exposure.slider("Exposure Value (EV)", this.exposureValue, kExposureValueMin, kExposureValueMax, 0.1, (v) => this.setExposureValue(v));
        exposure.slider("Film Speed (ISO)", this.mFilmSpeed, kFilmSpeedMin, kFilmSpeedMax, 0.1, (v) => (this.filmSpeed = v));
        exposure.slider("f-Number", this.mFNumber, kFNumberMin, kFNumberMax, 0.1, (v) => this.setFNumber(v));
        exposure.slider("Shutter", this.mShutter, kShutterMin, kShutterMax, 0.1, (v) => this.setShutter(v));
        const grading = ui.group("Color Grading");
        grading.checkbox("White Balance", this.mWhiteBalance, (v) => (this.whiteBalance = v));
        grading.slider("White Point (K)", this.mWhitePoint, kWhitePointMin, kWhitePointMax, 5, (v) => this.setWhitePoint(v));
        const w = this.sourceWhite;
        const wMax = Math.max(w[0], w[1], w[2]);
        grading.text(`Source white (normalized): ${(w[0] / wMax).toFixed(3)}, ${(w[1] / wMax).toFixed(3)}, ${(w[2] / wMax).toFixed(3)}`);
        const tone = ui.group("Tonemapping");
        const ops = Object.keys(ToneMapOperator).filter((k) => isNaN(Number(k)));
        tone.dropdown("Operator", ops, ToneMapOperator[this.mOperator]!, (v) => this.setProperties(new Properties({ operator: v })));
        const agxModes = Object.keys(AgXMode).filter((k) => isNaN(Number(k)));
        tone.dropdown("AgX Mode", agxModes, AgXMode[this.mAgxMode]!, (v) => this.setProperties(new Properties({ agxMode: v })));
        const agxLooks = Object.keys(AgXLook).filter((k) => isNaN(Number(k)));
        tone.dropdown("AgX Look", agxLooks, AgXLook[this.mAgxLook]!, (v) => this.setProperties(new Properties({ agxLook: v })));
        tone.slider("White Luminance", this.mWhiteMaxLuminance, 0.1, 100, 0.2, (v) => (this.whiteMaxLuminance = v)); // ReinhardModified
        tone.slider("Linear White", this.mWhiteScale, 0, 100, 0.01, (v) => (this.whiteScale = v)); // HableUc2
        tone.checkbox("Clamp Output", this.mClamp, (v) => this.setProperties(new Properties({ clamp: v })));
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = calculateIOSize(this.outputSize, this.fixedOutputSize, compileData.defaultTexDims);
        r.addInput("src", "Source texture").bindFlags(ResourceBindFlags.ShaderResource);
        if (this.mAutoExposure) {
            r.addInput("exposure", "1x1 metered exposure (.r = linear scale), from AutoExposureHistogramPass or AutoExposureMeanPass")
                .bindFlags(ResourceBindFlags.ShaderResource);
        }
        r.addOutput("dst", "Tone-mapped output")
            .texture2D(w, h)
            .format(this.outputFormat)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        return r;
    }

    /** The 'exposure' input (edge or external binding) must be the auto-exposure nodes' 1x1 RGBA32Float texel. */
    override compile(_ctx: RenderContext, compileData: CompileData): void {
        if (!this.mAutoExposure) return;
        const field = compileData.connectedResources?.getField("exposure");
        if (!field) return; // unconnected: the graph reports the missing required input
        const [w, h] = [field.width || compileData.defaultTexDims[0], field.height || compileData.defaultTexDims[1]];
        // Single layer and single sample too: RenderGraph reports multisampled 2D textures as Texture2D, binds externals
        // directly, and a layered texture's default view is 2d-array, none of which the shader's Texture2D<float4> reads.
        const layers = field.arraySize || 1, samples = field.sampleCount || 1;
        if (field.type_ !== FieldType.Texture2D || w !== 1 || h !== 1 || layers !== 1 || samples !== 1 || field.format_ !== ResourceFormat.RGBA32Float) {
            throw new Error(
                `${kPassName}: the 'exposure' input must be a 1x1 single-layer single-sample RGBA32Float Texture2D (AutoExposureHistogramPass or AutoExposureMeanPass), got ${FieldType[field.type_]} ${w}x${h} layers=${layers} samples=${samples} ${ResourceFormat[field.format_]}`,
            );
        }
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        const src = renderData.getTexture("src")!;
        const dst = renderData.getTexture("dst")!;

        const useBlenderAgx =
            this.mAgxMode === AgXMode.BlenderOCIO &&
            (this.mOperator === ToneMapOperator.AgX || this.mOperator === ToneMapOperator.AgXPunchy);
        const effectiveAgxLook =
            this.mOperator === ToneMapOperator.AgXPunchy && this.mAgxLook === AgXLook.None
                ? AgXLook.Punchy
                : this.mAgxLook;

        if (!this.pass) {
            const defines: Record<string, string | number> = { _TONE_MAPPER_OPERATOR: this.mOperator };
            if (this.mClamp) defines["_TONE_MAPPER_CLAMP"] = 1;
            if (this.mAutoExposure) defines["_TONE_MAPPER_EXPOSURE_EDGE"] = 1;
            if (useBlenderAgx) {
                defines["_TONE_MAPPER_AGX_BLENDER_OCIO"] = 1;
                defines["_TONE_MAPPER_AGX_LOOK"] = effectiveAgxLook;
            }
            this.pass = FullScreenPass.create(this.device, { path: kShaderFile, defines });
        }

        if (useBlenderAgx) {
            if (!this.agxBaseLut) {
                const { baseSrgb57 } = getAgXLutTables();
                this.agxBaseLut = this.device.createTexture3D(
                    kAgXBaseLutSize,
                    kAgXBaseLutSize,
                    kAgXBaseLutSize,
                    ResourceFormat.RGBA16Float,
                    1,
                    ResourceBindFlags.ShaderResource,
                );
                this.agxBaseLut.setSubresourceBlob(0, 0, baseSrgb57);
            }
            if (effectiveAgxLook !== AgXLook.None && !this.agxLumCompLut) {
                const { lumComp37 } = getAgXLutTables();
                this.agxLumCompLut = this.device.createTexture3D(
                    kAgXLumCompLutSize,
                    kAgXLumCompLutSize,
                    kAgXLumCompLutSize,
                    ResourceFormat.RGBA16Float,
                    1,
                    ResourceBindFlags.ShaderResource,
                );
                this.agxLumCompLut.setSubresourceBlob(0, 0, lumComp37);
            }
        }

        // Exposure folds into the color transform (mirrors updateColorTransform:
        // white balance * 2^EC * manual physical exposure when auto is off).
        const scale = Math.pow(2, this.mExposureCompensation) * this.manualExposureScale();
        // float3x4 row-major rows: whiteBalanceTransform * exposureScale * manualExposureScale (updateColorTransform).
        const m = this.whiteBalanceTransform;
        const colorTransform = [m[0] * scale, m[1] * scale, m[2] * scale, 0, m[3] * scale, m[4] * scale, m[5] * scale, 0, m[6] * scale, m[7] * scale, m[8] * scale, 0];

        const root = this.pass.getRootVar();
        root["gColorTex"] = src;
        root["gColorSampler"] = this.device.createSampler();
        root["PerImageCB"]["gParams"]["whiteScale"] = this.mWhiteScale;
        root["PerImageCB"]["gParams"]["whiteMaxLuminance"] = this.mWhiteMaxLuminance;
        root["PerImageCB"]["gParams"]["colorTransform"] = colorTransform;
        if (this.mAutoExposure) root["gExposureTex"] = renderData.getTexture("exposure")!;
        if (useBlenderAgx) {
            root["gAgXBaseLut"] = this.agxBaseLut!;
            if (effectiveAgxLook !== AgXLook.None) root["gAgXLumCompLut"] = this.agxLumCompLut!;
        }

        this.fbo.attachColorTarget(dst, 0);
        this.pass.execute(ctx, this.fbo);
    }
}

registerRenderPass("ToneMapper", (device, props) => new ToneMapper(device, props));
