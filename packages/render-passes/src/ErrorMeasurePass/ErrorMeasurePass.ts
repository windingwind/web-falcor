/**
 * Error measurement pass mirroring Source/RenderPasses/ErrorMeasurePass:
 * per-pixel |source - reference| (optionally squared/averaged) with the mean
 * error reduced on the GPU. The reference comes from the optional input or a
 * loaded image file (EXR/HDR/browser-decodable). Web divergence (docs §9):
 * measurements surface on `measurements` via async readback instead of the
 * native csv file.
 */

import {
    ComputePass,
    ParallelReduction,
    ParallelReductionType,
    Properties,
    RenderData,
    RenderPass,
    RenderPassReflection,
    ResourceBindFlags,
    ResourceFormat,
    ResourceType,
    RuntimeError,
    FieldFlags,
    Texture,
    decodeExr,
    decodeHdr,
    registerRenderPass,
    type CompileData,
    type Device,
    type RenderContext,
    type UIWidgets,
    AssetResolver,
} from "@web-falcor/falcor";
import { PropertyReader } from "../Utils/PropertyReader.js";

const kShaderFile = "RenderPasses/ErrorMeasurePass/ErrorMeasurer.cs.slang";

/** printf("%e") / std::scientific: six digits, a two-digit signed exponent. */
function scientific(v: number): string {
    return v.toExponential(6).replace(/e([+-])(\d)$/, (_m, sign: string, d: string) => `e${sign}0${d}`);
}

const kOutputs = ["Source", "Reference", "Difference"];

function parseString(value: unknown): string {
    if (typeof value !== "string") throw new Error(`expected a string, got ${JSON.stringify(value)}`);
    return value;
}

function parseSelectedOutput(value: unknown): string {
    if (typeof value !== "string" || !kOutputs.includes(value)) throw new Error(`expected one of ${kOutputs.join(", ")}, got ${JSON.stringify(value)}`);
    return value;
}

export class ErrorMeasurePass extends RenderPass {
    private referenceImagePath = "";
    private ignoreBackground = true;
    private computeSquaredDifference = true;
    private computeAverage = false;
    private selectedOutput = "Source"; // Source | Reference | Difference (native default)
    private pass: ComputePass | null = null;
    private reduction: ParallelReduction | null = null;
    private differenceTexture: Texture | null = null;
    private referenceTexture: Texture | null = null;
    /** Native mUseLoadedReference: prefer the loaded reference file over the connected input (set on load). */
    private useLoadedReference = false;
    private dummyWorldPos: Texture | null = null;
    private readbackInFlight = false;

    /** Mirrors ErrorMeasurePass::mMeasurements (async readback; ~1 frame late). */
    measurements: { valid: boolean; error: [number, number, number]; avgError: number } = { valid: false, error: [0, 0, 0], avgError: 0 };

    /** Mirrors mRunningError/mRunningAvgError: exponential moving average, one
     * step per landed measurement (native steps per frame; the readback is the
     * web's measurement cadence). runningAvgError < 0 means no sample yet. */
    runningError: [number, number, number] = [0, 0, 0];
    runningAvgError = -1;
    private reportRunningError = true;
    private runningErrorSigma = 0.995;

    /** False while the constructor applies the initial properties (the graph's initAsync loads the reference then). */
    private ready = false;
    /**
     * Result of the reference reload chain started by setProperties; await it to know the new reference is loaded. It
     * REJECTS with the RuntimeError in `lastReloadError` when the latest reload failed (no silent stale reference).
     */
    reloadPromise: Promise<void> = Promise.resolve();
    /** Never-rejecting tail of the chain, so a failed reload does not block the next one. */
    private reloadChain: Promise<void> = Promise.resolve();
    /** RuntimeError of the last setProperties-triggered reference load (names pass, property and cause); null after a successful one. execute() throws while set. */
    lastReloadError: RuntimeError | null = null;

    constructor(device: Device, props: Properties) {
        super(device);
        this.setProperties(props);
        this.ready = true;
    }

    /**
     * Validates the whole update first; unknown names and invalid values throw and leave the pass unchanged. Absent
     * properties keep their value. After construction a changed ReferenceImagePath loads the new reference
     * asynchronously like initAsync does (await `reloadPromise`; a failure drops the old reference, is kept in `lastReloadError`, makes execute() throw and `reloadPromise` reject until a later reload succeeds).
     * A new MeasurementsFilePath, or a changed ComputeSquaredDifference while a file path is set (the CSV header names
     * L1 or L2), restarts the measurements CSV.
     */
    override setProperties(props: Properties): void {
        const reader = new PropertyReader("ErrorMeasurePass", props);
        const referenceImagePath = reader.structured("ReferenceImagePath", this.referenceImagePath, parseString);
        const ignoreBackground = reader.boolean("IgnoreBackground", this.ignoreBackground);
        const computeSquaredDifference = reader.boolean("ComputeSquaredDifference", this.computeSquaredDifference);
        const computeAverage = reader.boolean("ComputeAverage", this.computeAverage);
        const selectedOutput = reader.structured("SelectedOutputId", this.selectedOutput, parseSelectedOutput);
        const reportRunningError = reader.boolean("ReportRunningError", this.reportRunningError);
        const useLoadedReference = reader.boolean("UseLoadedReference", this.useLoadedReference);
        const runningErrorSigma = reader.number("RunningErrorSigma", this.runningErrorSigma, 0, 1);
        const measurementsFilePath = reader.structured("MeasurementsFilePath", this.measurementsFilePath, parseString);
        reader.rejectUnknown();
        const measurementsChanged = measurementsFilePath !== this.measurementsFilePath || computeSquaredDifference !== this.computeSquaredDifference;
        const referenceChanged = referenceImagePath !== this.referenceImagePath;
        this.referenceImagePath = referenceImagePath;
        this.ignoreBackground = ignoreBackground;
        this.computeSquaredDifference = computeSquaredDifference;
        this.computeAverage = computeAverage;
        this.selectedOutput = selectedOutput;
        this.reportRunningError = reportRunningError;
        this.useLoadedReference = useLoadedReference;
        this.runningErrorSigma = runningErrorSigma;
        this.measurementsFilePath = measurementsFilePath;
        if (measurementsChanged) this.loadMeasurementsFile();
        if (this.ready && referenceChanged) {
            const run = this.reloadChain.then(() => this.initAsync());
            this.reloadChain = run.then(
                () => {
                    this.lastReloadError = null;
                },
                (e: unknown) => {
                    this.referenceTexture = null; // never measure against the previous reference after a failed reload
                    this.useLoadedReference = false;
                    const msg = e instanceof Error ? e.message : String(e);
                    this.lastReloadError = new RuntimeError(`ErrorMeasurePass: reload after setProperties({ReferenceImagePath}) failed: ${msg}`);
                },
            );
            this.reloadPromise = this.reloadChain.then(() => {
                if (this.lastReloadError) throw this.lastReloadError;
            });
            this.reloadPromise.catch(() => {}); // awaiting callers still see the rejection; avoids an unhandled-rejection crash
        }
    }

    /** Mirrors loadMeasurementsFile: starts the CSV (kept in `measurementsCsv`; no file IO on the web, docs §9). */
    private loadMeasurementsFile(): boolean {
        if (!this.measurementsFilePath) return false;
        this.measurementsCsv = this.computeSquaredDifference ? "avg_L2_error,red_L2_error,green_L2_error,blue_L2_error\n" : "avg_L1_error,red_L1_error,green_L1_error,blue_L1_error\n";
        return true;
    }
    /** The measurements file native writes to MeasurementsFilePath, one std::scientific line per frame. */
    measurementsCsv = "";
    private measurementsFilePath = "";

    override async initAsync(): Promise<void> {
        this.runningAvgError = -1; // Mirrors loadReference: running error restarts with a new reference.
        if (!this.referenceImagePath) return;
        const url = await AssetResolver.getDefaultResolver().resolvePath(this.referenceImagePath);
        if (!url) throw new RuntimeError(`ErrorMeasurePass: Can't find reference image '${this.referenceImagePath}'`);
        const res = await fetch(url);
        if (!res.ok) throw new RuntimeError(`ErrorMeasurePass: failed to fetch reference '${url}' (${res.status})`);
        const lower = this.referenceImagePath.toLowerCase();
        if (lower.endsWith(".exr")) {
            const exr = decodeExr(await res.arrayBuffer());
            this.referenceTexture = this.device.createTexture2D(exr.width, exr.height, ResourceFormat.RGBA32Float, 1, 1, exr.data);
        } else if (lower.endsWith(".hdr")) {
            const hdr = decodeHdr(new Uint8Array(await res.arrayBuffer()));
            this.referenceTexture = this.device.createTexture2D(hdr.width, hdr.height, ResourceFormat.RGBA32Float, 1, 1, hdr.data);
        } else {
            const bitmap = await createImageBitmap(await res.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
            const tex = this.device.createTexture2D(bitmap.width, bitmap.height, ResourceFormat.RGBA8UnormSrgb, 1, 1, undefined, ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget);
            this.device.renderContext.submitBeforeQueueWrite();
            this.device.gpuDevice.queue.copyExternalImageToTexture({ source: bitmap }, { texture: tex.gpuTexture }, [bitmap.width, bitmap.height]);
            this.referenceTexture = tex;
        }
        this.useLoadedReference = this.referenceTexture !== null; // native loadReference
    }

    /** Mirrors ErrorMeasurePass::getProperties (native key spellings). */
    override getProperties(): Properties {
        return new Properties({
            ReferenceImagePath: this.referenceImagePath,
            MeasurementsFilePath: this.measurementsFilePath,
            IgnoreBackground: this.ignoreBackground,
            ComputeSquaredDifference: this.computeSquaredDifference,
            ComputeAverage: this.computeAverage,
            UseLoadedReference: this.useLoadedReference,
            ReportRunningError: this.reportRunningError,
            RunningErrorSigma: this.runningErrorSigma,
            SelectedOutputId: this.selectedOutput,
        });
    }

    override reflect(compileData: CompileData): RenderPassReflection {
        const r = new RenderPassReflection();
        const [w, h] = compileData.defaultTexDims;
        r.addInput("Source", "Source image").bindFlags(ResourceBindFlags.ShaderResource);
        r.addInput("Reference", "Reference image (optional)").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addInput("WorldPosition", "World-space position").bindFlags(ResourceBindFlags.ShaderResource).flags(FieldFlags.Optional);
        r.addOutput("Output", "Output image")
            .texture2D(w, h)
            .format(ResourceFormat.RGBA32Float)
            .bindFlags(ResourceBindFlags.RenderTarget | ResourceBindFlags.ShaderResource);
        return r;
    }

    override execute(ctx: RenderContext, renderData: RenderData): void {
        if (this.lastReloadError) throw this.lastReloadError;
        const source = renderData.getTexture("Source")!;
        const output = renderData.getTexture("Output")!;
        // Native getReference(): the loaded file when UseLoadedReference, else the connected input.
        const reference = (this.useLoadedReference && this.referenceTexture) || renderData.getTexture("Reference") || this.referenceTexture;
        if (!reference) {
            this.measurements.valid = false;
            ctx.blit(source, output);
            return;
        }

        const [w, h] = [source.width, source.height];
        if (!this.differenceTexture || this.differenceTexture.width !== w || this.differenceTexture.height !== h) {
            this.differenceTexture = new Texture(this.device, {
                type: ResourceType.Texture2D,
                width: w,
                height: h,
                format: ResourceFormat.RGBA32Float,
                bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess,
                mipLevels: 1,
                name: "ErrorMeasurePass::difference",
            });
        }

        const worldPos = renderData.getTexture("WorldPosition");
        if (!worldPos && !this.dummyWorldPos) {
            this.dummyWorldPos = this.device.createTexture2D(1, 1, ResourceFormat.RGBA32Float, 1, 1, new Float32Array([0, 0, 0, 0]));
        }

        this.pass ??= ComputePass.create(this.device, { path: kShaderFile });
        const root = this.pass.getRootVar();
        root["gReference"] = reference;
        root["gSource"] = source;
        root["gWorldPosition"] = worldPos ?? this.dummyWorldPos!;
        root["PerFrameCB"]["gResolution"] = [w, h];
        // Native requires the world-position input for background rejection.
        root["PerFrameCB"]["gIgnoreBackground"] = this.ignoreBackground && worldPos ? 1 : 0;
        root["PerFrameCB"]["gComputeDiffSqr"] = this.computeSquaredDifference ? 1 : 0;
        root["PerFrameCB"]["gComputeAverage"] = this.computeAverage ? 1 : 0;
        root["gResult"] = this.differenceTexture;
        this.pass.execute(ctx, w, h);

        // Mean error via GPU reduction (native runReductionPasses); async
        // readback lands ~1 frame later.
        this.reduction ??= new ParallelReduction(this.device);
        if (!this.readbackInFlight) {
            this.readbackInFlight = true;
            void this.reduction.execute(ctx, this.differenceTexture, ParallelReductionType.Sum).then((sum) => {
                const n = w * h;
                const error: [number, number, number] = [sum[0]! / n, sum[1]! / n, sum[2]! / n];
                const avgError = (error[0] + error[1] + error[2]) / 3;
                this.measurements = { valid: true, error, avgError };
                // Mirrors saveMeasurementsToFile.
                if (this.measurementsFilePath) this.measurementsCsv += [avgError, ...error].map(scientific).join(",") + "\n";
                // Mirrors the native running-error update (endFrame).
                if (this.runningAvgError < 0) {
                    this.runningError = [...error];
                    this.runningAvgError = avgError;
                } else {
                    const s = this.runningErrorSigma;
                    this.runningError = [
                        s * this.runningError[0] + (1 - s) * error[0],
                        s * this.runningError[1] + (1 - s) * error[1],
                        s * this.runningError[2] + (1 - s) * error[2],
                    ];
                    this.runningAvgError = s * this.runningAvgError + (1 - s) * avgError;
                }
                this.readbackInFlight = false;
            });
        }

        switch (this.selectedOutput) {
            case "Reference":
                ctx.blit(reference, output);
                break;
            case "Difference":
                ctx.blit(this.differenceTexture, output);
                break;
            default:
                ctx.blit(source, output);
        }
    }

    override renderUI(ui: UIWidgets): void {
        ui.dropdown("Output", ["Source", "Reference", "Difference"], this.selectedOutput, (v) => (this.selectedOutput = v));
        ui.checkbox("Ignore background", this.ignoreBackground, (v) => (this.ignoreBackground = v));
        ui.checkbox("Compute squared difference", this.computeSquaredDifference, (v) => (this.computeSquaredDifference = v));
        ui.checkbox("Compute average", this.computeAverage, (v) => (this.computeAverage = v));
        ui.checkbox("Use loaded reference image", this.useLoadedReference, (v) => (this.useLoadedReference = v));
        ui.text(`Reference: ${this.referenceTexture ? this.referenceImagePath : "(connected input)"}`);
        ui.checkbox("Report running error", this.reportRunningError, (v) => {
            this.reportRunningError = v;
            if (v) this.runningAvgError = -1; // native resets the average on enable
        });
        if (!this.measurements.valid) {
            ui.text("No measurements (reference missing)");
            return;
        }
        const useRunning = this.reportRunningError && this.runningAvgError >= 0;
        const err = useRunning ? this.runningError : this.measurements.error;
        const avg = useRunning ? this.runningAvgError : this.measurements.avgError;
        ui.text(`${useRunning ? "Running avg" : "Avg"} error: ${avg.toExponential(3)} (${err.map((x) => x.toExponential(2)).join(", ")})`);
    }
}

registerRenderPass("ErrorMeasurePass", (device, props) => new ErrorMeasurePass(device, props));
