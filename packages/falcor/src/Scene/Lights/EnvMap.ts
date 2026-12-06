/**
 * Environment map mirroring Falcor/Scene/Lights/EnvMap.{h,cpp}: a lat-long
 * radiance texture with full mip chain plus EnvMapData (rotation transform,
 * tint, intensity).
 */

import { WorkerPool } from "../../Utils/Threading/WorkerPool.js";
import type { Device } from "../../Core/API/Device.js";
import { Texture, kMaxPossible } from "../../Core/API/Texture.js";
import { Sampler, TextureAddressingMode, TextureFilteringMode } from "../../Core/API/Sampler.js";
import { ResourceBindFlags, ResourceType } from "../../Core/API/Types.js";
import { ResourceFormat } from "../../Core/API/Formats.js";
import type { ShaderVar } from "../../Core/Program/ParameterBlock.js";
import { RuntimeError } from "../../Core/Error.js";
import { decodeHdr, type HdrImage } from "../../Utils/Image/HDRDecoder.js";
import { convertCubemapToLatLong, convertEqualAreaOctToLatLong } from "./EnvMapConverter.js";
import { decodePfm, isPfm } from "../../Utils/Image/PFMDecoder.js";
import { decodeDdsToFloatRGBA, isDdsBytes } from "../Importer/DDSLoader.js";

export interface EnvMapLoadOptions {
    /** The file is an equal-area octahedral map (pbrt-v4) to convert to lat-long. */
    equalAreaOctahedral?: boolean;
}
import { decodeExr } from "../../Utils/Image/EXRDecoder.js";
import { float4x4, inverse, matrixFromRotationXYZ } from "../../Utils/Math/Matrix.js";

/** Row-major 3x4 rows of a float4x4 (EnvMapData transform layout). */
function toRows3x4(m: float4x4): number[] {
    const a = m.toArray();
    return [...a.slice(0, 4), ...a.slice(4, 8), ...a.slice(8, 12)].map((v) => v);
}

export class EnvMap {
    readonly texture: Texture;
    readonly sampler: Sampler;
    /** Solid-angle integral of the unscaled RGB lat-long radiance. */
    readonly integratedRadiance: readonly [number, number, number];
    intensity = 1;
    /** Source file (EnvMap::getPath); "" when built from memory. */
    path = "";
    tint: [number, number, number] = [1, 1, 1];
    private transform = float4x4.identity();
    private invTransform = float4x4.identity();
    /** Original encoded file (retained by createFromUrl/Bytes for the scene cache). */
    sourceBytes: Uint8Array | null = null;
    sourceIsExr = false;
    /** The source was an equal-area octahedral map (pbrt-v4), converted on load. */
    sourceEqualAreaOctahedral = false;
    /** Last rotation set (degrees), for cache snapshots. */
    rotationDeg: [number, number, number] = [0, 0, 0];

    /** Python `envMap.rotation`: XYZ angles in degrees. */
    get rotation(): { x: number; y: number; z: number } {
        return { x: this.rotationDeg[0], y: this.rotationDeg[1], z: this.rotationDeg[2] };
    }
    set rotation(v: { x: number; y: number; z: number }) {
        this.setRotation([Number(v.x), Number(v.y), Number(v.z)]);
    }

    /** Mirrors EnvMap::setRotation(degreesXYZ). */
    setRotation(degreesXYZ: [number, number, number]): void {
        this.rotationDeg = [...degreesXYZ];
        const r = (d: number) => (d * Math.PI) / 180;
        this.transform = matrixFromRotationXYZ(r(degreesXYZ[0]), r(degreesXYZ[1]), r(degreesXYZ[2]));
        this.invTransform = inverse(this.transform);
    }

    constructor(device: Device, image: HdrImage) {
        const integral: [number, number, number] = [0, 0, 0];
        for (let y = 0; y < image.height; y++) {
            const solidAngle = (2 * Math.PI / image.width) *
                (Math.cos(Math.PI * y / image.height) - Math.cos(Math.PI * (y + 1) / image.height));
            for (let x = 0; x < image.width; x++) {
                const offset = (y * image.width + x) * 4;
                const r = image.data[offset]!, g = image.data[offset + 1]!, b = image.data[offset + 2]!;
                if (r > 0 && Number.isFinite(r)) integral[0] += r * solidAngle;
                if (g > 0 && Number.isFinite(g)) integral[1] += g * solidAngle;
                if (b > 0 && Number.isFinite(b)) integral[2] += b * solidAngle;
            }
        }
        this.integratedRadiance = integral;
        this.texture = new Texture(device, {
            type: ResourceType.Texture2D,
            width: image.width,
            height: image.height,
            arraySize: 1,
            mipLevels: kMaxPossible,
            format: ResourceFormat.RGBA32Float,
            bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
            name: "EnvMap::texture",
        });
        device.renderContext.submitBeforeQueueWrite();
        device.gpuDevice.queue.writeTexture(
            { texture: this.texture.gpuTexture },
            image.data as Float32Array<ArrayBuffer>,
            { bytesPerRow: image.width * 16 },
            { width: image.width, height: image.height, depthOrArrayLayers: 1 },
        );
        // Plain 2D lat-long box downsampling (not solid-angle weighted near poles): used only for capture
        // anti-aliasing and transitional unwired lookups; EnvPrefilterPass projects onto a solid-angle-weighted cubemap.
        if (this.texture.mipCount > 1) {
            this.texture.generateMips(device.renderContext);
        }
        // The lat-long map wraps around horizontally, but not vertically (EnvMap.cpp).
        this.sampler = new Sampler(device, {
            magFilter: TextureFilteringMode.Linear,
            minFilter: TextureFilteringMode.Linear,
            mipFilter: TextureFilteringMode.Linear,
            addressModeU: TextureAddressingMode.Wrap,
            addressModeV: TextureAddressingMode.Clamp,
            addressModeW: TextureAddressingMode.Clamp,
        });
    }

    static async createFromUrl(device: Device, url: string, options: EnvMapLoadOptions = {}): Promise<EnvMap> {
        const res = await fetch(url);
        if (!res.ok) throw new RuntimeError(`Failed to fetch env map '${url}' (${res.status})`);
        const env = EnvMap.createFromBytes(device, new Uint8Array(await res.arrayBuffer()), url.toLowerCase().endsWith(".exr"), options);
        env.path = url;
        return env;
    }

    /**
     * Fetches and decodes an env map file on the worker pool (SceneBuilder starts this before its imports so the
     * download and decode overlap them); createFromDecoded makes the EnvMap on the device.
     */
    static async fetchAndDecode(url: string): Promise<{ image: { width: number; height: number; data: Float32Array }; bytes: Uint8Array; isExr: boolean; path: string }> {
        const res = await fetch(url);
        if (!res.ok) throw new RuntimeError(`Failed to fetch env map '${url}' (${res.status})`);
        const bytes = new Uint8Array(await res.arrayBuffer());
        const isExr = url.toLowerCase().endsWith(".exr");
        return { image: await EnvMap.decodeOnPool(bytes, isExr), bytes, isExr, path: url };
    }

    /** decodeImage on the worker pool. */
    static decodeOnPool(bytes: Uint8Array, isExr: boolean): Promise<{ width: number; height: number; data: Float32Array }> {
        const copy = bytes.slice();
        return WorkerPool.get().run("decodeEnvImage", { bytes: copy, isExr }, [copy.buffer]);
    }

    static createFromDecoded(device: Device, decoded: Awaited<ReturnType<typeof EnvMap.fetchAndDecode>>, options: EnvMapLoadOptions = {}): EnvMap {
        const image = options.equalAreaOctahedral ? convertEqualAreaOctToLatLong(decoded.image) : decoded.image;
        const env = new EnvMap(device, image);
        env.sourceBytes = decoded.bytes;
        env.sourceIsExr = decoded.isExr;
        env.sourceEqualAreaOctahedral = !!options.equalAreaOctahedral;
        env.path = decoded.path;
        return env;
    }

    /** Decodes an encoded .hdr/.exr/.pfm/.dds file (decodeEnvImage); used by the pool task and the scene cache. */
    static decodeImage(bytes: Uint8Array, isExr: boolean): { width: number; height: number; data: Float32Array } {
        // DDS cubemaps / 2D HDR DDS and PFM are recognised by magic bytes; EXR/HDR by the flag.
        if (isDdsBytes(bytes)) {
            const dds = decodeDdsToFloatRGBA(bytes.slice().buffer as ArrayBuffer);
            return dds.isCubemap
                ? convertCubemapToLatLong(dds.width, dds.faces)
                : { width: dds.width, height: dds.height, data: dds.faces[0]! };
        }
        return isPfm(bytes) ? decodePfm(bytes) : isExr ? decodeExr(bytes.slice().buffer as ArrayBuffer) : decodeHdr(bytes);
    }

    /** Decodes an encoded .hdr/.exr file; retains the bytes for the scene cache. */
    static createFromBytes(device: Device, bytes: Uint8Array, isExr: boolean, options: EnvMapLoadOptions = {}): EnvMap {
        let image = EnvMap.decodeImage(bytes, isExr);
        if (options.equalAreaOctahedral) image = convertEqualAreaOctToLatLong(image);
        const env = new EnvMap(device, image);
        env.sourceBytes = bytes;
        env.sourceIsExr = isExr;
        env.sourceEqualAreaOctahedral = !!options.equalAreaOctahedral;
        return env;
    }

    /** Binds to gScene.envMap. */
    bindShaderData(var_: ShaderVar): void {
        const data = var_["data"] as ShaderVar;
        data["transform"] = toRows3x4(this.transform);
        data["invTransform"] = toRows3x4(this.invTransform);
        data["tint"] = this.tint;
        data["intensity"] = this.intensity;
        var_["envMap"] = this.texture;
        var_["envSampler"] = this.sampler;
    }
}
