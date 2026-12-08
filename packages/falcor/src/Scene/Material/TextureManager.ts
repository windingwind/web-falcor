/**
 * Material texture manager mirroring Falcor/Utils/Image/TextureManager.h in
 * role, adapted to WGSL, which has no binding arrays (§6.2): material textures
 * live in up to kMaxTextureBuckets texture_2d_arrays, one per GPU format and
 * size ("buckets"), and a per-texture info row selects bucket and layer.
 *
 * BC textures (DDS) keep their compressed full-resolution mip chains, as native
 * uploads them; buckets are keyed by exact format, block-padded size and mip
 * count, so no tiling is needed. Decoded images share RGBA8 (sRGB or linear)
 * buckets per power-of-two size class; a smaller texture tiles its layer, so
 * bilinear filtering at its edges wraps like repeat addressing and, when the
 * tiles fill the layer exactly (power-of-two sizes), the layer's mips are the
 * texture's own mips; samplers take LODs from the texture's own size
 * (texInfo uvScale). Buckets split at the array-layer limit; beyond the binding
 * budget, compressed textures fall back to their decoded image.
 */

import { encodeMaterialTextureSampler, MaterialTextureSamplerFeatures, usesDefaultMaterialTextureSampler, type MaterialTextureSampler } from "./MaterialTextureSampler.js";
import type { Device } from "../../Core/API/Device.js";
import { Texture } from "../../Core/API/Texture.js";
import { MemoryType, ResourceBindFlags, ResourceType } from "../../Core/API/Types.js";
import { ResourceFormat } from "../../Core/API/Formats.js";
import { RuntimeError } from "../../Core/Error.js";
import { AssetCategory, AssetResolver } from "../../Core/AssetResolver.js";
import { Logger } from "../../Utils/Logger.js";
import { Buffer } from "../../Core/API/Buffer.js";
import { TextureAnalyzer, TextureAnalyzerResult } from "../../Utils/Image/TextureAnalyzer.js";

/** Decodes one image file; the default handles what createImageBitmap reads. */
export type ImageDecoder = (bytes: Uint8Array, blob: Blob, url: string) => Promise<ImageBitmap>;
const decodeWithBrowser: ImageDecoder = (_bytes, blob) => createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });

export interface TextureSource {
    /** Authored state associated with this material texture handle, independent of its image. */
    sampler?: MaterialTextureSampler;
    /** Decoded image (CPU consumers: alpha analysis, readback; the GPU fallback for compressed data). */
    bitmap: ImageBitmap;
    srgb: boolean;
    /** Original compressed bytes when available (lossless SceneCache path). */
    bytes?: Uint8Array;
    /** Block-compressed full-resolution mip chain, uploaded as is (DDS). */
    compressed?: { format: ResourceFormat; width: number; height: number; levels: Uint8Array[] };
    /** The source file was a DDS (the SceneCache stores `bytes` as DDS, not PNG). */
    dds?: boolean;
    /** The source file was a KTX2 container (the SceneCache stores `bytes` as KTX2, not PNG). */
    ktx2?: boolean;
    /** False when `bitmap` is a non-exact placeholder for a GPU-only format (BC6H/BC7); over-budget fallback refuses it (A216 K2). */
    previewExact?: boolean;
    /** Mip levels 1.. of a `<MIP>` file set (bitmap is mip 0), uploaded as is. */
    mips?: ImageBitmap[];
}

/** TextureAnalyzer::Result subset: constancy per channel mask (R 1, G 2, B 4, A 8) and the value. */
export interface TextureAnalysis {
    value: [number, number, number, number];
    minAlpha: number;
    maxAlpha: number;
    hasAlpha: boolean;
    isConstant(mask: number): boolean;
    /** How the texture was analysed: BC data as uploaded, or a decoded image uploaded as RGBA8 (both on the GPU). */
    path: "gpu-bc" | "gpu-rgba8";
}

/** Texture arrays bound to the material system (the shader declares this many). */
export const kMaxTextureBuckets = 16;

/** One material texture array and whether its mips must be generated. */
export interface TextureBucket {
    texture: Texture;
    generateMips: boolean;
}

export class TextureManager {
    private sources: TextureSource[] = [];
    private analyses = new Map<number, TextureAnalysis>();
    /** readLinearPixels results (emissive textures, re-read on every LightCollection rebuild). */
    private linearPixels = new Map<number, { width: number; height: number; rgb: Float32Array }>();
    /** Each texture's format in the built arrays (BC data, or the decoded image past the binding budget). */
    private gpuFormats = new Map<number, ResourceFormat>();

    /** The texture's format as bound after build(), else its source format. */
    getGpuFormat(textureID: number): ResourceFormat | undefined {
        const src = this.sources[textureID];
        return this.gpuFormats.get(textureID) ?? (src ? (src.compressed?.format ?? (src.srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm)) : undefined);
    }

    /** Registers a texture; returns its textureID (array layer). */
    addTexture(source: TextureSource): number {
        this.sources.push(source);
        return this.sources.length - 1;
    }

    /**
     * Mirrors TextureManager::loadTexture: a `<MIP>` path loads mip0, mip1, ... until a file is
     * missing, as one texture with those levels. Returns the texture ID, or undefined (with native's
     * warning) when nothing is found. §9: single images always get generated mips (texture-LOD).
     */
    async loadTexture(path: string, _generateMipLevels: boolean, loadAsSRGB: boolean, resolver = AssetResolver.getDefaultResolver(), baseUrl = "", decode = decodeWithBrowser): Promise<number | undefined> {
        const load = async (p: string): Promise<ImageBitmap | null> => {
            const url = (await resolver.resolvePath(p, AssetCategory.Any)) || (baseUrl ? `${baseUrl}/${p}` : p);
            const res = await fetch(url).catch(() => null);
            if (!res?.ok) return null;
            const blob = await res.blob();
            return decode(new Uint8Array(await blob.arrayBuffer()), blob, url);
        };
        const levels: ImageBitmap[] = [];
        if (path.includes("<MIP>")) {
            for (let bitmap; (bitmap = await load(path.replace("<MIP>", `mip${levels.length}`))); ) levels.push(bitmap);
        } else {
            const bitmap = await load(path);
            if (bitmap) levels.push(bitmap);
        }
        if (levels.length === 0) {
            Logger.warning(`Can't find texture file '${path}'.`);
            return undefined;
        }
        return this.addTexture({ bitmap: levels[0]!, srgb: loadAsSRGB, mips: levels.length > 1 ? levels.slice(1) : undefined });
    }

    get samplerFeatures(): number {
        let flags = 0;
        for (const { sampler } of this.sources) {
            if (!sampler || usesDefaultMaterialTextureSampler(sampler)) continue;
            flags |= MaterialTextureSamplerFeatures.Authored;
            if (sampler.magFilter === "linear" || sampler.minFilter === "linear") flags |= MaterialTextureSamplerFeatures.Linear;
            if (sampler.mipFilter === "linear") flags |= MaterialTextureSamplerFeatures.LinearMip;
        }
        return flags;
    }

    get count(): number {
        return this.sources.length;
    }

    /** Returns the raw source (displacement needs a standalone texture). */
    getSource(textureID: number): TextureSource | undefined {
        return this.sources[textureID];
    }

    /**
     * The texture as linear float RGB (sRGB-decoded when flagged), read from the GPU by prepareLinearPixels. Mip 0, the
     * texels the material arrays hold. A texture that was not prepared is a named error: there is no CPU read of the
     * image (a 2D canvas can return transparent black under GPU pressure, which would zero the emissive power silently).
     */
    readLinearPixels(textureID: number): { width: number; height: number; rgb: Float32Array } | null {
        if (!this.sources[textureID]) return null;
        const pixels = this.linearPixels.get(textureID);
        if (!pixels) throw new RuntimeError(`TextureManager: texture ${textureID} has not been read; await prepareLinearPixels(device, [${textureID}]) first`);
        return pixels;
    }

    /**
     * Reads the given textures back for CPU-side integration (emissive triangle flux): each image is uploaded as RGBA8
     * Unorm exactly like build() uploads it (straight alpha, no colour conversion), read back from the GPU and decoded
     * (sRGB when flagged). A failed upload or readback, an empty or oversize image and a lost device throw.
     */
    async prepareLinearPixels(device: Device, textureIDs: Iterable<number>): Promise<void> {
        const gpu = device.gpuDevice;
        const pending = [...new Set(textureIDs)].filter((id) => !this.linearPixels.has(id));
        if (pending.length === 0) return;
        for (const id of pending) {
            const src = this.sources[id];
            if (!src) throw new RuntimeError(`TextureManager: prepareLinearPixels: no texture ${id}`);
            const { width, height } = src.bitmap;
            if (width < 1 || height < 1) throw new RuntimeError(`TextureManager: texture ${id} has no texels (${width}x${height}; a closed or empty image)`);
            if (width > gpu.limits.maxTextureDimension2D || height > gpu.limits.maxTextureDimension2D) throw new RuntimeError(`TextureManager: texture ${id} (${width}x${height}) exceeds the device's 2D texture limit ${gpu.limits.maxTextureDimension2D}`);
        }
        if ((await Promise.race([gpu.lost, Promise.resolve(null)])) !== null) throw new RuntimeError(`TextureManager: GPU device lost before reading ${pending.length} texture(s)`);
        for (const id of pending) {
            const { bitmap, srgb } = this.sources[id]!;
            const { width, height } = bitmap;
            gpu.pushErrorScope("out-of-memory");
            gpu.pushErrorScope("validation");
            let bytes: Uint8Array | undefined;
            let failure: unknown;
            let texture: Texture | undefined;
            try {
                // Image uploads (copyExternalImageToTexture) need RenderAttachment.
                texture = new Texture(device, { type: ResourceType.Texture2D, width, height, format: ResourceFormat.RGBA8Unorm, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget });
                device.renderContext.submitBeforeQueueWrite();
                gpu.queue.copyExternalImageToTexture({ source: bitmap }, { texture: texture.gpuTexture }, { width, height, depthOrArrayLayers: 1 });
                bytes = await device.renderContext.readTextureSubresource(texture, 0);
            } catch (error) {
                failure = error;
            }
            const validation = await gpu.popErrorScope();
            const memory = await gpu.popErrorScope();
            texture?.destroy();
            const gpuError = validation ?? memory;
            if (failure !== undefined || gpuError !== null || !bytes || bytes.length !== width * height * 4) {
                const why = failure !== undefined ? (failure instanceof Error ? failure.message : String(failure)) : gpuError ? `GPU ${gpuError.constructor.name}: ${gpuError.message}` : "no or short readback";
                throw new RuntimeError(`TextureManager: GPU read of texture ${id} (${width}x${height}) failed: ${why}`);
            }
            const decode = (b: number) => {
                const c = b / 255;
                return srgb ? (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)) : c;
            };
            const rgb = new Float32Array(width * height * 3);
            for (let i = 0; i < width * height; i++) {
                rgb[i * 3] = decode(bytes[i * 4]!);
                rgb[i * 3 + 1] = decode(bytes[i * 4 + 1]!);
                rgb[i * 3 + 2] = decode(bytes[i * 4 + 2]!);
            }
            this.linearPixels.set(id, { width, height, rgb });
            Logger.debug(`TextureManager: texture ${id} read on the GPU for CPU integration (${width}x${height})`);
        }
    }

    /**
     * TextureAnalyzer's result for a texture: per-channel constancy over the image, the constant
     * value (the first texel, sRGB-decoded like a GPU load) and whether the format has alpha.
     * The texture must have been analysed by prepareAnalyses; there is no CPU analysis path, so the result never
     * depends on the browser's decoder or canvas state. Null for an unknown textureID.
     */
    analyze(textureID: number): TextureAnalysis | null {
        if (!this.sources[textureID]) return null;
        const analysis = this.analyses.get(textureID);
        if (!analysis) throw new RuntimeError(`TextureManager: texture ${textureID} has not been analysed; await prepareAnalyses(device) first`);
        return analysis;
    }

    /**
     * Analyzes the given textures (all by default) as native's TextureAnalyzer sees them: on the GPU, from the texels
     * the material arrays hold. BC data is analysed as uploaded (hardware-decoded); every other image is uploaded as
     * RGBA8 (sRGB or linear like its material slot, straight alpha, as build() uploads it). One path: an unsupported
     * source, a failed upload or analysis, or a lost device throws, and nothing falls back to another reader.
     */
    async prepareAnalyses(device: Device, textureIDs: Iterable<number> = this.sources.keys()): Promise<void> {
        const pending: number[] = [];
        const limit = device.gpuDevice.limits.maxTextureDimension2D;
        for (const id of textureIDs) {
            if (!this.sources[id]) throw new RuntimeError(`TextureManager: prepareAnalyses: no texture ${id}`);
            if (this.analyses.has(id)) continue;
            const { width, height } = this.analysisExtent(id);
            if (width < 1 || height < 1) throw new RuntimeError(`TextureManager: texture ${id} has no texels (${width}x${height}; a closed or empty image)`);
            if (width > limit || height > limit) throw new RuntimeError(`TextureManager: texture ${id} (${width}x${height}) exceeds the device's 2D texture limit ${limit}`);
            pending.push(id);
        }
        if (pending.length === 0) return;
        if ((await Promise.race([device.gpuDevice.lost, Promise.resolve(null)])) !== null) throw new RuntimeError(`TextureManager: GPU device lost before analysing ${pending.length} texture(s)`);
        await this.analyzeOnGpu(device, pending);
    }

    /** Texels of mip 0 as uploaded for analysis (BC: padded to whole blocks, analysed at the real extent). */
    private analysisExtent(id: number): { width: number; height: number; bytes: number } {
        const src = this.sources[id]!;
        const w = src.compressed ? Math.ceil(src.compressed.width / 4) * 4 : src.bitmap.width;
        const h = src.compressed ? Math.ceil(src.compressed.height / 4) * 4 : src.bitmap.height;
        return { width: w, height: h, bytes: w * h * 4 };
    }

    /** Runs TextureAnalyzer over mip 0, in batches bounded by count and by uploaded bytes. */
    private async analyzeOnGpu(device: Device, ids: number[]): Promise<void> {
        const kBatch = 64;
        const kBatchBytes = 256 * 1024 * 1024;
        const analyzer = new TextureAnalyzer(device);
        const result = new Buffer(device, { size: kBatch * 64, bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.UnorderedAccess, memoryType: MemoryType.DeviceLocal });
        try {
            for (let i = 0; i < ids.length; ) {
                const batch: number[] = [];
                for (let bytes = 0; i < ids.length && batch.length < kBatch; i++) {
                    const size = this.analysisExtent(ids[i]!).bytes;
                    if (batch.length > 0 && bytes + size > kBatchBytes) break;
                    batch.push(ids[i]!);
                    bytes += size;
                }
                await this.analyzeBatch(device, analyzer, result, batch);
            }
        } finally {
            result.destroy();
        }
    }

    private async analyzeBatch(device: Device, analyzer: TextureAnalyzer, result: Buffer, batch: number[]): Promise<void> {
        const gpu = device.gpuDevice;
        const label = `textures ${batch[0]}..${batch.at(-1)} (${batch.length})`;
        gpu.pushErrorScope("out-of-memory");
        gpu.pushErrorScope("validation");
        const textures: Texture[] = [];
        let bytes: Uint8Array | undefined;
        let failure: unknown;
        try {
            batch.forEach((id) => {
                const src = this.sources[id]!;
                const { width, height } = this.analysisExtent(id);
                if (src.compressed) {
                    // WebGPU BC textures span whole blocks: upload padded, analyze the real extent.
                    const c = src.compressed;
                    const t = new Texture(device, { type: ResourceType.Texture2D, width, height, format: c.format, bindFlags: ResourceBindFlags.ShaderResource });
                    t.setSubresourceBlob(0, 0, c.levels[0]!);
                    textures.push(t);
                    return;
                }
                const t = new Texture(device, {
                    type: ResourceType.Texture2D,
                    width,
                    height,
                    format: src.srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm,
                    // Image uploads (copyExternalImageToTexture) need RenderAttachment.
                    bindFlags: ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
                });
                device.renderContext.submitBeforeQueueWrite();
                gpu.queue.copyExternalImageToTexture({ source: src.bitmap }, { texture: t.gpuTexture }, { width, height, depthOrArrayLayers: 1 });
                textures.push(t);
            });
            analyzer.clear(device.renderContext, result, 0, batch.length);
            batch.forEach((id, k) => {
                const { width, height } = this.sources[id]!.compressed ?? this.sources[id]!.bitmap;
                analyzer.analyze(device.renderContext, textures[k]!, 0, 0, result, k * 64, false, [width, height]);
            });
            bytes = new Uint8Array((await device.renderContext.readBuffer(result)).buffer);
        } catch (error) {
            failure = error;
        }
        const validation = await gpu.popErrorScope();
        const memory = await gpu.popErrorScope();
        textures.forEach((t) => t.destroy());
        const gpuError = validation ?? memory;
        if (failure !== undefined || gpuError !== null || !bytes) {
            const why = failure !== undefined ? (failure instanceof Error ? failure.message : String(failure)) : gpuError ? `GPU ${gpuError.constructor.name}: ${gpuError.message}` : "no readback";
            throw new RuntimeError(`TextureManager: GPU analysis of ${label} failed: ${why}`);
        }
        batch.forEach((id, k) => this.storeGpuAnalysis(id, TextureAnalyzerResult.fromBytes(bytes, k * 64)));
    }

    private storeGpuAnalysis(textureID: number, r: TextureAnalyzerResult): void {
        const compressed = this.sources[textureID]!.compressed;
        // BC1/BC4/BC5 carry no alpha (doesFormatHaveAlpha); decoded images are analysed as RGBA8.
        const noAlpha = compressed !== undefined && [ResourceFormat.BC1Unorm, ResourceFormat.BC1UnormSrgb, ResourceFormat.BC4Unorm, ResourceFormat.BC4Snorm, ResourceFormat.BC5Unorm, ResourceFormat.BC5Snorm].includes(compressed.format);
        const path = compressed ? "gpu-bc" : "gpu-rgba8";
        Logger.debug(`TextureManager: texture ${textureID} analysed on the GPU (${path})`);
        this.analyses.set(textureID, {
            value: [r.value[0], r.value[1], r.value[2], noAlpha ? 1 : r.value[3]],
            minAlpha: noAlpha ? 1 : r.minValue[3],
            maxAlpha: noAlpha ? 1 : r.maxValue[3],
            hasAlpha: !noAlpha,
            isConstant: (mask: number) => r.isConstant(mask),
            path,
        });
    }

    /**
     * Min/max of the alpha channel (mirrors the TextureAnalyzer result used by
     * BasicMaterial::optimizeTexture to decide the alpha mode). Null until the texture has been analysed
     * (prepareAnalyses), which native treats as the full [0,1] range.
     */
    getAlphaRange(textureID: number): [number, number] | null {
        const a = this.analyses.get(textureID);
        return a ? [a.minAlpha, a.maxAlpha] : null;
    }

    /**
     * Builds the bucket arrays (at least one, with a white fallback) plus per-texture
     * info: uv scale (textures smaller than the layer sit top-left), bucket * 2 + 1
     * when the tiles fill the layer exactly, and the layer. Mirrors native per-slot
     * sRGB semantics — normal/specular maps must NOT be sRGB-decoded on sample.
     */
    build(device: Device): { buckets: TextureBucket[]; texInfo: Float32Array } {
        const maxLayers = device.gpuDevice.limits.maxTextureArrayLayers;
        // compressed: a DDS chain; mipSet: a `<MIP>` file set. Both keep their own levels at their exact size.
        type Bucket = { key: string; compressed: boolean; mipSet: boolean; format: ResourceFormat; width: number; height: number; mips: number; members: number[] };
        const byKey = new Map<string, Bucket[]>();
        const place = (id: number, useCompressed: boolean) => {
            const src = this.sources[id]!;
            const c = useCompressed ? src.compressed : undefined;
            const m = useCompressed && !c ? src.mips : undefined;
            const pow2 = (n: number) => 1 << Math.ceil(Math.log2(Math.max(1, n)));
            const size = c ? [Math.ceil(c.width / 4) * 4, Math.ceil(c.height / 4) * 4] : m ? [src.bitmap.width, src.bitmap.height] : [pow2(Math.max(src.bitmap.width, src.bitmap.height)), 0];
            const format = c ? c.format : src.srgb ? ResourceFormat.RGBA8UnormSrgb : ResourceFormat.RGBA8Unorm;
            const mips = c ? c.levels.length : m ? m.length + 1 : 0;
            const key = `${format}|${size[0]}x${size[1]}|${mips}${m ? "|set" : ""}`;
            const list = byKey.get(key) ?? [];
            byKey.set(key, list);
            let b = list.at(-1);
            if (!b || b.members.length >= maxLayers) {
                b = { key, compressed: !!c, mipSet: !!m, format, width: size[0]!, height: size[1]!, mips, members: [] };
                list.push(b);
            }
            b.members.push(id);
        };
        this.sources.forEach((s, id) => place(id, !!s.compressed || !!s.mips));
        // Over the binding budget: move the smallest compressed buckets to the decoded images.
        const all = () => [...byKey.values()].flat();
        const remove = (b: Bucket) => {
            const list = byKey.get(b.key)!;
            list.splice(list.indexOf(b), 1);
            if (list.length === 0) byKey.delete(b.key);
        };
        while (all().length > kMaxTextureBuckets) {
            const smallest = all().filter((b) => b.compressed || b.mipSet).sort((a, b) => a.members.length - b.members.length)[0];
            if (smallest) {
                for (const id of smallest.members) {
                    if (this.sources[id]?.previewExact === false) {
                        throw new RuntimeError(
                            `TextureManager: cannot demote BC6H/BC7 compressed texture ${id} to CPU preview (exceeded ${kMaxTextureBuckets}-bucket binding budget)`,
                        );
                    }
                }
                remove(smallest);
                for (const id of smallest.members) place(id, false);
                continue;
            }
            // Then fold the smallest RGBA size class into the next larger one of its format (tiled).
            const rgba = all().filter((b) => !b.compressed && !b.mipSet).sort((a, b) => a.width - b.width);
            const from = rgba.find((b) => rgba.some((o) => o !== b && o.format === b.format && o.width > b.width && o.members.length + b.members.length <= maxLayers));
            if (!from) break;
            const into = rgba.find((o) => o !== from && o.format === from.format && o.width > from.width && o.members.length + from.members.length <= maxLayers)!;
            remove(from);
            into.members.push(...from.members);
        }
        const buckets = all();
        if (buckets.length > kMaxTextureBuckets) throw new RuntimeError(`TextureManager: ${buckets.length} texture sizes/formats exceed the ${kMaxTextureBuckets} material texture arrays`);

        const texInfo = new Float32Array(Math.max(this.sources.length, 1) * 4);
        texInfo.set([1, 1, 0, 0]);
        const out: TextureBucket[] = buckets.map((b, bucketIndex) => {
            // RGBA buckets: the size class's square layer; tiles repeat smaller textures.
            const own = b.compressed || b.mipSet;
            const width = b.width;
            const height = own ? b.height : b.width;
            const texture = new Texture(device, {
                type: ResourceType.Texture2D,
                width,
                height,
                arraySize: b.members.length,
                // Compressed: the file's own chain. RGBA: the full chain, generated post-upload
                // (texture-LOD modes need real mips).
                mipLevels: own ? b.mips : Math.floor(Math.log2(Math.max(width, height))) + 1,
                format: b.format,
                // Image uploads (copyExternalImageToTexture) need RenderAttachment.
                bindFlags: b.compressed ? ResourceBindFlags.ShaderResource : ResourceBindFlags.ShaderResource | ResourceBindFlags.RenderTarget,
                name: `TextureManager::materialTextures${bucketIndex}`,
            });
            b.members.forEach((id) => this.gpuFormats.set(id, b.format));
            b.members.forEach((id, layer) => {
                const src = this.sources[id]!;
                const sampler = encodeMaterialTextureSampler(src.sampler);
                device.renderContext.submitBeforeQueueWrite();
                if (b.compressed) {
                    const c = src.compressed!;
                    c.levels.forEach((data, mip) => texture.setSubresourceBlob(mip, layer, data));
                    texInfo.set([c.width / width, c.height / height, sampler + bucketIndex * 2 + (c.width === width && c.height === height ? 1 : 0), layer], id * 4);
                    return;
                }
                if (b.mipSet) {
                    [src.bitmap, ...src.mips!].forEach((bitmap, mip) =>
                        device.gpuDevice.queue.copyExternalImageToTexture({ source: bitmap }, { texture: texture.gpuTexture, mipLevel: mip, origin: { x: 0, y: 0, z: layer } }, { width: bitmap.width, height: bitmap.height, depthOrArrayLayers: 1 }),
                    );
                    texInfo.set([1, 1, sampler + bucketIndex * 2 + 1, layer], id * 4);
                    return;
                }
                const { width: tw, height: th } = src.bitmap;
                for (let y = 0; y < height; y += th)
                    for (let x = 0; x < width; x += tw)
                        device.gpuDevice.queue.copyExternalImageToTexture(
                            { source: src.bitmap },
                            { texture: texture.gpuTexture, origin: { x, y, z: layer } },
                            { width: Math.min(tw, width - x), height: Math.min(th, height - y), depthOrArrayLayers: 1 },
                        );
                const exact = width % tw === 0 && height % th === 0;
                texInfo.set([tw / width, th / height, sampler + bucketIndex * 2 + (exact ? 1 : 0), layer], id * 4);
            });
            return { texture, generateMips: !own };
        });
        if (out.length === 0) {
            const texture = new Texture(device, { type: ResourceType.Texture2D, width: 1, height: 1, arraySize: 1, mipLevels: 1, format: ResourceFormat.RGBA8UnormSrgb, bindFlags: ResourceBindFlags.ShaderResource, name: "TextureManager::materialTextures0" });
            device.renderContext.submitBeforeQueueWrite();
            device.gpuDevice.queue.writeTexture({ texture: texture.gpuTexture }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1 });
            out.push({ texture, generateMips: false });
        }
        return { buckets: out, texInfo };
    }
}
