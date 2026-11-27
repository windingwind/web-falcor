/**
 * Preset CC0 HDRIs that `env:world` may switch to with `{"hdri": "<id>"}`. The files are not in git: stage each
 * one at v2r/hdri/<file> beside the renderer. The renderer checks the SHA-256 before it uses a file.
 * Source: Poly Haven (https://polyhaven.com/license, CC0 1.0); the licence was checked per asset when listed.
 */
export interface HdriPreset {
    readonly id: string;
    readonly file: string;
    readonly sha256: string;
    readonly sourceUrl: string;
    readonly licence: "CC0-1.0";
}

export const kHdriPresets: readonly HdriPreset[] = [
    // Outdoor, direct sun (D63 step 5 selection, 2k Radiance .hdr), high to low sun.
    { id: "derelict_highway_noon", file: "derelict_highway_noon_2k.hdr", sha256: "d90c8d9285f0b801b808dd689b194cd69427db78219b9d95d8688d0845c62ff7",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/derelict_highway_noon_2k.hdr", licence: "CC0-1.0" },
    { id: "sunny_country_road", file: "sunny_country_road_2k.hdr", sha256: "93e8875e95b7e398ca9d0b2f0203ddf5143682564cf3c11290b723c9097a3804",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/sunny_country_road_2k.hdr", licence: "CC0-1.0" },
    { id: "symmetrical_garden", file: "symmetrical_garden_2k.hdr", sha256: "ec7c670f04cbf51b46ad05eec0ca02f4ea3d4f52353ec25cccebe4e8697728c4",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/symmetrical_garden_2k.hdr", licence: "CC0-1.0" },
    { id: "bloem_olive_house", file: "bloem_olive_house_2k.hdr", sha256: "48fe50a7d1bf3de5380d5bdce1a7922d95d6a1ac58f0c5aec81cd672d0898468",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/bloem_olive_house_2k.hdr", licence: "CC0-1.0" },
    { id: "kloofendal_43d_clear", file: "kloofendal_43d_clear_2k.hdr", sha256: "46798c546452a3af86a3fa624eb01e34c325b31702383360600a35c617c908c5",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/kloofendal_43d_clear_2k.hdr", licence: "CC0-1.0" },
    { id: "teutonic_castle_moat", file: "teutonic_castle_moat_2k.hdr", sha256: "b1f85ee97668d0728ec374a0579abf5ddb1772478e8a15080c2ced08a0c3d0ab",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/teutonic_castle_moat_2k.hdr", licence: "CC0-1.0" },
    { id: "air_museum_playground", file: "air_museum_playground_2k.hdr", sha256: "641a42a1038063ddc77fe3c81b11b86cb9fd4b3dd1923dbd763f8c04cffa8674",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/air_museum_playground_2k.hdr", licence: "CC0-1.0" },
    { id: "venetian_crossroads", file: "venetian_crossroads_2k.hdr", sha256: "6f8289439f47bc7b641ec94d00e01774560d41e45724cde9c86c2fd5cb8ecb4d",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/venetian_crossroads_2k.hdr", licence: "CC0-1.0" },
    { id: "belfast_farmhouse", file: "belfast_farmhouse_2k.hdr", sha256: "bd63b9283e6777f98cf433b18f3f50bd4f75aed6c4c464af577808202a46a6b7",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/belfast_farmhouse_2k.hdr", licence: "CC0-1.0" },
    { id: "tears_of_steel_bridge", file: "tears_of_steel_bridge_2k.hdr", sha256: "22f8f46796f6f8046592361edcbeffa510da07739bd7f7fb03540b611553e2ac",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/tears_of_steel_bridge_2k.hdr", licence: "CC0-1.0" },
    { id: "sisulu", file: "sisulu_2k.hdr", sha256: "8d079e3894a20fce722b0ed53583e59bc8ae735f4bc9b8f7f2bf583d932b620c",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/sisulu_2k.hdr", licence: "CC0-1.0" },
    { id: "sunny_vondelpark", file: "sunny_vondelpark_2k.hdr", sha256: "ce32fc37046b5a119e36413ac6be7d9dbf8084ed59a983be04f113a94653f693",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/sunny_vondelpark_2k.hdr", licence: "CC0-1.0" },
    { id: "the_lost_city", file: "the_lost_city_2k.hdr", sha256: "2b4d72adcce6a3064754898a929ef06e24f6077a3a3e3af0ad5795b8a54a5569",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/the_lost_city_2k.hdr", licence: "CC0-1.0" },
    { id: "mealie_road", file: "mealie_road_2k.hdr", sha256: "8c8ceff915a10970f1b7c28ad26ab876edb6c98a627c134ad5038070e181c08d",
        sourceUrl: "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/mealie_road_2k.hdr", licence: "CC0-1.0" },
];

export const kHdriPresetIds: readonly string[] = kHdriPresets.map((preset) => preset.id);

/** Served path of a preset file (Vite serves the renderer checkout root). */
export const kHdriDirectory = "/v2r/hdri";
