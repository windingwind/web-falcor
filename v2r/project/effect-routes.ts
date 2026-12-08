/**
 * A444: Canonical engine-node routes for the 5 effects rerouted off legacy research plugins
 * (`pixel-art`, `bloom`, `chromatic-aberration`, `film-grain`, `vignette`).
 */
export interface EngineEffectRoute {
    readonly effect: string;
    readonly legacyPassType: string;
    readonly enginePassType: "PixelateV2" | "SimplePostFX" | "SensorNoise";
    readonly defaultParams: Readonly<Record<string, unknown>>;
}

export const kReroutedEngineEffects: Readonly<Record<string, EngineEffectRoute>> = Object.freeze({
    "pixel-art": Object.freeze({
        effect: "pixel-art",
        legacyPassType: "Pixelate",
        enginePassType: "PixelateV2",
        defaultParams: Object.freeze({ block: 4, mode: "nearest" }),
    }),
    bloom: Object.freeze({
        effect: "bloom",
        legacyPassType: "Bloom",
        enginePassType: "SimplePostFX",
        defaultParams: Object.freeze({ bloomAmount: 0.5 }),
    }),
    "chromatic-aberration": Object.freeze({
        effect: "chromatic-aberration",
        legacyPassType: "ChromaticAberration",
        enginePassType: "SimplePostFX",
        defaultParams: Object.freeze({ chromaticAberrationAmount: 0.3 }),
    }),
    "film-grain": Object.freeze({
        effect: "film-grain",
        legacyPassType: "Grain",
        enginePassType: "SensorNoise",
        defaultParams: Object.freeze({ readNoise: 0.03, shotNoise: 0.08, chroma: 0 }),
    }),
    vignette: Object.freeze({
        effect: "vignette",
        legacyPassType: "Vignette",
        enginePassType: "SimplePostFX",
        defaultParams: Object.freeze({ vignetteAmount: 0.5 }),
    }),
});
