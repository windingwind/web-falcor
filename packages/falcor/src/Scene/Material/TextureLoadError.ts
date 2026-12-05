import { RuntimeError } from "../../Core/Error.js";

/** A material texture that was asked for and cannot be loaded (MaterialBridge.resolveTextures and the importers).
 *  Deliberate departure from native, which logs a warning and renders the material without the texture. */
export class TextureLoadError extends RuntimeError {}
