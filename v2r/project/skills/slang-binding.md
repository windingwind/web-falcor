# Slang bindings

Start at the reported shader location and the first compiler error. Slang syntax is HLSL-like. Match each shader binding name and resource type in the TypeScript pass and the Slang module. In compute, bound the dispatch and check the pixel coordinates before accessing a texture.
Use skill template for the TypeScript/Slang structure. Keep shader source in its own file and use its filename as the module source path so diagnostics can point to it.
