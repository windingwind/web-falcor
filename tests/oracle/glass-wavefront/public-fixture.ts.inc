
// Appended to the public Glass suite in each independently archived engine.
gpuTest("GlassRefraction.A196Gate3", async ({device}) => {
    const { Buffer: FalcorBuffer, TextureManager, TextureHandleMode, packTextureHandle, MemoryType } = await import("@web-falcor/falcor");
    const width=32, height=32, size=width*height, stride=56;
    const publish = (name:string, value:Uint32Array|Float32Array) => {
        const bytes=new Uint8Array(value.buffer,value.byteOffset,value.byteLength);
        for(let i=0;i<bytes.length;i+=8192)
            console.info("A196_PUBLIC "+JSON.stringify([name,i,bytes.length,btoa(String.fromCharCode(...bytes.subarray(i,i+8192)))]));
    };
    for(const panel of ["open","dark","emissive","stacked","mapped-clip"]) {
        const meshes=[horizontalQuad(0,4,0),horizontalQuad(kSlabTop,kGlassHalfSize,1)];
        const roof=(y:number, material:number) => quad([[-.7,y,-1.7],[.7,y,-1.7],[.7,y,-.4],[-.7,y,-.4]],material,[0,-1,0]);
        if(panel!=="open") meshes.push(roof(1,2));
        if(panel==="stacked") meshes.push(roof(.75,3),roof(.85,3));
        const textures=new TextureManager();
        const clipped=panel==="mapped-clip";
        const texNormal=clipped ? packTextureHandle(TextureHandleMode.Texture,textures.addTexture({
            bitmap:await createImageBitmap(new ImageData(new Uint8ClampedArray([155,128,252,255]),1,1)),srgb:false
        })) : undefined;
        const scene=new Scene(device,meshes,[
            {basic:{baseColor:new float4(.6,.4,.3,1),specular:new float4(0,.2,0,0)},
             extension:{clearcoat:{factor:.8,roughness:.2,texNormal},anisotropy:{strength:.25,rotation:.1}}},
            glassMaterialDesc({...kClearGlass,ior:1,thinSurface:true}),
            {header:{emissive:panel!=="dark"},basic:{emissive:panel!=="dark"?new float3(.75,.4,.2):new float3(0,0,0),
                baseColor:new float4(0,0,0,1)}},
            {header:{alphaBlend:true,doubleSided:true},basic:{baseColor:new float4(.2,.6,.8,.25),specular:new float4(0,.4,0,0)}}
        ],[],textures);
        scene.setEnvMap(new EnvMap(device,{width:1,height:1,data:new Float32Array([...kSkyColor,1])}));
        setCamera(scene,kSlabCamera);
        const color=device.createTexture2D(width,height,ResourceFormat.RGBA32Float,1,1,new Float32Array(size*4),ResourceBindFlags.ShaderResource);
        const observation=device.createBuffer(size*stride*4,ResourceBindFlags.UnorderedAccess);
        (globalThis as any).a196Parity=observation;
        const clipEntries=new Float32Array(4*scene.getGeometryInstanceCount());
        if (clipped) clipEntries.set([.5,1,0,1],8);
        const clip=clipped ? device.createBuffer(clipEntries.byteLength,ResourceBindFlags.ShaderResource,MemoryType.DeviceLocal,clipEntries) : undefined;
        const graph=new RenderGraph(device,"PublicGlassGate3");
        try {
            graph.onResize(width,height);
            graph.addPass(createGBuffer(device),"G");
            graph.addPass(createPass(device,"GlassRefraction",{roughRays:1,thicknessModel:"Thin",
                reflectionSource:"EnvMap",requirePrefiltered:false}),"Glass");
            graph.addEdge("G.vbuffer","Glass.vbuffer"); graph.setInput("Glass.color",color);
            if(clip) for(const node of ["G","Glass"]) graph.setInput(node+".clipBuffer",clip);
            for(const port of ["dst","transmission","refractedPixel"]) graph.markOutput("Glass."+port);
            graph.setScene(scene); graph.execute(device.renderContext);
            for(const port of ["dst","transmission","refractedPixel"]) publish(panel+"/"+port,await read(device,graph.getOutput("Glass."+port)!));
            const records=graph.getOutputResource("Glass__ReceiverShading.records");
            if(records instanceof FalcorBuffer) {
                const b=await records.getBlob();
                const words=new Uint32Array(b.buffer,b.byteOffset,b.byteLength/4),rgb=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
                const lit=await (graph.getOutputResource("Glass__SharpHitLighting.litHits") as import("@web-falcor/falcor").Buffer).getBlob();
                const hitRGB=new Float32Array(lit.buffer,lit.byteOffset,lit.byteLength/4);
                const out=new Uint32Array(size*stride),val=new Float32Array(out.buffer);
                for(let y=0;y<height;y++) for(let x=0;x<width;x++) {
                    const pixel=y*64+x, header=pixel*36*4, rec=header+24, addr=(y*width+x)*stride;
                    if(!words[header]||!words[header+1]||words[rec+19]!<2) continue;
                    out[addr]=1;
                    for(let c=0;c<3;c++) {
                        const d=words[rec+19]===3 ? Math.fround(rgb[rec+c]!*Math.fround(1-rgb[rec+11]!)):rgb[rec+c]!;
                        val[addr+4+c]=d*rgb[rec+3]!;
                    }
                    for(let lobe=0;lobe<2;lobe++) {
                        const a=rec+(5+5*lobe)*4, o=addr+(2+6*lobe)*4;
                        if(words[a+7]) {
                            out.set(words.subarray(a,a+8),o);
                            for(let c=0;c<3;c++) {
                                const light=hitRGB[(pixel*4+lobe)*4+c]!;
                                val[o+16+c]=rgb[a+8+c]!*light;
                                val[o+20+c]=light;
                            }
                        }
                        val.set(rgb.subarray(a+12,a+15),o+8);
                        val.set(rgb.subarray(a+16,a+19),o+12);
                    }
                }
                publish(panel+"/receiver",out);
            } else {
                const bytes=await observation.getBlob();
                publish(panel+"/receiver",new Uint32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4));
            }
        } finally { graph.releaseResources(device.renderContext); observation.destroy();color.destroy();clip?.destroy(); }
    }
    const crossTile = [
        ["slab",stripeScene(device,kSeeThroughGlass),{thicknessModel:"Slab",thickness:kSeeThroughThickness}],
        ["body",sphereScene(device),{thicknessModel:"Material"}],
        ["blur",lineScene(device,kRoughGlass),{}],
        ["offscreen",glassScene(device,kTintedGlass,kSlabCamera,true),{...kScreenSpace,thicknessModel:"Slab",thickness:.8,offscreen:"EnvMap"}],
    ] as const;
    for(const [name,scene,properties] of crossTile) {
        const observation=device.createBuffer(kSize*kSize*stride*4,ResourceBindFlags.UnorderedAccess);
        (globalThis as any).a196Parity=observation;
        const fixture=new GlassFixture(device,scene,properties);
        try {
            const frame=await fixture.render({color:unusualImage()});
            if(!frame.transmission.some(v=>v>0)) throw Error(name+" has no glass pixels");
            for(const port of ["dst","transmission","refractedPixel"] as const) publish(name+"/"+port,frame[port]);
        } finally { fixture.graph.releaseResources(device.renderContext); observation.destroy(); }
    }
});
