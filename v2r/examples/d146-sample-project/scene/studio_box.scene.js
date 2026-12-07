/**
 * Self-contained Falcor JS scene for the D146 sample project.
 * Contains a studio floor, backdrop, a hero sphere, a hero cube, and one baseline point light.
 * All artistic lighting, material, camera, and timing adjustments live in `graph.ts` as explicit nodes.
 */
export default function ({ sceneBuilder, StandardMaterial, TriangleMesh, Transform, PointLight, Camera, float3, float4 }) {
    const floorMat = StandardMaterial("Floor");
    floorMat.baseColor = float4(0.35, 0.37, 0.40, 1);
    floorMat.roughness = 0.75;
    floorMat.metallic = 0.0;

    const backdropMat = StandardMaterial("Backdrop");
    backdropMat.baseColor = float4(0.22, 0.27, 0.36, 1);
    backdropMat.roughness = 0.85;
    backdropMat.metallic = 0.0;

    const heroSphereMat = StandardMaterial("HeroSphere");
    heroSphereMat.baseColor = float4(0.75, 0.45, 0.30, 1);
    heroSphereMat.roughness = 0.35;
    heroSphereMat.metallic = 0.15;

    const heroCubeMat = StandardMaterial("HeroCube");
    heroCubeMat.baseColor = float4(0.30, 0.58, 0.72, 1);
    heroCubeMat.roughness = 0.45;
    heroCubeMat.metallic = 0.1;

    const floorMesh = TriangleMesh.createQuad(float3(8, 8, 1));
    sceneBuilder.addMeshInstance(
        sceneBuilder.addNode("Floor", Transform({ translation: float3(0, -1, 0), rotationEulerDeg: float3(-90, 0, 0) })),
        sceneBuilder.addTriangleMesh(floorMesh, floorMat),
    );

    const backdropMesh = TriangleMesh.createQuad(float3(8, 6, 1));
    sceneBuilder.addMeshInstance(
        sceneBuilder.addNode("Backdrop", Transform({ translation: float3(0, 1.5, -2.5) })),
        sceneBuilder.addTriangleMesh(backdropMesh, backdropMat),
    );

    const sphereMesh = TriangleMesh.createSphere(0.75, 24, 16);
    sceneBuilder.addMeshInstance(
        sceneBuilder.addNode("HeroSphere", Transform({ translation: float3(-0.7, -0.25, 0.1) })),
        sceneBuilder.addTriangleMesh(sphereMesh, heroSphereMat),
    );

    const cubeMesh = TriangleMesh.createCube(float3(1.0, 1.0, 1.0));
    sceneBuilder.addMeshInstance(
        sceneBuilder.addNode("HeroCube", Transform({ translation: float3(0.85, -0.5, -0.35), rotationEulerDeg: float3(0, 28, 0) })),
        sceneBuilder.addTriangleMesh(cubeMesh, heroCubeMat),
    );

    const key = PointLight("KeyLight");
    key.position = float3(2.2, 3.0, 2.5);
    key.intensity = float3(12, 12, 12);
    sceneBuilder.addLight(key);

    const cam = Camera("MainCamera");
    cam.position = float3(0, 0.6, 3.6);
    cam.target = float3(0, -0.15, 0);
    cam.up = float3(0, 1, 0);
    cam.focalLength = 35;
    sceneBuilder.addCamera(cam);
}
