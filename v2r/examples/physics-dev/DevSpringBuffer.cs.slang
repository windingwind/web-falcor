struct Pose
{
    float4 position;
    float4 previous;
    float4 velocity;
};
RWStructuredBuffer<Pose> gBodies;

cbuffer CB
{
    float3 gOrigin;
    uint gStep;
};

static const uint kContact = 10u;

[numthreads(1, 1, 1)]
void main()
{
    // 4,096 units per metre and a fixed 1/60 s step. The cart makes contact at step 10.
    // This template models only the compression axis of a spring-loaded buffer.
    int travel = 0, previous = 0, speed = 0;
    for (uint step = kContact; step <= gStep; ++step)
    {
        if (step == kContact) speed = 12288;
        previous = travel;
        speed -= (36 * travel + 5 * speed) / 60;
        travel += speed / 60;
        if (travel < 0) { travel = 0; speed = 0; }
    }
    Pose output;
    output.position = float4(gOrigin + float3(float(travel) / 4096.f, 0.f, 0.f), 1.f);
    output.previous = float4(gOrigin + float3(float(previous) / 4096.f, 0.f, 0.f), 1.f);
    output.velocity = float4(float(speed) / 4096.f, 0.f, 0.f, 0.f);
    gBodies[0] = output;
}
