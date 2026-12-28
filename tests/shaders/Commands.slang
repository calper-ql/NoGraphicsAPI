#include "Commands.h"

[numthreads(4, 1, 1)] void countThreads(uint3 threadId : SV_DispatchThreadID, CountData* data)
{
    InterlockedAdd(*data->counter, 1);
}

    [numthreads(1, 1, 1)] void copyRect(uint3 threadId : SV_DispatchThreadID, CopyRectData* data)
{
    *data->dst = *data->src;
}

[numthreads(1, 1, 1)] void traceRays(uint3 threadId : SV_DispatchThreadID, TraceData* data)
{
    RayDesc ray;
    ray.Origin = float3(data->origins[threadId.x].xy, -1.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 10.0;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(data->tlas), RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
    }
    data->results[threadId.x] = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedInstanceID() + 1 : 0;
}
