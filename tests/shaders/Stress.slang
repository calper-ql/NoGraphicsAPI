#include "Stress.h"

[numthreads(64, 1, 1)] void simulate(uint3 at : SV_DispatchThreadID, StressSimulateData* data)
{
    uint number = data->from != nullptr ? data->from[at.x] : 0;
    data->to[at.x] = stressStep(number, at.x);
}

[numthreads(8, 8, 1)] void paint(uint3 at : SV_DispatchThreadID, StressPaintData* data)
{
    uint texel = stressTexel(data->id, 0, 0, at.x, at.y);
    data->image[at.xy] = float4(uint4(texel, texel >> 8, texel >> 16, texel >> 24) & 0xff) / 255.0;
}

[numthreads(8, 8, 1)] void post(uint3 at : SV_DispatchThreadID, StressPostData* data)
{
    if (all(at.xy < data->size))
    {
        data->to[at.xy] = data->from[at.xy];
    }
}
