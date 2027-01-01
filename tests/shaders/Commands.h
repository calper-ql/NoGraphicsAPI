#ifndef TESTS_SHADERS_COMMANDS_H
#define TESTS_SHADERS_COMMANDS_H

#include "NoGraphicsAPI.h"

// A rectangle (x0, y0, x1, y1 in clip space) at one depth. The explicit padding
// gives it the same array stride in C++ and on the GPU.
struct alignas(16) RectData
{
    float4 rect;
    float depth;
    float3 padding;
};

struct alignas(16) RectColor
{
    float4 color;
};

// countThreads: adds one to *counter per thread.
struct alignas(16) CountData
{
    uint* counter;
};

// copyRect: *dst = *src.
struct alignas(16) CopyRectData
{
    RectData* src;
    RectData* dst;
};

// traceRays: a ray along +z from (origins[i].xy, -1); results[i] is the hit
// instance's ID plus one, or 0 for a miss.
struct alignas(16) TraceData
{
    AccelerationStructure tlas;
    float4* origins;
    uint* results;
};

#endif // TESTS_SHADERS_COMMANDS_H
