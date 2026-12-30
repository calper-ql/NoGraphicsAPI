#include "Crash.h"

// Follows a pointer that is wrong.
[numthreads(1, 1, 1)] void readPointer(uint3 thread : SV_DispatchThreadID, CrashData* data)
{
    *data->result = *data->pointer;
}

// The same, but writing.
[numthreads(1, 1, 1)] void writePointer(uint3 thread : SV_DispatchThreadID, CrashData* data)
{
    *data->pointer = 1;
}

// Nothing wrong, but it takes a while.
[numthreads(64, 1, 1)] void takesLong(uint3 thread : SV_DispatchThreadID, CrashData* data)
{
    uint value = thread.x;
    for (uint i = 0; i < 2000000; i++)
    {
        value = value * 1664525 + 1013904223;
    }
    InterlockedAdd(*data->result, value & 1);
}

// The number stays even. The compiler can't know, or it could leave this out.
[numthreads(1, 1, 1)] void neverEnds(uint3 thread : SV_DispatchThreadID, CrashData* data)
{
    uint before = 0;
    do
    {
        InterlockedAdd(*data->result, 2, before);
    } while (before != 1);
}
