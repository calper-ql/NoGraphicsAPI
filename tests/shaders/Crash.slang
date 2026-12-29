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

// The number stays even. The compiler can't know, or it could leave this out.
[numthreads(1, 1, 1)] void neverEnds(uint3 thread : SV_DispatchThreadID, CrashData* data)
{
    uint before = 0;
    do
    {
        InterlockedAdd(*data->result, 2, before);
    } while (before != 1);
}
