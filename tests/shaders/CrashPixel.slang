// Crash.slang's readPointer, in a render pass.
#include "Commands.h"
#include "Crash.h"

float4 main(float4 position : SV_Position, RectData* _, CrashData* data) : SV_Target
{
    return float4(float(*data->pointer), 0, 0, 1);
}
