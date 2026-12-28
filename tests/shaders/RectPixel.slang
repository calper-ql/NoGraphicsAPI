#include "Commands.h"

float4 main(RectData* _, RectColor* data) : SV_Target
{
    return data->color;
}
