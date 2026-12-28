#include "Commands.h"

struct PixelIn
{
    float4 position : SV_Position;
    nointerpolation uint draw : DRAW;
};

float4 main(PixelIn inPixel, uniform RectData* _, uniform RectColor* data, uniform uint2 strides) : SV_Target
{
    return ((RectColor*)((uint64_t)data + inPixel.draw * strides.y))->color;
}
