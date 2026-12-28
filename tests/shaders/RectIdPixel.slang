// Draws to a second target of integers too, which can't be blended.
#include "Commands.h"

struct PixelOut
{
    float4 color : SV_Target0;
    uint id : SV_Target1;
};

PixelOut main(RectData* _, RectColor* data)
{
    PixelOut outPixel;
    outPixel.color = data->color;
    outPixel.id = 7;
    return outPixel;
}
