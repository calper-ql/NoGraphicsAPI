// mixedTextures of Textures.slang in a pixel shader: in 8 x 8 pixels, each has a texture of its own.
#include "Commands.h"
#include "Textures.h"

STATIC_SAMPLER(nearestClamp, NEAREST, NEAREST, NEAREST, CLAMP, CLAMP, CLAMP, 1, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)

struct PixelOut
{
    float4 sampled : SV_Target0;
    float4 loaded : SV_Target1;
    float4 throughHeap : SV_Target2;
};

PixelOut main(float4 position : SV_Position, RectData* _, MixedData* data)
{
    uint2 pixel = uint2(position.xy);
    Tex2D texture = data->textures[pixel.x + 8 * pixel.y];
    PixelOut outPixel;
    outPixel.sampled = nearestClamp().Sample(texture, float2(0.5));
    outPixel.loaded = texture[uint2(0)];
    outPixel.throughHeap = textureHeap[NonUniformResourceIndex(texture.index)].Load(int3(0));
    return outPixel;
}
