// A row of tiles, each with a texture of its own.
#include "Commands.h"
#include "Stress.h"

float4 main(float4 position : SV_Position, RectData* _, StressTile* tiles) : SV_Target
{
    uint2 pixel = uint2(position.xy);
    StressTile* tile = tiles + pixel.x / STRESS_TILE;
    int3 at = int3((tile->at.xyz + uint3(pixel % STRESS_TILE, 0)) % tile->size.xyz);
    int mip = int(tile->mip);
    int layer = int(tile->layer);
    switch (tile->use)
    {
    case STRESS_1D:
        return Tex1D(tile->index).Load(int2(at.x, mip));
    case STRESS_2D:
        return Tex2D(tile->index).Load(int3(at.xy, mip));
    case STRESS_3D:
        return Tex3D(tile->index).Load(int4(at, mip));
    case STRESS_1D_ARRAY:
        return Tex1DArray(tile->index).Load(int3(at.x, layer, mip));
    default:
        return Tex2DArray(tile->index).Load(int4(at.xy, layer, mip));
    }
}
