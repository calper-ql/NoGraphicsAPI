// Shared by the rectangle shaders: the corner a vertex index (0-3) stands for.
#include "Commands.h"

float4 rectCorner(RectData* data, uint vertexId)
{
    float4 rect = data->rect;
    return float4((vertexId & 1) != 0 ? rect.z : rect.x, (vertexId & 2) != 0 ? rect.w : rect.y, data->depth, 1.0);
}
