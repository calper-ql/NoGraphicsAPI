#include "RectCorner.slang"

float4 main(uint vertexId : SV_VertexID, RectData* data, RectColor* _) : SV_Position
{
    return rectCorner(data, vertexId);
}
