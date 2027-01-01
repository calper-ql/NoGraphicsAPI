// Each instance's rectangle comes after the last one's, and each draw's after the last one's.
#include "RectCorner.slang"

struct VertexOut
{
    float4 position : SV_Position;
    nointerpolation uint draw : DRAW;
};

VertexOut main(uint vertexId : SV_VertexID, uint instance : SV_InstanceID, uint draw : SV_DrawIndex, uniform RectData* data, uniform RectColor* _, uniform uint2 strides)
{
    VertexOut outVertex;
    outVertex.position = rectCorner((RectData*)((uint64_t)data + draw * strides.x) + instance, vertexId);
    outVertex.draw = draw;
    return outVertex;
}
