// gpuDrawIndexedInstancedIndirectMulti: each draw's data is its index times the
// stride past the first one's.
#include "RectCorner.slang"

struct VertexOut
{
    float4 position : SV_Position;
    nointerpolation uint draw : DRAW;
};

VertexOut main(uint vertexId : SV_VertexID, uint draw : SV_DrawIndex, uniform RectData* data, uniform RectColor* _, uniform uint2 strides)
{
    VertexOut outVertex;
    outVertex.position = rectCorner((RectData*)((uint64_t)data + draw * strides.x), vertexId);
    outVertex.draw = draw;
    return outVertex;
}
