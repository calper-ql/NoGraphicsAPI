// One rectangle per mesh workgroup.
#include "RectCorner.slang"

struct VertexOut
{
    float4 position : SV_Position;
};

[outputtopology("triangle")]
    [numthreads(1, 1, 1)] void
    main(uint3 group : SV_GroupID, RectData* data, RectColor* _, OutputVertices<VertexOut, 4> vertices, OutputIndices<uint3, 2> triangles)
{
    SetMeshOutputCounts(4, 2);
    for (uint i = 0; i < 4; i++)
    {
        VertexOut vertex;
        vertex.position = rectCorner(data + group.x, i);
        vertices[i] = vertex; // as a whole: slang can't write a member alone for Metal
    }
    triangles[0] = uint3(0, 1, 2);
    triangles[1] = uint3(2, 1, 3);
}
