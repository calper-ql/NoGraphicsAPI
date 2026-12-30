# Ray tracing

Any shader can trace rays with a ray query. There are no ray tracing pipelines.

Rays are traced through a *top-level* acceleration structure, which places
*bottom-level* ones in the world. Those hold the triangles.

## Bottom level: triangles

```cpp
GpuAccelerationStructureTrianglesDesc triangles = {
    .vertexDataGpu = verticesGpu,
    .vertexCount = vertexCount,
    .vertexStride = sizeof(float3),
    .vertexFormat = FORMAT_RGB32_FLOAT,
    .indexDataGpu = indicesGpu,
    .indexType = INDEX_TYPE_UINT32,
};
GpuAccelerationStructureBuildRange triangleRange = { .primitiveCount = indexCount / 3 };
GpuAccelerationStructureDesc blasDesc = {
    .type = TYPE_BOTTOM_LEVEL,
    .blasDesc = {
        .type = GEOMETRY_TYPE_TRIANGLES,
        .triangles = Span<GpuAccelerationStructureTrianglesDesc>(&triangles, 1),
    },
    .buildRanges = Span<GpuAccelerationStructureBuildRange>(&triangleRange, 1),
};

GpuAccelerationStructureSizes blasSize = gpuAccelerationStructureSizes(device, blasDesc);
void* blasMemory = gpuMalloc(device, blasSize.size, MEMORY_GPU);
GpuAccelerationStructure blas = gpuCreateAccelerationStructure(device, blasDesc, blasMemory, blasSize.size);
```

## Top level: instances

An instance is a bottom-level structure, by its memory, at a place in the world:

```cpp
auto instances = static_cast<GpuAccelerationStructureInstanceDesc*>(
    gpuMalloc(device, instanceCount * sizeof(GpuAccelerationStructureInstanceDesc)));
for (uint32_t i = 0; i < instanceCount; i++)
{
    instances[i] = {
        .transform = { { 1, 0, 0, 2.0f * i }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } }, // rows; the last column moves it
        .instanceID = i,
        .instanceMask = 0xFF, // seen by rays whose mask has any of these bits
        .blasAddress = blasMemory,
    };
}

GpuAccelerationStructureBuildRange instanceRange = { .primitiveCount = instanceCount };
GpuAccelerationStructureDesc tlasDesc = {
    .type = TYPE_TOP_LEVEL,
    .tlasDesc = { .instancesGpu = gpuHostToDevicePointer(device, instances) },
    .buildRanges = Span<GpuAccelerationStructureBuildRange>(&instanceRange, 1),
};

GpuAccelerationStructureSizes tlasSize = gpuAccelerationStructureSizes(device, tlasDesc);
void* tlasMemory = gpuMalloc(device, tlasSize.size, MEMORY_GPU);
GpuAccelerationStructure tlas = gpuCreateAccelerationStructure(device, tlasDesc, tlasMemory, tlasSize.size);
```

## Building

The GPU builds them, the bottom level first, with some memory to work in:

```cpp
void* scratch = gpuMalloc(device, std::max(blasSize.buildScratchSize, tlasSize.buildScratchSize), MEMORY_GPU);

gpuBuildAccelerationStructures(commandBuffer, Span<GpuAccelerationStructure>(&blas, 1), scratch, MODE_BUILD);
gpuBarrier(commandBuffer, STAGE_ACCELERATION_STRUCTURE_BUILD, STAGE_ACCELERATION_STRUCTURE_BUILD, HAZARD_ACCELERATION_STRUCTURE);
gpuBuildAccelerationStructures(commandBuffer, Span<GpuAccelerationStructure>(&tlas, 1), scratch, MODE_BUILD);
gpuBarrier(commandBuffer, STAGE_ACCELERATION_STRUCTURE_BUILD, STAGE_COMPUTE, HAZARD_ACCELERATION_STRUCTURE);
```

- Several structures in one call are built side by side, so `scratch` must then
  hold the sum of their sizes.
- To move things, write the new transforms and build the top level again with
  `MODE_UPDATE`. It is faster, and needs `updateScratchSize`.
- Free the scratch memory when the build has run. The structures' memory, and
  the instances if you update them, has to stay. Destroy a structure before
  freeing its memory.

## Tracing

Give the shader the top-level structure's memory:

```cpp
struct alignas(16) TraceData
{
    AccelerationStructure tlas;
    float* distances;
};
```

```cpp
data->tlas = tlasMemory;
```

```hlsl
[numthreads(1, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID, TraceData* data)
{
    RayDesc ray;
    ray.Origin = float3(0.25, 0.25, -1.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 1000.0;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(data->tlas), RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
    }
    bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    data->distances[thread.x] = hit ? query.CommittedRayT() : -1.0;
}
```

`CommittedInstanceID()`, `CommittedPrimitiveIndex()` and
`CommittedTriangleBarycentrics()` tell what was hit and where. The
[ray tracing sample](../samples/raytracing/) uses them to shade a scene.
