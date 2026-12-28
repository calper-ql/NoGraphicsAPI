# Drawing

- [Shaders](#shaders)
- [Pipelines](#pipelines)
- [Render passes](#render-passes)
- [Depth](#depth)
- [Blending](#blending)
- [Multisampling](#multisampling)
- [Indirect draws](#indirect-draws)
- [Meshlets](#meshlets)
- [Windows](#windows)

## Shaders

There are no vertex buffers. The vertex shader gets a pointer to
[data of your own](memory.md#giving-a-shader-its-data) and reads its vertices
from there:

```cpp
struct alignas(16) VertexData
{
    float4x4 viewProjection;
    float4* positions;
    float2* uvs;
};

struct alignas(16) PixelData
{
    Tex2D albedo;
};
```

```hlsl
struct VertexOut
{
    float4 position : SV_Position;
    float2 uv;
};

VertexOut main(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID, VertexData* data, PixelData* _)
{
    VertexOut vertex;
    vertex.position = mul(data->viewProjection, data->positions[vertexId]);
    vertex.uv = data->uvs[vertexId];
    return vertex;
}
```

```hlsl
float4 main(VertexOut pixel, VertexData* _, PixelData* data) : SV_Target
{
    return aniso16Wrap().Sample(data->albedo, pixel.uv);
}
```

Both shaders have to list both pointers, the vertex data first, even if they use
only one. Their entry points are called `main`.

On screen, x goes from -1 at the left to 1 at the right, and y from -1 at the
**top** to 1 at the bottom. Depth goes from 0 to 1.

## Pipelines

A pipeline is the two shaders, the formats they draw to, and how:

```cpp
ColorTarget target = { .format = FORMAT_RGBA8_UNORM };
GpuPipeline pipeline = gpuCreateGraphicsPipeline(device, vertexIR, pixelIR, {
    .cull = CULL_CW,
    .depthFormat = FORMAT_D32_FLOAT,
    .colorTargets = Span<ColorTarget>(&target, 1),
});
```

`vertexIR` and `pixelIR` are the compiled shaders' bytes. It returns `nullptr` if
the device refuses them. Free it with `gpuFreePipeline`.

`cull` names the triangles that are **not** drawn: `CULL_CW` leaves out those
that go clockwise on screen, and draws the counter-clockwise ones. The default is
`CULL_NONE`, which draws both.

## Render passes

A render pass is a stretch of drawing to the same targets:

```cpp
gpuSetActiveTextureHeapPtr(commandBuffer, heapGpu);

gpuBeginRenderPass(commandBuffer, { .colorTargets = Span<GpuTexture>(&color, 1), .depthStencilTarget = depth });
gpuSetPipeline(commandBuffer, pipeline);
gpuSetDepthStencilState(commandBuffer, depthState);
gpuDrawIndexedInstanced(commandBuffer, vertexData, pixelData, indices, indexCount, 1);
gpuEndRenderPass(commandBuffer);

gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_COMPUTE); // to read it in a compute shader
```

- Targets need `USAGE_COLOR_ATTACHMENT` or `USAGE_DEPTH_STENCIL_ATTACHMENT`, and
  the pipeline's formats.
- They are cleared first, colour to opaque black and depth to `depthClear`.
  `.loadOp = LOAD_OP_LOAD` keeps what is in them.
- The pass draws to mip 0 of a texture's first layer or slice, and to all of it.
- Indices are 32 bits each. All pointers are GPU pointers.
- Between begin and end there can only be draws and setting state. Do copies,
  dispatches, barriers and `gpuSetActiveTextureHeapPtr` outside.

A pass can have several colour targets. The pixel shader then returns a struct
with `SV_Target0`, `SV_Target1` and so on.

## Depth

```cpp
GpuDepthStencilState depthState = gpuCreateDepthStencilState({
    .depthMode = static_cast<DEPTH_FLAGS>(DEPTH_READ | DEPTH_WRITE),
    .depthTest = OP_LESS,
});
```

Set one in every command buffer that draws, **also when there is no depth
target**. `gpuCreateDepthStencilState({})` is no depth test.

For a reversed depth, where 1 is near, test with `OP_GREATER` and clear with
`.depthClear = 0.0f`. For a shadow map, leave out the colour targets of both the
pipeline and the pass; it still needs a pixel shader, which can be empty.

To read a depth texture in a shader, give it `USAGE_SAMPLED` and use it as a
`Tex2D`. Shadow map comparisons are in [Samplers](samplers.md#shadow-maps).

## Blending

Blending is part of the pipeline. For ordinary transparency:

```cpp
GpuBlendDesc blend = {
    .srcColorFactor = FACTOR_SRC_ALPHA,
    .dstColorFactor = FACTOR_ONE_MINUS_SRC_ALPHA,
    .srcAlphaFactor = FACTOR_ONE,
    .dstAlphaFactor = FACTOR_ONE_MINUS_SRC_ALPHA,
};
GpuPipeline transparent = gpuCreateGraphicsPipeline(device, vertexIR, pixelIR, {
    .colorTargets = Span<ColorTarget>(&target, 1),
    .blendState = &blend,
});
```

It applies to every colour target. `gpuSetBlendState` isn't implemented, and ends
the program.

## Multisampling

Create the targets and the pipeline with the same `sampleCount`, and give the
pass a texture with one sample to average them into:

```cpp
gpuBeginRenderPass(commandBuffer, {
    .colorTargets = Span<GpuTexture>(&color4x, 1),
    .resolveTargets = Span<GpuTexture>(&color, 1),
});
```

The samples themselves aren't kept.

## Indirect draws

The GPU can write what to draw. `gpuDrawIndexedInstancedIndirect` reads a
`GpuIndirectDrawArgs`, and `gpuDispatchIndirect` a `uint3`.

`gpuDrawIndexedInstancedIndirectMulti` makes many draws from an array of
arguments, and reads how many from memory as well. Each draw has data of its own,
which the shader finds with the strides it gets as a third parameter:

```hlsl
float4 main(uint vertexId : SV_VertexID, uint draw : SV_DrawIndex,
    uniform ObjectData* objects, uniform MaterialData* _, uniform uint2 strides) : SV_Position
{
    ObjectData* object = (ObjectData*)((uint64_t)objects + draw * strides.x);
    return mul(object->transform, object->positions[vertexId]);
}
```

If a shader wrote the arguments, put a barrier with `HAZARD_DRAW_ARGUMENTS`
[before the draw](synchronization.md#barriers).

## Meshlets

`gpuCreateGraphicsMeshletPipeline` takes a mesh shader in place of the vertex
shader, and `gpuDrawMeshlets` starts that many groups of it. It gets the same two
pointers. There are no task shaders yet.

## Windows

A swapchain needs a Vulkan surface, which windowing libraries can make. The
functions for that are only declared if `GPU_EXPOSE_INTERNAL` is defined before
the header:

```cpp
#define GPU_EXPOSE_INTERNAL
#include "NoGraphicsAPI.h"
```

`gpuVulkanInstance()` returns the `VkInstance` to make the `VkSurfaceKHR` with,
and `gpuCreateSurface(surface, width, height)` takes it from there.
[`platform/`](../platform/) does this for GLFW and SDL3.

```cpp
GpuSwapchain swapchain = gpuCreateSwapchain(device, surface, 2);

for (uint64_t frame = 1; running(); frame++)
{
    if (frame > FRAMES_IN_FLIGHT)
        gpuWaitSemaphore(semaphore, frame - FRAMES_IN_FLIGHT);

    GpuTexture image = gpuSwapchainImage(swapchain);
    GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
    // ... draw to `color` ...
    gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER);
    gpuBlitTexture(commandBuffer, image, color);

    gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, frame);
    gpuPresent(swapchain, semaphore, frame);
}
```

- The image is a texture like any other, to blit or draw to, until `gpuPresent`.
- Its format is a `_UNORM` one, so what goes in it must be sRGB-encoded already.
- When the window's size changes, so does the image's: `gpuSwapchainDesc` tells
  what it is now.
- The last argument of `gpuCreateSwapchain` picks between low latency
  (`PRESENT_MODE_MAILBOX`, the default), vsync (`PRESENT_MODE_FIFO`) and tearing
  (`PRESENT_MODE_IMMEDIATE`).
- Destroy the swapchain before the surface, the window and the device.
