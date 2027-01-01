# Drawing

- [Shaders](#shaders)
- [Pipelines](#pipelines)
- [Render passes](#render-passes)
- [Viewport and scissor](#viewport-and-scissor)
- [Depth](#depth)
- [Stencil](#stencil)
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

`vertexIR` and `pixelIR` are the compiled shaders' bytes. If they can't be used it
returns `nullptr`, and [a message](errors.md) says why. Free it with
`gpuFreePipeline`.

`cull` names the triangles that are **not** drawn: `CULL_CW` leaves out those
that go clockwise on screen, and draws the counter-clockwise ones. The default is
`CULL_NONE`, which draws both.

## Render passes

A render pass is a stretch of drawing to the same targets:

```cpp
gpuSetActiveTextureHeapPtr(commandBuffer, heapGpu);

gpuBeginRenderPass(commandBuffer, { .color = { { color } }, .depth = { depth } });
gpuSetPipeline(commandBuffer, pipeline);
gpuSetDepthStencilState(commandBuffer, depthState);
gpuDrawIndexedInstanced(commandBuffer, vertexData, pixelData, indices, indexCount, 1);
gpuEndRenderPass(commandBuffer);

gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_COMPUTE); // to read it in a compute shader
```

- Targets need `USAGE_COLOR_ATTACHMENT` or `USAGE_DEPTH_STENCIL_ATTACHMENT`, and
  the pipeline's formats.
- They must all be the same size.
- All pointers are GPU pointers.
- Indices are 32 bits each, or 16 with `INDEX_TYPE_UINT16` as the last argument of
  the draw. Those take half the memory, and reach 65,536 vertices. A larger mesh
  can be drawn in parts, each with its own `vertexData`.
- Between begin and end there can only be draws and setting state. Do copies,
  dispatches, barriers and `gpuSetActiveTextureHeapPtr` outside.

Each target has settings of its own:

```cpp
gpuBeginRenderPass(commandBuffer, {
    .color = {
        { .texture = color, .loadOp = LOAD_OP_LOAD },             // draw over what is there
        { .texture = normals, .clearColor = { 0.5f, 0.5f, 1, 1 } },
    },
    .depth = { .texture = depth, .storeOp = STORE_OP_DONT_CARE }, // not needed afterwards
});
```

- **`loadOp`** is what is in the target at the start. `LOAD_OP_CLEAR`, the
  default, clears it, `LOAD_OP_LOAD` keeps what was there, and
  `LOAD_OP_DONT_CARE` is for when the pass draws over all of it anyway.
- **`clearColor`** is opaque black by default, and is rounded for integer formats.
  Depth has `clearDepth`, by default 1.
- **`storeOp`** is `STORE_OP_STORE`, or `STORE_OP_DONT_CARE` when nothing reads the
  target after the pass. That can save a lot of memory traffic.

There can be up to 8 colour targets. The pixel shader then returns a struct with
`SV_Target0`, `SV_Target1` and so on.

`mip` and `layer` pick which part of a texture to draw to. The layer is one of an
array's, a cube's face, or a 3D texture's slice. For a shadow map with cascades:

```cpp
for (uint16_t cascade = 0; cascade < cascadeCount; cascade++)
{
    gpuBeginRenderPass(commandBuffer, { .depth = { .texture = shadowMaps, .layer = cascade } });
    drawCasters(commandBuffer, cascade);
    gpuEndRenderPass(commandBuffer);
}
```

A pass draws to one layer; there is no drawing to several at once.

## Viewport and scissor

Every pass starts with both as the whole target. To change them inside a pass:

```cpp
gpuSetViewport(commandBuffer, { .offset = { 8, 0 }, .size = { 8, 16 } }); // where the picture goes
gpuSetScissor(commandBuffer, { .offset = { 8, 4 }, .size = { 4, 4 } });   // what can be drawn to
```

Both are in pixels, from the top left, and `{}` is the whole target again. A
scissor may reach past the target, and one without a size draws nothing.

## Depth

```cpp
GpuDepthStencilState depthState = gpuCreateDepthStencilState({
    .depthMode = DEPTH_READ | DEPTH_WRITE,
    .depthTest = OP_LESS,
});
```

`gpuSetDepthStencilState` can be called any time, and lasts until the next one. A
command buffer starts without a depth test, and `nullptr` goes back to that.

`DEPTH_WRITE` alone writes the depth of everything drawn, and ignores `depthTest`.

For a reversed depth, where 1 is near, test with `OP_GREATER` and clear with
`.clearDepth = 0`.

For a shadow map, leave out the colour targets of both the pipeline and the pass.
The pipeline then needs no pixel shader either:

```cpp
GpuPipeline shadowPipeline = gpuCreateGraphicsPipeline(device, vertexIR, {}, { .depthFormat = FORMAT_D32_FLOAT });
```

To read a depth texture in a shader, give it `USAGE_SAMPLED` and use it as a
`Tex2D`. Shadow map comparisons are in [Samplers](samplers.md#shadow-maps).

## Stencil

The stencil is a number from 0 to 255 for each pixel, next to its depth, for
drawing only where something else was drawn. It takes a depth target with the
format `FORMAT_D32_FLOAT_S8_UINT`, also as the pipeline's `depthFormat`.

```cpp
// Writes 1 wherever it draws.
Stencil write = { .passOp = OP_REPLACE, .reference = 1 };
GpuDepthStencilState writeMask = gpuCreateDepthStencilState({ .stencilTest = true, .stencilFront = write, .stencilBack = write });

// Draws only where there is a 1.
Stencil read = { .test = OP_EQUAL, .reference = 1 };
GpuDepthStencilState insideMask = gpuCreateDepthStencilState({ .stencilTest = true, .stencilFront = read, .stencilBack = read });
```

- The front is for triangles that go counter-clockwise on screen, the back for
  clockwise ones.
- `test` compares `reference` with the stencil: `OP_LESS` passes where the
  reference is less.
- `passOp` is what happens to the stencil where a pixel is drawn, `failOp` where
  the stencil test fails, and `depthFailOp` where only the depth test does.
- The pass clears the stencil to `clearStencil`, by default 0. The depth's
  `loadOp` and `storeOp` are the stencil's too.

Shaders and copies only see the depth.

## Blending

Without a blend state, what is drawn replaces what was there. For ordinary
transparency:

```cpp
GpuBlendDesc blend = {
    .srcColorFactor = FACTOR_SRC_ALPHA,
    .dstColorFactor = FACTOR_ONE_MINUS_SRC_ALPHA,
    .srcAlphaFactor = FACTOR_ONE,
    .dstAlphaFactor = FACTOR_ONE_MINUS_SRC_ALPHA,
};
GpuBlendState transparent = gpuCreateBlendState(blend);
```

`gpuSetBlendState(commandBuffer, transparent)` can be called any time, and lasts
until the next one; `nullptr` turns blending off again. It applies to every colour
target, except those with an integer format, which can't blend.

A pipeline can also have blending built in. It then ignores `gpuSetBlendState`:

```cpp
GpuPipeline transparentPipeline = gpuCreateGraphicsPipeline(device, vertexIR, pixelIR, {
    .colorTargets = Span<ColorTarget>(&target, 1),
    .blendState = &blend,
});
```

`gpuSetBlendState` needs `VK_EXT_extended_dynamic_state3`, which most desktop GPUs
have with current drivers. On a device without it, it prints a message and does
nothing, but built-in blending still works.

## Multisampling

Create the targets and the pipeline with the same `sampleCount`, and give the
target a texture with one sample to average them into:

```cpp
gpuBeginRenderPass(commandBuffer, {
    .color = { { .texture = color4x, .storeOp = STORE_OP_DONT_CARE, .resolve = { color } } },
});
```

`STORE_OP_DONT_CARE` is for the samples, which are rarely needed once they are
averaged. Leave it out if a later pass draws on. `resolve` takes a `mip` and a
`layer` too. Integers aren't averaged: one of the samples is taken. Depth can't be
resolved.

## Indirect draws

The GPU can write what to draw. `gpuDrawIndexedInstancedIndirect` reads a
`GpuIndirectDrawArgs`, and `gpuDispatchIndirect` a `uint3`.

`gpuDrawIndexedInstancedIndirectMulti` makes many draws from an array of
arguments. It reads how many from memory as well, or makes `maxDrawCount` of them
if that pointer is `nullptr`. It never makes more than `maxDrawCount`. Each draw
has data of its own, which the shader finds with the strides it gets as a third
parameter:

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
and `gpuCreateSurface(surface, width, height)` takes it from there. When the
window's size changes, or in every frame, `gpuSetSurfaceSize(surface, width,
height)` passes it on: on Wayland, only the window knows it.
[`platform/`](../platform/) does this for GLFW and SDL3. On macOS it is a
[`CAMetalLayer`](macos.md#windows).

```cpp
GpuSwapchain swapchain = gpuCreateSwapchain(device, surface, 2);

for (uint64_t frame = 1; running(); frame++)
{
    if (frame > FRAMES_IN_FLIGHT)
        gpuWaitSemaphore(semaphore, frame - FRAMES_IN_FLIGHT);

    GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
    // ... draw to `color` ...
    if (GpuTexture image = gpuSwapchainImage(swapchain))
    {
        gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_TRANSFER);
        gpuBlitTexture(commandBuffer, image, color);
    }

    if (gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, frame) == RESULT_FAILURE)
        break; // the GPU is gone, or out of memory
    gpuPresent(swapchain, semaphore, frame);
}
```

- The image is a texture like any other, to blit or draw to, until `gpuPresent`.
- There is none while the window is minimized, for example. Go on without it: see
  [No image to draw to](errors.md#no-image-to-draw-to).
- The image may still be on screen when `gpuSwapchainImage` returns it. The next
  `gpuSubmit` makes the GPU wait until it isn't, so work that doesn't need the
  image can start sooner if it is submitted before asking for one.
- Its format is a `_UNORM` one, so what goes in it must be sRGB-encoded already.
- When the window's size changes, so does the image's: `gpuSwapchainDesc` tells
  what it is now.
- The last argument of `gpuCreateSwapchain` picks between low latency
  (`PRESENT_MODE_MAILBOX`, the default), vsync (`PRESENT_MODE_FIFO`) and tearing
  (`PRESENT_MODE_IMMEDIATE`).
- Destroy the swapchain before the surface, the window and the device.
