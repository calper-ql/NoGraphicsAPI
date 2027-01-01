# Changelog

What changed in each version, and what to write instead where your program has to
change.

The number is in [`NoGraphicsAPI.h`](ngapi/include/NoGraphicsAPI.h), as
`NGAPI_VERSION_MAJOR`, `NGAPI_VERSION_MINOR` and `NGAPI_VERSION_PATCH`, for C++ and
shaders. While it starts with 0, the middle one goes up when programs have to
change, and the last one for everything else.

## 0.1.3

### New

- The library works on [macOS](docs/macos.md), with Metal 4.

### Fixed

- In a `STATIC_SAMPLER`, a `lodBias`, `minLod` or `maxLod` beyond its range now
  becomes the closest value in it. A `lodBias` of 8 became -8 and a `minLod` of
  16 became 0, and with a value that was too low the shader used a sampler that
  isn't there, which could crash it.
- A `maxAnisotropy` above 16 is 16. One of 32 was off and changed the border color.
- Address modes of 5 to 7, a border color of 3 and comparisons of 9 to 15, which
  don't exist, made the library read past the end of a table, or went to the
  driver as they were. They now count as `WRAP`, `TRANSPARENT_BLACK` and
  `COMPARE_NONE`.

## 0.1.2

### New

- The indexed draws take [indices of 16 bits](docs/drawing.md#render-passes) too,
  with `INDEX_TYPE_UINT16` as the last argument.

## 0.1.1

### New

- `GpuMemoryStats::available`: how much memory the driver
  [can still give](docs/memory.md#how-much-is-left) your program.

## 0.1.0

The first version with a number. The [guides](docs/README.md) are about everything
in it. The rest of this entry is for programs written for an older commit: it
compares with `f8166b8`, from 22 November 2026.

### What no longer compiles

| Before | Now |
| --- | --- |
| `GpuRenderPassDesc::colorTargets`, `loadOp` and `resolveTargets` | `color`, where [each target](docs/drawing.md#render-passes) has its own `texture`, `loadOp` and `resolve` |
| `GpuRenderPassDesc::depthStencilTarget` and `depthClear` | `depth`, with `texture` and `clearDepth` |
| `GpuRasterDesc::stencilFormat` | Only `depthFormat`: `FORMAT_D32_FLOAT_S8_UINT` has a stencil |
| `gpuDrawIndexedInstancedIndirectMulti(...)` | The same, with `maxDrawCount`, the most draws it may make, after `drawCountGpu` |

A render pass, for example:

```cpp
// Before
GpuTexture targets[] = { color, normals };
gpuBeginRenderPass(commandBuffer, { .colorTargets = Span<GpuTexture>(targets, 2), .depthStencilTarget = depth, .depthClear = 0.0f });

// Now
gpuBeginRenderPass(commandBuffer, { .color = { { color }, { normals } }, .depth = { .texture = depth, .clearDepth = 0.0f } });
```

### What compiles, but does something else

- **Culling:** `CULL_CCW` and `CULL_CW` cull the triangles they name. They used to
  draw those and cull the others, so switch to the other one.
- **Failing:** the library no longer ends the program. Calls return `nullptr` or
  `RESULT_FAILURE`, and [a message](docs/errors.md) says why, so check for it.
- **Windows:** `gpuSwapchainImage` returns `nullptr` while there is
  [no image](docs/errors.md#no-image-to-draw-to). It used to wait for one.
- **Memory for textures:** `gpuCreateTexture` returns `nullptr` if the memory isn't
  at a multiple of the `align` from `gpuTextureSizeAlign`. Pass that to `gpuMalloc`.
- **Freeing memory:** the driver gets memory back that nothing is left in, so using
  it after `gpuFree` can crash the GPU. Destroy textures and acceleration
  structures before freeing the memory they are in.
- **Views:** the settings in `GpuViewDesc` count. They used to be ignored.
- **Loading depth:** `LOAD_OP_LOAD` keeps what was in the depth target. It used to
  be cleared all the same.
- **Multisampling:** the samples are kept after they are averaged. Set `storeOp` to
  `STORE_OP_DONT_CARE` if nothing needs them.
- **Stencil:** it does nothing without `GpuDepthStencilDesc::stencilTest`.
- **Acceleration structures:** several in one `gpuBuildAccelerationStructures` need
  scratch memory for the sum of their sizes, no longer for the largest.
- **Compiling shaders:** with `slangc` 2026.4 to 2026.10.2, neighbouring pixels that
  use different textures [read the wrong ones](ngapi/README.md#compiling-your-own-shaders).

### New

- [Textures](docs/textures.md) of every type, with mips, arrays, views, parts of
  them in copies and blits, and 27 more formats. `Tex2D`, `RWTex3D` and the like
  are indices into the heap that know what is there. The heap has room for 65,536
  textures instead of 1,024.
- [Render passes](docs/drawing.md#render-passes) to any mip or layer, `gpuSetViewport`,
  `gpuSetScissor`, the stencil, and `gpuSetBlendState`.
- [Compute and transfer queues](docs/synchronization.md#more-queues), queues that
  wait for each other, `gpuSignalAfter` and `gpuWaitBefore`, and `gpuWriteTimestamp`.
- `gpuSetMessageHook`, names for memory, a list of what was never freed, and after a
  crash of the GPU [a message](docs/errors.md#when-the-gpu-is-gone) with the bad
  address and the part of the frame it was in, where the driver can tell.
- `NGAPI_FULL_BARRIERS=1`, to [find a missing barrier](docs/synchronization.md#finding-a-missing-barrier).
- A choice of present mode for swapchains, and the number of images.
- `gpuSetSurfaceSize`, for programs that make [their own windows](docs/drawing.md#windows):
  on Wayland, a swapchain doesn't follow the window's size without it.
- It runs without a window system.

### Faster

- Creating a texture and getting a swapchain's image no longer wait for the GPU.
