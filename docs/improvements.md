# Planned improvements

What NGAPI still lacks as a general-purpose library, and the order to do it in.
Every item was checked against the code on 2026-12-28. Remove an item when it
lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Order of work

| Step | What | Why then |
| --- | --- | --- |
| 1 | [Texture views, mips, types and formats](#1-textures) | The largest gap; one design covers all of it |
| 2 | [Render pass settings, scissor, stencil](#2-render-passes-and-raster-state) | One change to `GpuRenderPassDesc` instead of several |
| 3 | [Texture creation and swapchain stalls](#4-performance-and-error-handling) | Internal, no API change |
| 4 | [Signal/wait and async queues](#3-synchronization-and-queues) | They need each other, so design them together |

Error handling (section 4) can go in alongside any step.

## 1. Textures

- **Views:** `gpuTextureViewDescriptor` and `gpuRWTextureViewDescriptor` ignore
  `GpuViewDesc`; every view covers the whole texture in its own format. The
  descriptor-patching path keeps one slot per texture for the same reason, so
  it has to change too.
- **Mips:** `gpuCopyToTexture`, `gpuCopyFromTexture` and `gpuBlitTexture` only
  touch mip 0, layer 0. With no per-mip views either, a mip chain can be
  neither uploaded nor generated.
- **Types:** `TEXTURE_CUBE`, `TEXTURE_2D_ARRAY` and `TEXTURE_CUBE_ARRAY` are
  declared, but become invalid Vulkan enum values.
- **Formats:** there are eleven. Missing are block-compressed (BC), integer,
  R16/RG16/R32, RGBA8 sRGB and every stencil format.
- **Depth copies:** the copy and blit functions always use the colour aspect,
  so they are invalid on a depth texture.
- **Blit filter:** `gpuBlitTexture` is always nearest. Generating mips with it
  needs linear.
- **Texture limit:** 1,024 descriptors, fixed in `VulkanDevice`. It should be
  set at device creation, with a much larger default.

## 2. Render passes and raster state

- **Per-target settings:** one `loadOp` covers every target, storing can't be
  turned off (except by resolving), and colour always clears to opaque black.
  Each target needs its own load op, store op and clear value.
- **Scissor and viewport:** both are always the full target. They are already
  dynamic state, so this only needs API calls.
- **Stencil:** `gpuSetDepthStencilState` sets it, but no render pass attaches a
  stencil target, and `OP` lacks replace, increment, decrement and invert. It
  also turns the stencil test off when both faces test `OP_ALWAYS`, which is the
  usual way to write a mask, so it needs an explicit enable.
- **Separate blend state:** `gpuSetBlendState` aborts when called. Blending only
  works through `GpuRasterDesc::blendState`.
- **Depth-only pipelines:** `gpuCreateGraphicsPipeline` needs a pixel shader,
  even for a shadow map, where it does nothing.
- **Indirect multi-draw limit:** `gpuDrawIndexedInstancedIndirectMulti` takes no
  maximum draw count, so Vulkan is told it may read arguments up to the end of
  their memory block. Synchronization validation can then report hazards on
  memory the draw never reads.

## 3. Synchronization and queues

- **Signal and wait:** `gpuSignalAfter` and `gpuWaitBefore` abort when called.
- **Async queues:** `gpuCreateQueue` always returns the graphics queue. There is
  no way to ask for async compute or transfer.
- **GPU timestamps:** there is no way to time GPU work.

## 4. Performance and error handling

### Performance

- **Texture creation stalls the GPU.** `gpuCreateTexture` submits a layout
  transition and waits for the graphics queue to go idle, for every texture.
  Fix: record the pending transitions at the start of the next submission.
- **Swapchain acquire blocks the CPU.** `gpuSwapchainImage` waits on a fence
  straight after acquiring. Fix: make the next submission wait on a semaphore.
  `gpuPresent` resets the image's command buffer on the assumption that its last
  present has finished, which this fence backs up, so it then needs a check of
  its own.

### Error handling

- **Aborts:** the library ends the host process when it runs out of texture
  descriptors, or when creating, acquiring or presenting a swapchain fails.
  These should be reported to the caller.
- **Unchecked results:** `gpuCreateTexture` doesn't check image, memory binding
  or view creation, so a failure returns a broken texture instead of `nullptr`.
  `gpuSubmit` ignores the result of `vkQueueSubmit`, so a lost device goes
  unnoticed there.
- **No detail:** pipeline creation returns `nullptr` with no reason. A message
  callback set by the app would cover this and the `stderr` output.

## 5. Tests and upkeep

- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware. A
  missing barrier may not show on lavapipe either.
- **File size:** the implementation is one file of about 4,000 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.
