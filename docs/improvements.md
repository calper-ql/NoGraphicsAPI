# Planned improvements

What NGAPI still lacks as a general-purpose library, and the order to do it in.
Every item was checked against the code on 2026-12-28. Remove an item when it
lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Order of work

| Step | What | Why then |
| --- | --- | --- |
| 1 | [Render pass settings, scissor, stencil](#1-render-passes-and-raster-state) | One change to `GpuRenderPassDesc` instead of several |
| 2 | [Texture creation and swapchain stalls](#3-performance-and-error-handling) | Internal, no API change |
| 3 | [Signal/wait and async queues](#2-synchronization-and-queues) | They need each other, so design them together |

Error handling (section 3) can go in alongside any step.

## 1. Render passes and raster state

- **Drawing to any part of a texture:** a pass always draws to mip 0 of the
  first layer or slice, so shadow map cascades, cube faces and mips can't be
  drawn to. Each target needs a mip and a layer.
- **Per-target settings:** one `loadOp` covers every target, storing can't be
  turned off (except by resolving), and colour always clears to opaque black.
  Each target needs its own load op, store op and clear value.
- **Scissor and viewport:** both are always the full target. They are already
  dynamic state, so this only needs API calls.
- **Stencil:** `gpuSetDepthStencilState` sets it, but there are no stencil
  formats, no render pass attaches a stencil target, and `OP` lacks replace,
  increment, decrement and invert. It also turns the stencil test off when both
  faces test `OP_ALWAYS`, which is the usual way to write a mask, so it needs an
  explicit enable.
- **Separate blend state:** `gpuSetBlendState` aborts when called. Blending only
  works through `GpuRasterDesc::blendState`.
- **Depth-only pipelines:** `gpuCreateGraphicsPipeline` needs a pixel shader,
  even for a shadow map, where it does nothing.
- **Indirect multi-draw limit:** `gpuDrawIndexedInstancedIndirectMulti` takes no
  maximum draw count, so Vulkan is told it may read arguments up to the end of
  their memory block. Synchronization validation can then report hazards on
  memory the draw never reads.

## 2. Synchronization and queues

- **Signal and wait:** `gpuSignalAfter` and `gpuWaitBefore` abort when called.
- **Async queues:** `gpuCreateQueue` always returns the graphics queue. There is
  no way to ask for async compute or transfer.
- **GPU timestamps:** there is no way to time GPU work.

## 3. Performance and error handling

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

- **Aborts:** the library ends the host process when creating, acquiring or
  presenting a swapchain fails. These should be reported to the caller.
- **Unchecked results:** `gpuSubmit` ignores the result of `vkQueueSubmit`, so a
  lost device goes unnoticed there.
- **No detail:** pipeline creation returns `nullptr` with no reason. A message
  callback set by the app would cover this and the `stderr` output.

## 4. Tests and upkeep

- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware. A
  missing barrier may not show on lavapipe either.
- **File size:** the implementation is one file of about 4,500 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.
