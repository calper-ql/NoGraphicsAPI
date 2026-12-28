# Planned improvements

What NGAPI still lacks as a general-purpose library, and the order to do it in.
Every item was checked against the code on 2026-12-28. Remove an item when it
lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Order of work

| Step | What | Why then |
| --- | --- | --- |
| 1 | [Bugs](#1-bugs), with [tests](#6-tests-and-upkeep) for the untested paths | Small, and later steps build on these paths |
| 2 | [Texture views, mips, types and formats](#2-textures) | The largest gap; one design covers all of it |
| 3 | [Render pass settings, scissor, stencil](#3-render-passes-and-raster-state) | One change to `GpuRenderPassDesc` instead of several |
| 4 | [Texture creation and swapchain stalls](#5-performance-and-error-handling) | Internal, no API change |
| 5 | [Signal/wait and async queues](#4-synchronization-and-queues) | They need each other, so design them together |

Error handling (section 5) can go in alongside any step.

## 1. Bugs

- **The swapchain's format is reported as `FORMAT_NONE`.** The swapchain asks
  for `B8G8R8A8_UNORM` (since `166ddbf`), but `FORMAT` has no such value and
  `gpuVkFormatToGpuFormat` maps it to `FORMAT_NONE`. A pipeline made from
  `gpuSwapchainDesc().format` then has an undefined colour format. The `msdf`
  and `raytracing` samples do this, and validation reports
  `VUID-vkCmdDrawIndexed-pColorAttachments-08963` on their draws. Blitting into
  the swapchain is not affected. Fix: add `FORMAT_BGRA8_UNORM` to the enum and
  both conversion functions. `gpuSurfaceFormats` has the same gap.
- **`LOAD_OP_LOAD` is ignored for depth.** `gpuBeginRenderPass` always clears
  the depth target, so a second pass can't continue with the first one's depth.
- **Depth-only passes are undefined behaviour.** `gpuBeginRenderPass` takes the
  render area from `colorTargets[0]` even when there are no colour targets, as
  in a shadow map pass.
- **Acceleration structures built in one call share scratch memory.**
  `gpuBuildAccelerationStructures` gives every build the same scratch address,
  and builds in one call may overlap. Fix: give each its own range, and
  document that the scratch size is the sum.
- **Barriers leave out the mesh and task stages.** `allShaderStages` in
  `gpuBarrier` and `shaderStages` in the descriptor patch pass omit them. The
  comment there says the mesh features aren't enabled, but they now are. `STAGE`
  has no mesh or task value either, so a barrier such as compute to mesh can't
  be expressed. Fix: add both to the enum as well as to the two masks.
- **`ColorTarget::writeMask` is ignored when a blend state is set.** The
  pipeline then takes `GpuBlendDesc::colorWriteMask` for every target. Fix:
  apply both masks.
- **`gpuCreateSwapchain` ignores `images`.** The image count is always
  vk-bootstrap's default. So is the present mode (mailbox, or FIFO without it),
  so an app can't choose vsync; add that along with the fix.
- **The header needs `GPU_RAY_TRACING_EXTENSION`.** `LOAD_OP` is defined inside
  that block but `GpuRenderPassDesc` always uses it, so turning ray tracing off
  in `Config.h` doesn't compile. Fix: move the enum out of the block.

## 2. Textures

- **Views:** `gpuTextureViewDescriptor` and `gpuRWTextureViewDescriptor` ignore
  `GpuViewDesc`; every view covers the whole texture in its own format. The
  descriptor-patching path keeps one slot per texture for the same reason, so
  it has to change too.
- **Mips:** `gpuCopyToTexture`, `gpuCopyFromTexture` and `gpuBlitTexture` only
  touch mip 0, layer 0. With no per-mip views either, a mip chain can be
  neither uploaded nor generated.
- **Types:** `TEXTURE_CUBE`, `TEXTURE_2D_ARRAY` and `TEXTURE_CUBE_ARRAY` are
  declared, but become invalid Vulkan enum values.
- **Formats:** there are ten. Missing are block-compressed (BC), integer,
  R16/RG16/R32, RGBA8 sRGB and every stencil format.
- **Depth copies:** the copy and blit functions always use the colour aspect,
  so they are invalid on a depth texture.
- **Blit filter:** `gpuBlitTexture` is always nearest. Generating mips with it
  needs linear.
- **Texture limit:** 1,024 descriptors, fixed in `VulkanDevice`. It should be
  set at device creation, with a much larger default.

## 3. Render passes and raster state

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

## 4. Synchronization and queues

- **Signal and wait:** `gpuSignalAfter` and `gpuWaitBefore` abort when called.
- **Async queues:** `gpuCreateQueue` always returns the graphics queue. There is
  no way to ask for async compute or transfer.
- **GPU timestamps:** there is no way to time GPU work.

## 5. Performance and error handling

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

## 6. Tests and upkeep

- **Untested calls:** no sample or test uses meshlet pipelines, indirect draws
  or indirect dispatch. Multisampling, `resolveTargets` and `depthClear` are
  unused too.
- **Allocator:** `RangeAllocator`, `gpuReserveMemory` and `gpuMemoryStats` have
  no tests of their own.
- **Windowed paths:** CI compiles the samples but never runs them, which is how
  the swapchain format bug got in. Running them briefly under Xvfb with
  validation on finds it.
- **Multithreading:** the `multithreading` sample checks itself and needs no
  window, so CI could run it as it is.
- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware.
- **File size:** the implementation is one file of about 4,000 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.
