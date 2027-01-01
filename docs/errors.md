# When something goes wrong

What fails returns `nullptr` or `RESULT_FAILURE`, and a message says why. It
doesn't end your program.

## Messages

They go to `stderr`, or to a function of yours:

```cpp
static void onMessage(const char* message)
{
    writeToLog(message);
}
```

```cpp
gpuSetMessageHook(onMessage); // first, to get all of them
gpuCreateInstance();
```

- Mistakes are explained this way too, such as a copy outside a texture. The
  command then does nothing.
- The hook is called during the call that went wrong, on the same thread. So a
  breakpoint in it shows where that is.
- It must not call the library.

## What can fail

| Call | Why |
| --- | --- |
| `gpuCreateInstance` | There is no Vulkan 1.4 (on macOS it always works) |
| `gpuCreateDevice` | No GPU has what the library needs. The message names what each one lacks |
| `gpuCreateQueue` | There is no memory left |
| `gpuMalloc` | There is no memory left, or the device doesn't allow that much at once |
| `gpuCreateTexture` | The device doesn't have [such a texture](textures.md#when-something-isnt-possible), or its memory isn't at a multiple of `gpuTextureSizeAlign`'s `align` |
| `gpuCreateComputePipeline`, `gpuCreateGraphicsPipeline`, `gpuCreateGraphicsMeshletPipeline` | A shader is empty, isn't compiled, or has no such entry point. Or there would be more than 1023 different static samplers |
| `gpuCreateSwapchain` | There is no surface, or the device can't draw to it |
| `gpuSwapchainImage` | There is no image now: see below |
| `gpuStartCommandRecording`, `gpuSubmit` | The driver is out of memory, or the GPU is gone |

For a wrong entry point, the message has the ones there are:

```
NoGraphicsAPI: can't create a pipeline: the shader has no compute entry point "mian", only "main" (compute)
```

Passing on a `nullptr` can still crash, so check for it.

## No image to draw to

`gpuSwapchainImage` returns `nullptr` while there is nothing to draw to. That is
normal while a window is minimized on Windows, and there is no message for it.
Leave out what draws to the window, and do the rest of
[the frame](drawing.md#windows) as always:

- Keep handling the window's events, or it can't come back.
- `gpuPresent` does nothing then.
- The next `gpuSwapchainImage` tries again, and rebuilds the swapchain if it has
  to. One that finds no image takes 10 ms, so that the loop doesn't keep a CPU
  core busy.

If the window was minimized when the swapchain was created, `gpuSwapchainDesc`
has its format, but a size of 0 until the first image.

If the message says that the window's surface is lost, trying again doesn't help.
Destroy the swapchain and the surface, and make new ones.

## When the GPU is gone

After the GPU crashed or hung, `gpuSubmit` and `gpuWaitSemaphore` return
`RESULT_FAILURE`, and a message comes once. That includes waiting for the work that
crashed, so what the GPU should have written isn't used by mistake. The message says
where the GPU went wrong, if the driver can tell (`VK_KHR_device_fault`, or the older
`VK_EXT_device_fault`):

```
NoGraphicsAPI: the device is lost: the GPU crashed or hung, and does no more work
  it read 0x0 to 0xfff: a null pointer, or close to one
  it was in "frame > lighting", or in a later part that didn't wait for it
  with NGAPI_FULL_BARRIERS=1 all parts wait, to know which one
```

Drivers may only know roughly where the address is, on AMD's to 4 KB, so there can
be two: the first and the last it can be. After them comes

| Message | What it can be |
| --- | --- |
| `a null pointer, or close to one` | A pointer in the shader's data wasn't set |
| `about 20 KB past a null pointer` | The same, with an index or a member |
| `in or near "particles", but at the CPU's address` | `gpuHostToDevicePointer` was forgotten |
| `about 64 KB past the end of "particles"` | An index is too large |
| `past the end of the library's copy of a texture heap` | An index into the texture heap is too large. Some GPUs need their own copy of it |
| `in or near "old level", which was freed` | Memory was used after `gpuFree`, or freed before the GPU was done with it |
| `nowhere near any memory from gpuMalloc` | The memory the pointer is in was never written, or was overwritten |
| `the driver knows of no bad address` | A shader that doesn't end, or takes longer than the driver allows |
| `the driver didn't notice` | Any of these: the GPU stopped before the work's end, but the driver called it done. Only without `VK_KHR_device_fault` |

- [Give allocations names](memory.md#allocating) to know them in the message.
- The one it names is the nearest, which needn't be the one that was meant. An
  index that is only a bit too large seldom crashes the GPU: it reads the next
  allocation, as they come from large blocks.
- With `NGAPI_VALIDATION=1`, a validation layer from before Vulkan 1.4.347 doesn't know
  `VK_KHR_device_fault`, and the library does without. If the driver then didn't notice,
  try it without validation.

The last lines say how far the GPU got in the frame, if its parts have names:

```cpp
gpuBeginMarker(commandBuffer, "lighting");
gpuSetPipeline(commandBuffer, pipeline);
gpuDispatch(commandBuffer, dataGpu, { 64, 64, 1 });
gpuEndMarker(commandBuffer);
```

- It is the first part that isn't done, on each queue that was at work. A GPU works on
  several parts at the same time, so it can also have been one after it that has no
  barrier to wait for it.
- With the environment variable `NGAPI_FULL_BARRIERS=1` every part waits for the one
  before, and the message has the one that it was. Only draws in the same render pass
  still run at the same time.
- Parts can have others inside, and end with their command buffer at the latest.
- Give all work a name, or the message can only say that it was in work without one.
- This needs `VK_AMD_buffer_marker`, which AMD's GPUs have. Without it, these lines are
  left out.

Nothing runs on the GPU any more by then, also on other queues. To go on, destroy
everything that was made with the device, and the device, and create it all again.
