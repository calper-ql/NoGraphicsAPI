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
| `gpuCreateInstance` | There is no Vulkan 1.4 |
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
`RESULT_FAILURE`, and this comes once:

```
NoGraphicsAPI: the device is lost: the GPU crashed or hung, and does no more work
```

To go on, destroy everything that was made with the device, and the device, and
create it all again.
