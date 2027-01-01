# NGAPI documentation

New here? Run the first example in the [main README](../README.md#windowless-usage),
then read the guides in this order.

| Guide | What it covers |
| --- | --- |
| [Memory and shader data](memory.md) | `gpuMalloc`, CPU and GPU pointers, how shaders get their data |
| [Textures](textures.md) | Every type, mips, copies, views, formats, the texture heap |
| [Samplers](samplers.md) | Declaring samplers in shader code |
| [Drawing](drawing.md) | Pipelines, render passes, depth, stencil, blending, indirect draws, meshlets, windows |
| [Synchronization](synchronization.md) | Submitting work, waiting for it, frames in flight, more queues, barriers, timing |
| [Ray tracing](raytracing.md) | Building acceleration structures and tracing rays |
| [When something goes wrong](errors.md) | Messages, what can fail, minimized windows, a lost GPU |
| [macOS](macos.md) | What it needs there, and what differs |
| [Multithreading](multithreading.md) | What can be called from which thread, and how that was made to work |
| [Planned improvements](improvements.md) | What is still to be done |

Building the library into your project, and compiling shaders for it, is in
[ngapi/README.md](../ngapi/README.md).

## Finding mistakes

The library explains many mistakes itself, on `stderr` or
[wherever you want](errors.md#messages).

Set the environment variable `NGAPI_VALIDATION=1` to turn on Vulkan's validation
layers. They report most mistakes, but few missing barriers. It makes everything
much slower, so it is off by default.

`NGAPI_FULL_BARRIERS=1` helps to find out whether something is wrong because of a
[missing barrier](synchronization.md#finding-a-missing-barrier).

`NGAPI_MARKERS=1` shows the names from `gpuBeginMarker` and `gpuInsertMarker` in
tools such as RenderDoc. After a crash of the GPU, the message has the one from
`gpuBeginMarker` that it was in, [without this too](errors.md#when-the-gpu-is-gone).
