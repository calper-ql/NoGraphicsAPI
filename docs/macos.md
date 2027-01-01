# macOS

On macOS the library is made of Metal 4 instead of Vulkan. The header and the calls
are the same, and so are the shaders. It needs

- macOS 26 or later and a GPU with Metal 4: Apple silicon,
- no Vulkan SDK, and
- `slangc`, for your shaders. 2026.18.3 works; 2026.8 and older can't compile all of
  them for Metal.

```sh
cmake --preset macos
cmake --build build
```

A build folder from before this backend may still have `NGAPI_METAL_BACKEND` off. Pass
`-DNGAPI_METAL_BACKEND=ON` once, or start with an empty one.

## Shaders

[`compile_shader`](../ngapi/README.md#compiling-your-own-shaders) writes Metal's language
into the same file it writes SPIR-V to elsewhere, so your program loads it in the same
way. Metal compiles it when the pipeline is created.

Shaders can tell by `NGAPI_METAL`, which is defined there and in C++.

Two things that `slangc` takes for SPIR-V, but not for Metal:

- A pointer to a struct with texture indices in it, to read the textures through:
  `Set* set = &data->set; set->color[at]`. Write `data->set.color[at]`, or copy the
  struct.
- Writing one member of a mesh shader's vertex: `vertices[i].position = ...`. Write the
  vertex as a whole.

## Windows

`gpuCreateSurface` takes a `CAMetalLayer` in place of a `VkSurfaceKHR`, with its size in
pixels. Pass new sizes on with `gpuSetSurfaceSize`. `gpuVulkanInstance` returns `nullptr`.
[`platform/window_metal.mm`](../platform/window_metal.mm) does this for the samples.

## What differs

| | On macOS |
| --- | --- |
| Cooperative matrices | None, as `slangc` doesn't have them for Metal. The `learning` sample is left out |
| `TOPOLOGY_TRIANGLE_FAN` | No pipeline can be created with it |
| `gpuCreateSwapchain` | 2 or 3 images. `PRESENT_MODE_MAILBOX` is like `PRESENT_MODE_FIFO` |
| `gpuSubmit` | Work on a queue starts when the queue's last submission is done, also without a barrier |
| `gpuSignalAfter`, `gpuWaitBefore` | The wait is a whole barrier |
| `gpuDrawIndexedInstancedIndirectMulti` | Costs the CPU time for each of `maxDrawCount` |
| `SV_StartInstanceLocation` | In a multi-draw it is the draw's number, not its `firstInstance` |
| `SV_DrawIndex` | Only right in a multi-draw. In other draws it is `firstInstance`, not 0 |
| [A lost GPU](errors.md#when-the-gpu-is-gone) | The message has Metal's reason, but not where it happened |
| Markers | Always on, and without their colours |

`NGAPI_VALIDATION=1` turns on Metal's validation, which ends the program at the first
mistake. `NGAPI_FULL_BARRIERS=1` works as elsewhere.
