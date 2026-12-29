# Planned improvements

What is still to be done for NGAPI as a general-purpose library. Every item was
checked against the code on 2026-12-29. Remove an item when it lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Tests and upkeep

- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware. A
  missing barrier may not show on lavapipe either. It has a single queue too:
  `tests/queues_layer.cpp` makes up others, but they don't run at the same time.
- **Out of memory:** `gpuStartCommandRecording` doesn't notice when the driver has
  no memory for another command buffer, and can crash later.
- **File size:** the implementation is one file of about 5,900 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.

## Left out on purpose

Render passes don't do these yet, and nothing has needed them so far: drawing to
several layers at once, resolving depth, reading or copying the stencil, and
blending each colour target differently.
