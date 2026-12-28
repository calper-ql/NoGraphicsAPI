# Planned improvements

What NGAPI still lacks as a general-purpose library, and the order to do it in.
Every item was checked against the code on 2026-12-28. Remove an item when it
lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Order of work

| Step | What | Why then |
| --- | --- | --- |
| 1 | [Error handling](#1-error-handling) | The largest gap left in the API |

## 1. Error handling

- **Aborts:** the library ends the host process when creating, acquiring or
  presenting a swapchain fails. These should be reported to the caller.
- **No detail:** pipeline creation returns `nullptr` with no reason. A message
  callback set by the app would cover this and the `stderr` output.

## 2. Tests and upkeep

- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware. A
  missing barrier may not show on lavapipe either. It has a single queue too:
  `tests/queues_layer.cpp` makes up others, but they don't run at the same time.
- **File size:** the implementation is one file of about 5,600 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.

## Left out on purpose

Render passes don't do these yet, and nothing has needed them so far: drawing to
several layers at once, resolving depth, reading or copying the stencil, and
blending each colour target differently.
