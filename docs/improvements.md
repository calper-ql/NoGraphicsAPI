# Planned improvements

What NGAPI still lacks as a general-purpose library, and the order to do it in.
Every item was checked against the code on 2026-12-28. Remove an item when it
lands.

The implementation is `ngapi/src/NoGraphicsAPI_Impl.cpp`, and the public header
is `ngapi/include/NoGraphicsAPI_Impl.h`.

## Order of work

| Step | What | Why then |
| --- | --- | --- |
| 1 | [Signal/wait and async queues](#1-synchronization-and-queues) | They need each other, so design them together |

[Error handling](#2-error-handling) can go in alongside.

## 1. Synchronization and queues

- **Signal and wait:** `gpuSignalAfter` and `gpuWaitBefore` abort when called.
- **Async queues:** `gpuCreateQueue` always returns the graphics queue. There is
  no way to ask for async compute or transfer.
- **GPU timestamps:** there is no way to time GPU work.

## 2. Error handling

- **Aborts:** the library ends the host process when creating, acquiring or
  presenting a swapchain fails. These should be reported to the caller.
- **No detail:** pipeline creation returns `nullptr` with no reason. A message
  callback set by the app would cover this and the `stderr` output.

## 3. Tests and upkeep

- **Windows:** nothing builds there in CI.
- **Real GPUs:** CI only runs lavapipe, which patches descriptors. The path that
  binds them directly is only covered by running the tests on real hardware. A
  missing barrier may not show on lavapipe either.
- **File size:** the implementation is one file of about 5,000 lines. Swapchain,
  ray tracing, memory and pipelines would split out cleanly.
- **Comments:** some are written for one application and point to a
  `docs/profiling.md` that isn't in this repository.

## Left out on purpose

Render passes don't do these yet, and nothing has needed them so far: drawing to
several layers at once, resolving depth, reading or copying the stencil, and
blending each colour target differently.
