# Synchronization

Work is recorded into command buffers and submitted. The GPU then runs it later,
and largely all at once. There are two things to take care of: the CPU waiting
for the GPU, with semaphores, and the GPU waiting for itself, with barriers.

## Submitting and waiting

```cpp
GpuQueue queue = gpuCreateQueue(device);
GpuSemaphore semaphore = gpuCreateSemaphore(device, 0);

GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
// ... record ...
gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, 1);

gpuWaitSemaphore(semaphore, 1); // until all of it has run
```

A semaphore is a number that goes up. `gpuSubmit` sets it to the given value when
the work is done, and `gpuWaitSemaphore` waits until it is that high.

- Submit every command buffer once. It is gone after that; start a new one.
- Count up by one with each submit. The library takes command buffers back for
  reuse when a wait shows they are done, and stops at the first number that was
  skipped.
- `gpuSubmit` returns `RESULT_FAILURE` if the driver is out of memory or the
  device is lost. The command buffers are gone then too, and the semaphore won't
  get to that value, so don't wait for it.
- `gpuWaitSemaphore` takes a timeout in nanoseconds, and returns
  `RESULT_FAILURE` when it runs out.
- All queues are the same one for now: more of them don't run more at once.

Until the wait returns, don't free or change what the work uses: memory,
textures, pipelines, heap entries. After it, the CPU can read what the GPU wrote
to `MEMORY_READBACK`.

What the CPU writes before `gpuSubmit`, the GPU sees. That needs no barrier.

## Frames in flight

Waiting for each frame before starting the next leaves the CPU and the GPU idle
in turn. Instead, let the CPU be a frame ahead, with separate data for each frame
that can be on the GPU:

```cpp
constexpr uint64_t FRAMES_IN_FLIGHT = 2;
auto frames = static_cast<FrameData*>(gpuMalloc(device, FRAMES_IN_FLIGHT * sizeof(FrameData)));

for (uint64_t frame = 1; running(); frame++)
{
    // The frame that last used this slot has to be done with it.
    if (frame > FRAMES_IN_FLIGHT)
        gpuWaitSemaphore(semaphore, frame - FRAMES_IN_FLIGHT);

    FrameData* data = &frames[frame % FRAMES_IN_FLIGHT];
    data->time = frame / 60.0f;

    GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
    gpuSetPipeline(commandBuffer, pipeline);
    gpuDispatch(commandBuffer, gpuHostToDevicePointer(device, data), { 1, 1, 1 });
    gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, frame);
}
```

What only the GPU writes, such as a depth texture, can be shared by the frames,
with barriers.

## Barriers

Commands overlap unless told otherwise. When one uses what another wrote, put a
barrier between them, naming the stage that wrote and the stage that uses it:

```cpp
gpuDispatch(commandBuffer, simulate, { 64, 1, 1 });
gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_COMPUTE);
gpuDispatch(commandBuffer, sort, { 64, 1, 1 });
```

It holds for all memory and textures, so there is nothing to list. It also holds
between command buffers: everything submitted earlier counts as before it.

| Stage | What runs there |
| --- | --- |
| `STAGE_TRANSFER` | `gpuMemCpy`, texture copies and blits |
| `STAGE_COMPUTE` | Compute shaders |
| `STAGE_VERTEX_SHADER`, `STAGE_PIXEL_SHADER`, `STAGE_MESH_SHADER` | Those shaders |
| `STAGE_RASTER_COLOR_OUT` | Drawing to render targets, the depth target too |
| `STAGE_ACCELERATION_STRUCTURE_BUILD` | [Ray tracing](raytracing.md) builds |

Some uses aren't in any of these stages. A last argument adds them:

| Hazard | When what was written is |
| --- | --- |
| `HAZARD_DRAW_ARGUMENTS` | the arguments of an indirect draw or dispatch |
| `HAZARD_DEPTH_STENCIL` | a depth target that the next render pass tests against |
| `HAZARD_DESCRIPTORS` | a texture heap, written by the GPU |
| `HAZARD_ACCELERATION_STRUCTURE` | an acceleration structure, to trace or to build another from |

The usual ones:

```cpp
// An uploaded texture or buffer, to use in a pixel shader
gpuBarrier(commandBuffer, STAGE_TRANSFER, STAGE_PIXEL_SHADER);

// What was drawn, to read in a compute shader
gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_COMPUTE);

// What a compute shader wrote, to copy or present
gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_TRANSFER);

// Draw arguments that a compute shader wrote
gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_VERTEX_SHADER, HAZARD_DRAW_ARGUMENTS);
```

Barriers can't be inside a render pass. Reading what was only ever read needs
none.

A missing barrier often seems to work on one GPU and not on another. To find
them, run with `NGAPI_VALIDATION=1 VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true`.

`gpuSignalAfter` and `gpuWaitBefore` aren't implemented, and end the program.
