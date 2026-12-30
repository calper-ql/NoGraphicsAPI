# Synchronization

Work is recorded into command buffers and submitted. The GPU then runs it later,
and largely all at once. There are two things to take care of: the CPU or another
queue waiting for a queue, with semaphores, and a queue waiting for itself, with
barriers.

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
- The value has to go up with each submit.
- `gpuSubmit` returns `RESULT_FAILURE` if the driver is out of memory or the
  device is lost. The command buffers are gone then too, and the semaphore won't
  get to that value, so don't wait for it.
- `gpuWaitSemaphore` takes a timeout in nanoseconds, and returns
  `RESULT_FAILURE` when it runs out.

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

## More queues

Most GPUs can do more than one thing at a time. Ask for another kind of queue to
have work run alongside the graphics:

```cpp
GpuQueue graphicsQueue = gpuCreateQueue(device);
GpuQueue computeQueue = gpuCreateQueue(device, QUEUE_COMPUTE);
```

| Queue | What it can do |
| --- | --- |
| `QUEUE_GRAPHICS` | Everything. The default |
| `QUEUE_COMPUTE` | Compute shaders, acceleration structures, copies |
| `QUEUE_TRANSFER` | Copies. The best one for uploads while a frame is drawn |

Blits count as graphics. So do copies of depth textures, and anything done to a
window's images.

Queues don't wait for each other by themselves. Where one uses what another
wrote, have it wait for the other's semaphore:

```cpp
// The particles move while the shadows are drawn
gpuSubmit(computeQueue, Span<GpuCommandBuffer>(&simulation, 1), computeSemaphore, frame);
gpuSubmit(graphicsQueue, Span<GpuCommandBuffer>(&shadows, 1), semaphore, 2 * frame - 1);

// What is submitted to the graphics queue from here on needs them
gpuWaitSemaphore(graphicsQueue, computeSemaphore, frame);
gpuSubmit(graphicsQueue, Span<GpuCommandBuffer>(&scene, 1), semaphore, 2 * frame);
```

It returns right away, as it is the queue that waits. It needs no barrier either:
the queue then sees everything the other had written.

- Submit the work first, then have a queue wait for it. Waiting for a value that
  nothing submitted gets to returns `RESULT_FAILURE`, and the queue doesn't wait.
- Memory and textures work on every queue, with nothing to hand over.
- A command buffer goes to the kind of queue it was started on.
- Asking for the same kind again gives the same queue. If the GPU has none of a
  kind, it is the next best one, and the program works the same.
- After creating textures, the first submission to a compute queue that uses a
  texture heap waits for the graphics work submitted so far. Copies don't, so
  uploads are never held up.

## Barriers

Commands overlap unless told otherwise. When one uses what another wrote, put a
barrier between them, naming the stage that wrote and the stage that uses it:

```cpp
gpuDispatch(commandBuffer, simulate, { 64, 1, 1 });
gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_COMPUTE);
gpuDispatch(commandBuffer, sort, { 64, 1, 1 });
```

It holds for all memory and textures, so there is nothing to list. It also holds
between command buffers: everything submitted earlier to the same queue counts as
before it.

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

### In two halves

A barrier holds up what comes right after it. If there is other work to do in the
meantime, split it: signal after the work, and wait before its use.

```cpp
gpuDispatch(commandBuffer, simulate, { 64, 1, 1 });
gpuSignalAfter(commandBuffer, STAGE_COMPUTE, simulated, 1, SIGNAL_ATOMIC_MAX);

gpuDispatch(commandBuffer, unrelated, { 64, 1, 1 }); // doesn't wait for anything

gpuWaitBefore(commandBuffer, STAGE_COMPUTE, simulated, 1, OP_GREATER_EQUAL);
gpuDispatch(commandBuffer, sort, { 64, 1, 1 });
```

The wait covers what came before the signal, and not `unrelated`. Hazards go in
its last arguments, as with `gpuBarrier`.

The pointer and the value say which signal is meant. They work as if the signal
wrote the value to memory and the wait looked at it: `SIGNAL_ATOMIC_OR` with a
mask can wait for several signals at once. But Vulkan can't wait for memory, so
nothing is really written there.

Signal and wait in the same command buffer. If the signal is in an earlier one,
the wait is as good as a `gpuBarrier` after everything. Between queues, use a
semaphore.

### Finding a missing barrier

A missing barrier often seems to work on one GPU and not on another. If something
flickers, or is only right sometimes, set the environment variable
`NGAPI_FULL_BARRIERS=1`. Every copy, dispatch, build and render pass then waits
for all that came before it on its queue. If that helps, a barrier is most likely
missing, or lacks a stage or a hazard. It is slow, so only use it to find out. A
message says when it is on.

It makes no difference if

- a draw uses what another one in the same render pass wrote,
- a queue doesn't wait for another one's semaphore, or
- the CPU changes or frees what the GPU still uses.

Vulkan's validation can say where a barrier is missing, with
`NGAPI_VALIDATION=1 VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true`. But it only looks
at copies, blits, builds and render targets, and not at what shaders read and
write. So there can be one missing without a message.

## Timing

`gpuWriteTimestamp` writes the time at which everything before it was done:

```cpp
auto times = static_cast<uint64_t*>(gpuMalloc(device, 2 * sizeof(uint64_t), MEMORY_READBACK));
auto timesGpu = static_cast<uint64_t*>(gpuHostToDevicePointer(device, times));

gpuWriteTimestamp(commandBuffer, timesGpu);
gpuDispatch(commandBuffer, simulate, { 64, 1, 1 });
gpuWriteTimestamp(commandBuffer, timesGpu + 1);
```

Once the command buffer is done, the difference is how long it took, in steps of
`timestampPeriod` nanoseconds:

```cpp
double milliseconds = (times[1] - times[0]) * gpuDeviceDesc(0).timestampPeriod / 1e6;
```

Only compare times from the same queue. It works outside render passes, and not
on a transfer queue.
