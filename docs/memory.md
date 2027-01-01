# Memory and shader data

There are no buffer objects. `gpuMalloc` returns a pointer, structs hold
pointers, and shaders follow them.

## Allocating

```cpp
auto numbers = static_cast<float*>(gpuMalloc(device, 1024 * sizeof(float)));
numbers[0] = 1.0f; // an ordinary CPU pointer

auto numbersGpu = static_cast<float*>(gpuHostToDevicePointer(device, numbers));
```

The CPU and the GPU have different addresses for the same memory. Write through
the pointer `gpuMalloc` returned. Everything the GPU uses, in structs and in
calls that record commands, takes the one from `gpuHostToDevicePointer`. That
works for a pointer into the middle of an allocation too.

| Memory | `gpuMalloc` returns | Use it for |
| --- | --- | --- |
| `MEMORY_DEFAULT` | a CPU pointer | What the CPU writes and the GPU reads. Slow for the CPU to read. |
| `MEMORY_GPU` | a **GPU** pointer | Textures, and data only the GPU touches |
| `MEMORY_READBACK` | a CPU pointer | What the GPU writes and the CPU reads |
| `MEMORY_DESCRIPTOR` | a CPU pointer | [Texture heaps](textures.md#the-heap), and nothing else |

- `gpuFree` takes the pointer that `gpuMalloc` returned. The GPU must be done
  with the memory: see [waiting](synchronization.md#submitting-and-waiting).
  Only for a texture heap does the library check that: `gpuFree` says so and does
  nothing, as the GPU would crash.
- `gpuMalloc` returns `nullptr` when there is no memory left, or when that is
  more than the device allows at once.
- Memory isn't cleared, except `MEMORY_DESCRIPTOR`.
- An allocation can have a name, as the last argument. Messages have it, and
  debuggers show it for the textures in that memory (with `NGAPI_MARKERS=1`):

  ```cpp
  void* memory = gpuMalloc(device, size.size, size.align, MEMORY_GPU, "shadow map");
  ```

- What was never freed is listed when the device is destroyed, with those names.
- Allocations are cheap. They come from large blocks, and start at a multiple of
  at least 256 bytes. `gpuReserveMemory` makes the blocks up front, and
  `gpuMemoryStats` tells how full they are.
- When everything in a block is freed, the driver gets it back. Each kind of
  memory keeps one spare block, and what `gpuReserveMemory` was asked for.
  Freeing a block and making another can have the GPU finish its work first. To
  avoid that, reserve the most that you will need.
- So using memory after `gpuFree` can crash the GPU. Destroy a texture or an
  acceleration structure before freeing the memory it is in.
- An allocation larger than a block has one of its own, which goes back as soon
  as it is freed. That takes time, so don't do it in every frame. Blocks are 64 MB
  for `MEMORY_DEFAULT`, 256 MB for `MEMORY_GPU` and 16 MB for `MEMORY_READBACK`.

To fill `MEMORY_GPU`, copy into it:

```cpp
void* fast = gpuMalloc(device, 1024 * sizeof(float), MEMORY_GPU);

GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
gpuMemCpy(commandBuffer, fast, numbersGpu, 1024 * sizeof(float)); // destination, source, bytes
gpuBarrier(commandBuffer, STAGE_TRANSFER, STAGE_COMPUTE);
```

## How much is left

```cpp
if (gpuMemoryStats(device, MEMORY_GPU).available < 500'000'000)
{
    useSmallerTextures();
}
```

`available` is how many bytes the driver can still give your program. What is free
in the blocks that it already has, `reserved - used`, comes on top.

- It is a guide, not a promise. Other programs use the same memory, so there can be
  less a moment later. Asking for more than that can work and be slow, or fail.
- `MEMORY_DEFAULT` and `MEMORY_GPU` are usually in the same memory, so don't add
  their numbers.
- It takes a few microseconds, so you can ask in every frame.
- Memory that went back to the driver can take a few frames to show. On integrated
  GPUs, the number is only roughly right.
- If the driver can't tell, it is the size of that memory without what the library
  took. What other programs use isn't known then.

## Giving a shader its data

Write one struct, in a header that both C++ and the shader include:

```cpp
#include "NoGraphicsAPI.h"

struct alignas(16) BlurData
{
    float* input;
    float* output;
    uint count;
};
```

The shader takes a pointer to it, and follows the pointers inside:

```hlsl
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID, BlurData* data)
{
    if (thread.x < data->count)
        data->output[thread.x] = data->input[thread.x] * 0.5;
}
```

Fill it in with GPU pointers, and pass a GPU pointer to it:

```cpp
auto data = static_cast<BlurData*>(gpuMalloc(device, sizeof(BlurData)));
data->input = static_cast<float*>(fast);
data->output = numbersGpu;
data->count = 1024;

gpuSetPipeline(commandBuffer, pipeline);
gpuDispatch(commandBuffer, gpuHostToDevicePointer(device, data), { 1024 / 64, 1, 1 });
```

The GPU reads the struct when it runs, not when the command is recorded. Don't
change it until that work has finished; to give two dispatches different data,
use two structs.

A vertex and a pixel shader each get two pointers, the vertex data and then the
pixel data: see [Drawing](drawing.md#shaders).

## Struct layout

C++ and the shader compiler each lay the struct out, and must agree:

- **Padding from `alignas` exists only in C++.** `alignas(16)` on the struct is
  fine for a single one. If the shader indexes an array of them, make `sizeof` a
  multiple of 16 with members of your own.
- **`bool` is 1 byte in C++ and 4 on the GPU.** Use `uint`.
- **A vector may not cross a 16-byte line.** A `float3` or `uint3` can start at
  offset 0 or 4 of each 16 bytes, but not at 8 or 12. Put it first, or
  put a scalar after it.

`compile_shader`, the CMake helper, checks the first two and fails the build if
the layouts differ. The last is reported by Vulkan's validation. More in
[ngapi/README.md](../ngapi/README.md#struct-layout-check).
