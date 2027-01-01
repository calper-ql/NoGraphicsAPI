# No Graphics API

[![CI](https://github.com/LeftHandDev/NoGraphicsAPI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LeftHandDev/NoGraphicsAPI/actions/workflows/ci.yml)

A demo of the simplified graphics API from Sebastian Aaltonen's blog post [No Graphics API](https://www.sebastianaaltonen.com/blog/no-graphics-api), implemented in Vulkan, and in Metal 4 on [macOS](docs/macos.md). The entire API is not implemented, just enough to get some samples working.

The project started with the original header from the blog post, and built from there. The style and design attempts to match the blog post where possible.


## Samples

To see what the API looks like in practice, check out the [samples](https://github.com/LeftHandDev/NoGraphicsAPI/tree/main/samples). For simple usage of the API, see below.

## Documentation

The guides are in [`docs/`](docs/README.md): [memory and shader data](docs/memory.md),
[textures](docs/textures.md), [samplers](docs/samplers.md), [drawing](docs/drawing.md),
[synchronization](docs/synchronization.md), [ray tracing](docs/raytracing.md) and
[multithreading](docs/multithreading.md). What changed in each version is in the
[changelog](CHANGELOG.md), and what is still missing in
[planned improvements](docs/improvements.md).

## Using NGAPI in your project

The reusable library is the self-contained [`ngapi/`](ngapi/) folder. Add this
repo (or just that folder) as a submodule, a copy, or via FetchContent, then:

```cmake
add_subdirectory(path/to/NoGraphicsAPI)   # or just the ngapi/ folder, or include(<path>/ngapi/ngapi.cmake)
target_link_libraries(your_app PRIVATE ngapi::ngapi)
```

That's it — samples and tests build only when NGAPI is the top-level project,
the one library dependency (vk-bootstrap) resolves itself (submodule or
automatic download), and no shader compiler is required to build the library.
You only need CMake 3.22+, a C++20 compiler and Vulkan (on macOS, nothing in its place). See
[ngapi/README.md](ngapi/README.md) for the details.

## Building the samples

Clone with submodules (or initialize them afterwards):

```sh
git clone --recursive <repo-url>
# or, in an existing clone:
git submodule update --init --recursive
```

Configure and build — CMake presets are provided:

```sh
cmake --preset linux   # GLFW backend (default); on macOS: --preset macos
cmake --build build
```

The per-sample executables (`compute`, `graphics`, `raytracing`, `multiplegpus`, `multithreading`) are written to `build/bin/`, next to the compiled `shaders/` and `assets/` they load at runtime:

```sh
cd build/bin && ./raytracing
```

To use the SDL3 windowing backend instead of GLFW, configure with `cmake --preset linux-sdl3` (builds into `build/sdl3/`), or pass `-DNGAPI_WINDOW_BACKEND=SDL3`.

## Windowless Usage
### Common header
```c++
#include "NoGraphicsAPI.h"

struct alignas(16) Data
{
    float multiplier;

    float* input;
    float* output;
};
```
### slang Compute Shader
```c++
[numthreads(16, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, Data* data)
{
    data->output[threadId.x] = data->multiplier * data->input[threadId.x];
}
```
### CPU side
```c++
#include "Compute.h" // Common header

int main()
{
    gpuCreateInstance();

    auto device = gpuCreateDevice(0);
    if (!device)
        return -1; // Required features not available

    auto queue = gpuCreateQueue(device);
    auto semaphore = gpuCreateSemaphore(device, 0);

    auto computeIR = loadIR("Compute.spv");
    auto pipeline = gpuCreateComputePipeline(device, ByteSpan(computeIR.data(), computeIR.size()));

    // CPU pointers; the GPU has addresses of its own for the same memory.
    auto input = static_cast<float*>(gpuMalloc(device, 16 * sizeof(float)));
    auto output = static_cast<float*>(gpuMalloc(device, 16 * sizeof(float)));

    for (int i = 0; i < 16; i++)
        input[i] = static_cast<float>(i);

    auto data = static_cast<Data*>(gpuMalloc(device, sizeof(Data)));

    data->multiplier = 2.f;
    data->input = static_cast<float*>(gpuHostToDevicePointer(device, input));
    data->output = static_cast<float*>(gpuHostToDevicePointer(device, output));

    auto readback = static_cast<float*>(gpuMalloc(device, 16 * sizeof(float), MEMORY_READBACK));

    // GPU work
    auto commandBuffer = gpuStartCommandRecording(queue);
    gpuSetPipeline(commandBuffer, pipeline);
    gpuDispatch(commandBuffer, gpuHostToDevicePointer(device, data), {1, 1, 1});
    gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_TRANSFER);
    gpuMemCpy(commandBuffer, gpuHostToDevicePointer(device, readback), data->output, sizeof(float) * 16);
    gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, 1);
    gpuWaitSemaphore(semaphore, 1);

    for (int i = 0; i < 16; i++)
        std::cout << readback[i] << " ";

    // Should output: 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30

    // Cleanup
    gpuFree(device, data);
    gpuFree(device, input);
    gpuFree(device, output);
    gpuFree(device, readback);
    gpuFreePipeline(pipeline);
    gpuDestroySemaphore(semaphore);
    gpuDestroyQueue(queue);
    gpuDestroyDevice(device);
    gpuDestroyInstance();
}
```

`loadIR`, which reads a file into a `std::vector<uint8_t>`, is in
[`samples/common/Utilities.h`](samples/common/Utilities.h).

## Window Usage

Include `window.h` to create a window and Vulkan surface through the selected windowing backend (GLFW or SDL3). Note that `window.h` is part of this repo's sample scaffolding ([`platform/`](platform/)), not the embeddable `ngapi/` library — in your own project, create the window and `VkSurfaceKHR` with your windowing library of choice and hand the surface to `gpuCreateSurface()` (see [Windows](docs/drawing.md#windows)).

```c++
#include "window.h"

// include common header

#define FRAMES_IN_FLIGHT 2

int main()
{
    gpuCreateInstance();

    auto device = gpuCreateDevice(0);
    if (!device)
        return -1;

    auto window = ngapi::createWindow("Example", 1920, 1080);
    auto surface = ngapi::createSurface(window);
    auto swapchain = gpuCreateSwapchain(device, surface, FRAMES_IN_FLIGHT);

    // Queue, semaphore creation...

    uint64_t nextFrame = 1;

    while (!ngapi::shouldClose(window))
    {
        ngapi::pollEvents(window);

        if (nextFrame > FRAMES_IN_FLIGHT)
            gpuWaitSemaphore(semaphore, nextFrame - FRAMES_IN_FLIGHT);

        auto commandBuffer = gpuStartCommandRecording(queue);
        if (auto image = gpuSwapchainImage(swapchain)) // none while the window is minimized
        {
            // Render/copy to swapchain image...
        }

        if (gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, nextFrame) == RESULT_FAILURE)
            break; // the GPU is gone, or out of memory
        gpuPresent(swapchain, semaphore, nextFrame++);
    }

    // Cleanup
    // Semaphore, other objects...
    gpuDestroySwapchain(swapchain);
    ngapi::destroySurface(window, surface);
    ngapi::destroyWindow(window);
    gpuDestroyDevice(device);
    gpuDestroyInstance();
}
```
## Graphics Pipeline Shaders
### Common Header
```cpp
#include "NoGraphicsAPI.h"

struct alignas(16) VertexData
{
    float4x4 viewProjection;
    float4* vertices;
    float2* uvs;
};

struct alignas(16) PixelData
{
    Tex2D texture;
};
```
### Vertex Shader
```cpp
struct VertexOut
{
    float4 position : SV_Position;
    float2 uv;
};

VertexOut main(uint vertexId: SV_VertexID, VertexData *data, PixelData *_)
{
    VertexOut out;
    out.position = mul(data->viewProjection, data->vertices[vertexId]);
    out.uv = data->uvs[vertexId];
    return out;
}
```
### Pixel Shader
```cpp
STATIC_SAMPLER(aniso16Wrap, LINEAR, LINEAR, LINEAR, WRAP, WRAP, WRAP, 16, TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0, LOD_UNBOUNDED)

struct PixelIn
{
    float4 position : SV_Position;
    float2 uv;
};

struct PixelOut
{
    float4 color : SV_Target;
};

PixelOut main(PixelIn pixel, VertexData* _, PixelData* data)
{
    PixelOut out;
    out.color = aniso16Wrap().Sample(data->texture, pixel.uv);
    return out;
}
```

There is more in the [drawing guide](docs/drawing.md).

## Textures

1D, 2D, 3D, cube and array textures are all in one heap. `Tex2D`, `Tex3D` and
the like are an index into it that also says what is there. Put them in the data
a shader is given, and the shader uses them as the textures themselves:

```cpp
// Shared header
struct alignas(16) FogData
{
    Tex3D fog;
    RWTex3D fogOut;
};

// CPU side
data->fog = gpuSetHeapTexture<Tex3D>(heap, 0, fog);
data->fogOut = gpuSetHeapTexture<RWTex3D>(heap, 1, nextFog);

// Shader
data->fogOut[cell] = data->fog[cell] * 0.9;
```

Creating textures, mips, copies, views and formats are in the
[textures guide](docs/textures.md).

## Samplers

There is no sampler object. A sampler is declared in the shader code that uses
it, with its whole definition, and runs on a real hardware sampler:

```cpp
//             name         min     mag     mip     U     V     W     aniso  border             compare       bias minLod maxLod
STATIC_SAMPLER(aniso16Wrap, LINEAR, LINEAR, LINEAR, WRAP, WRAP, WRAP, 16,    TRANSPARENT_BLACK, COMPARE_NONE, 0.0, 0.0,   LOD_UNBOUNDED)

float4 color = aniso16Wrap().Sample(data->albedo, uv);
```

The fields, the inline form and shadow maps are in the
[samplers guide](docs/samplers.md).

## Multithreading

Resource creation/destruction, pipeline creation and queue operations
(`gpuSubmit`, `gpuWaitSemaphore`, `gpuPresent`) are callable from any thread.
Command recording is parallel across command buffers: each `GpuCommandBuffer`
belongs to one thread at a time and owns its own command pool, so recording
takes no locks. Each swapchain and the instance/device lifecycle are
externally synchronized. The [`multithreading`](samples/multithreading)
sample demonstrates and self-tests the contract; details and known limits in
[`docs/multithreading.md`](docs/multithreading.md).

## Raytracing

Raytracing pipelines and acceleration structures are not mentioned in the original header, so some liberties had to be taken in the API design. Since raytracing pipelines are not required to trace rays, for now they are not implemented.

To trace rays, simply create and build acceleration structures, and then pass the TLAS gpu pointer to a shader and use ray query. The [ray tracing guide](docs/raytracing.md) goes through it, and the [Raytracing.cpp](https://github.com/LeftHandDev/NoGraphicsAPI/blob/main/samples/raytracing/Raytracing.cpp) sample is a full example.

## Dependencies

The library itself ([`ngapi/`](ngapi/)) depends only on Vulkan and
[vk-bootstrap](https://github.com/charles-lunarg/vk-bootstrap) (a submodule,
auto-downloaded if missing). The rest is samples/tests-only, fetched as git
submodules under `external/` and built from source — nothing to install:
- [GLFW](https://github.com/glfw/glfw) and [SDL3](https://github.com/libsdl-org/SDL) — windowing (pick one via `NGAPI_WINDOW_BACKEND`)
- [GLM](https://github.com/g-truc/glm) — math

Vendored in the repo:
- [stb_image & stb_image_write](https://github.com/nothings/stb/tree/master)

Must be installed separately (the one prerequisite):
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) — Vulkan loader/headers, plus the `slangc` shader compiler used by the samples and tests (the library itself does not need it)