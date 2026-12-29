// Crashes the GPU, to see what the library says about it (docs/errors.md). Not a test: the screen can
// freeze for a while, or stay black. Nothing runs this by itself, and it does nothing without being
// told how and on which GPU:
//
//   crash --device N HOW
//
// On lavapipe the GPU is this process, which crashes then, or never ends.
#include "Utilities.h" // loadIR
#include "shaders/Crash.h"
#include "shaders/HeapProbe.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{
    struct How
    {
        const char* name;
        const char* what;
        const char* message; // that the library should have, about
    };
    constexpr How hows[] = {
        { "null", "reads through a null pointer", "it read 0x0 to 0xfff: a null pointer, or close to one" },
        { "null-write", "writes through a null pointer", "it wrote to 0x0 to 0xfff: a null pointer, or close to one" },
        { "cpu-address", "reads at an address that is the CPU's", "in or near ... \"particles\" ..., but at the CPU's address" },
        { "past-end", "reads past the end of a large buffer, further and further", "about ... past the end of \"large buffer\"" },
        { "heap-index", "loads a texture at an index far outside of the heap", "about ... past the end of \"texture heap\", or of the library's copy of a texture heap" },
        { "freed-heap", "uses a texture heap that was freed", "in or near \"old texture heap\", which was freed" },
        { "loop", "runs a shader that never ends", "the driver knows of no bad address" },
    };

    int usage()
    {
        std::printf("crash --device N HOW: crashes that GPU. The screen can freeze, so save your work first.\n\nHOW is one of\n");
        for (const How& how : hows)
        {
            std::printf("  %-12s %s\n", how.name, how.what);
        }
        std::printf("\nand N one of\n");
        for (uint32_t i = 0; i < gpuDeviceCount(); i++)
        {
            std::printf("  %-12u %s\n", i, gpuDeviceDesc(i).name);
        }
        return 2;
    }

    bool crashed = false;
    void onMessage(const char* message)
    {
        crashed = crashed || std::strstr(message, "the device is lost") != nullptr;
        std::printf("\nNoGraphicsAPI: %s\n\n", message);
    }

    struct Gpu
    {
        GpuDevice device;
        GpuQueue queue = gpuCreateQueue(device);
        GpuSemaphore semaphore = gpuCreateSemaphore(device, 0);
        uint64_t submitted = 0;

        // Whether it still works after that.
        bool run(GpuCommandBuffer commandBuffer)
        {
            constexpr uint64_t SECONDS = 1'000'000'000;
            constexpr uint64_t MOST = 90;
            // The wait for the work that crashes should fail. More submissions, of nothing, to see
            // whether it is noticed later if not.
            for (int i = 0; i < 4; i++)
            {
                GpuCommandBuffer cb = i == 0 ? commandBuffer : gpuStartCommandRecording(queue);
                const auto start = std::chrono::steady_clock::now();
                const bool given = gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, ++submitted) == RESULT_SUCCESS;
                const bool done = given && gpuWaitSemaphore(semaphore, submitted, MOST * SECONDS) == RESULT_SUCCESS;
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::printf("crash: %s: %s after %.3f s\n", i == 0 ? "the work" : "an empty submission",
                            done ? "done" : given ? "gpuWaitSemaphore failed"
                                                  : "gpuSubmit failed",
                            seconds);
                if (crashed)
                {
                    return false;
                }
                if (!done)
                {
                    std::printf("crash: the GPU is still at it, and the driver doesn't stop it\n");
                    std::fflush(stdout);
                    std::_Exit(1); // as nothing can be destroyed
                }
            }
            return true;
        }
    };
} // namespace

int main(int argc, char** argv)
{
    const How* how = nullptr;
    int device = -1;
    for (int i = 1; i < argc; i++)
    {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc)
        {
            device = std::atoi(argv[++i]);
        }
        for (const How& each : hows)
        {
            how = std::strcmp(argv[i], each.name) == 0 ? &each : how;
        }
    }
    gpuCreateInstance();
    if (how == nullptr || device < 0 || device >= static_cast<int>(gpuDeviceCount()))
    {
        return usage();
    }
    std::printf("crash: %s %s\ncrash: the message should have: %s\n", gpuDeviceDesc(device).name, how->what, how->message);
    std::fflush(stdout);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    gpuSetMessageHook(onMessage);

    Gpu gpu = { gpuCreateDevice(device) };
    const std::string name = how->name;
    const std::string shaders = NGAPI_TEST_SHADER_DIR "/tests/";
    auto ir = loadIR(shaders + (name == "heap-index" || name == "freed-heap" ? "HeapProbe.spv" : "Crash.spv"));

    auto result = static_cast<uint32_t*>(gpuMalloc(gpu.device, 16, MEMORY_DEFAULT, "result"));
    std::memset(result, 0, 16);
    auto data = static_cast<CrashData*>(gpuMalloc(gpu.device, sizeof(CrashData), MEMORY_DEFAULT, "data"));
    *data = { nullptr, static_cast<uint32_t*>(gpuHostToDevicePointer(gpu.device, result)) };
    void* dataGpu = gpuHostToDevicePointer(gpu.device, data);
    const auto dispatch = [&](GpuPipeline pipeline, void* pointer)
    {
        auto cb = gpuStartCommandRecording(gpu.queue);
        gpuSetPipeline(cb, pipeline);
        gpuDispatch(cb, pointer, { 1, 1, 1 });
        return cb;
    };

    GpuPipeline pipeline = nullptr;
    void* memory = nullptr;
    if (name == "heap-index" || name == "freed-heap")
    {
        const bool freed = name == "freed-heap";
        pipeline = gpuCreateComputePipeline(gpu.device, ir);
        memory = gpuMalloc(gpu.device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR, freed ? "old texture heap" : "texture heap");
        auto probe = static_cast<HeapProbeData*>(gpuMalloc(gpu.device, sizeof(HeapProbeData), MEMORY_DEFAULT, "probe"));
        *probe = { static_cast<float4*>(gpuHostToDevicePointer(gpu.device, result)), freed ? 0u : 1u << 20 };
        auto cb = gpuStartCommandRecording(gpu.queue);
        gpuSetActiveTextureHeapPtr(cb, gpuHostToDevicePointer(gpu.device, memory));
        gpuSetPipeline(cb, pipeline);
        gpuDispatch(cb, gpuHostToDevicePointer(gpu.device, probe), { 1, 1, 1 });
        if (freed)
        {
            gpuFree(gpu.device, memory);
            memory = nullptr;
        }
        gpu.run(cb);
        gpuFree(gpu.device, probe);
    }
    else if (name == "past-end")
    {
        // As large as a block of MEMORY_GPU: past the end of a smaller one there is other memory, which
        // can be read. There can be some after a block too, so this tries further away until it crashes.
        constexpr size_t bytes = 256u << 20;
        pipeline = gpuCreateComputePipeline(gpu.device, ir, "readPointer");
        memory = gpuMalloc(gpu.device, bytes, MEMORY_GPU, "large buffer");
        for (uint64_t past = 64u << 10; past <= 4ull << 30 && !crashed; past *= 4)
        {
            std::printf("crash: %llu KB past the end\n", static_cast<unsigned long long>(past >> 10));
            data->pointer = reinterpret_cast<uint32_t*>(static_cast<char*>(memory) + bytes + past);
            gpu.run(dispatch(pipeline, dataGpu));
        }
    }
    else
    {
        pipeline = gpuCreateComputePipeline(gpu.device, ir, name == "loop" ? "neverEnds" : name == "null-write" ? "writePointer"
                                                                                                                : "readPointer");
        if (name == "cpu-address")
        {
            memory = gpuMalloc(gpu.device, 65536, MEMORY_DEFAULT, "particles");
            data->pointer = static_cast<uint32_t*>(memory); // without gpuHostToDevicePointer
        }
        gpu.run(dispatch(pipeline, dataGpu));
    }
    if (!crashed)
    {
        std::printf("crash: the GPU went on as if nothing had happened\n");
    }

    gpuFree(gpu.device, memory);
    gpuFree(gpu.device, data);
    gpuFree(gpu.device, result);
    gpuFreePipeline(pipeline);
    gpuDestroySemaphore(gpu.semaphore);
    gpuDestroyQueue(gpu.queue);
    gpuDestroyDevice(gpu.device);
    gpuDestroyInstance();
    std::printf("crash: everything is destroyed\n");
    return crashed ? 0 : 1;
}
