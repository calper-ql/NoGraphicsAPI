// Crashes the GPU, to see what the library says about it (docs/errors.md). Not a test: the screen can
// freeze for a while, or stay black. Nothing runs this by itself, and it does nothing without being
// told how and on which GPU:
//
//   crash --device N HOW... [--overlap] [--compute]
//
// The bad work is a named part of a frame, with good ones before and after it. More than one HOW is
// one after the other, each on a new device: does it work again, and is only the new crash blamed?
//
// On lavapipe the GPU is this process, which crashes then, or never ends.
#include "Utilities.h" // loadIR
#include "shaders/Commands.h"
#include "shaders/Crash.h"
#include "shaders/HeapProbe.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
        { "pixel", "reads through a null pointer in a pixel shader, inside a render pass", "it read 0x0 to 0xfff: a null pointer, or close to one" },
        { "loop", "runs a shader that never ends", "the driver knows of no bad address" },
    };

    int usage()
    {
        std::printf("crash --device N HOW... [--overlap] [--compute]: crashes that GPU, once for each HOW. The screen can freeze, so save your work first.\n\nHOW is one of\n");
        for (const How& how : hows)
        {
            std::printf("  %-12s %s\n", how.name, how.what);
        }
        std::printf("\n--overlap: the parts before and after it take long, and nothing waits for them\n--compute: on a compute queue\n\nand N one of\n");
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
        GpuQueue queue;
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

    bool isPixel(const How* how)
    {
        return std::strcmp(how->name, "pixel") == 0;
    }
} // namespace

static void crash(int device, const How* how, bool overlap, bool compute)
{
    const bool inPass = isPixel(how);
    const char* const full = std::getenv("NGAPI_FULL_BARRIERS");
    const bool waits = full != nullptr && std::strcmp(full, "1") == 0;
    std::printf("crash: %s %s\ncrash: the message should have: %s\ncrash: and where it has VK_AMD_buffer_marker: it was in \"frame > %s\"%s\n", gpuDeviceDesc(device).name, how->what, how->message,
                inPass              ? "pass > the bad one"
                : overlap && !waits ? "before"
                                    : "the bad one",
                inPass && waits ? ", or in a later part of the render pass"
                : waits         ? ""
                                : ", or in a later part that didn't wait for it");
    if (inPass || (overlap && !waits))
    {
        std::printf("crash: or an earlier or later part than that: they run at the same time\n");
    }

    Gpu gpu = { gpuCreateDevice(device) };
    gpu.queue = gpuCreateQueue(gpu.device, compute ? QUEUE_COMPUTE : QUEUE_GRAPHICS);
    const std::string name = how->name;
    const std::string shaders = NGAPI_TEST_SHADER_DIR "/tests/";
    auto ir = loadIR(shaders + (name == "heap-index" ? "HeapProbe.spv" : "Crash.spv"));

    auto result = static_cast<uint32_t*>(gpuMalloc(gpu.device, 16, MEMORY_DEFAULT, "result"));
    std::memset(result, 0, 16);
    auto data = static_cast<CrashData*>(gpuMalloc(gpu.device, sizeof(CrashData), MEMORY_DEFAULT, "data"));
    *data = { nullptr, static_cast<uint32_t*>(gpuHostToDevicePointer(gpu.device, result)) };
    void* dataGpu = gpuHostToDevicePointer(gpu.device, data);

    // What the good parts do: read what they may, or take long.
    auto crashIR = loadIR(shaders + "Crash.spv");
    auto goodPipeline = gpuCreateComputePipeline(gpu.device, crashIR, overlap ? "takesLong" : "readPointer");
    auto good = static_cast<CrashData*>(gpuMalloc(gpu.device, sizeof(CrashData) + 32, MEMORY_DEFAULT, "good data"));
    std::memset(good, 0, sizeof(CrashData) + 32);
    auto goodGpu = static_cast<CrashData*>(gpuHostToDevicePointer(gpu.device, good));
    *good = { reinterpret_cast<uint32_t*>(goodGpu + 1), reinterpret_cast<uint32_t*>(goodGpu + 1) + 4 };
    const auto part = [](GpuCommandBuffer cb, const char* name, const auto& record)
    {
        gpuBeginMarker(cb, name);
        record();
        gpuEndMarker(cb);
    };
    const auto dispatch = [&](GpuPipeline pipeline, void* pointer, void* heap = nullptr)
    {
        auto cb = gpuStartCommandRecording(gpu.queue);
        if (heap != nullptr)
        {
            gpuSetActiveTextureHeapPtr(cb, heap);
        }
        const auto run = [&](const char* name, GpuPipeline with, void* data)
        {
            part(cb, name, [&]
                 {
                     gpuSetPipeline(cb, with);
                     gpuDispatch(cb, data, { 1, 1, 1 }); });
            if (!overlap)
            {
                gpuBarrier(cb, STAGE_COMPUTE, STAGE_COMPUTE);
            }
        };
        part(cb, "frame", [&]
             {
                 run("before", goodPipeline, goodGpu);
                 run("the bad one", pipeline, pointer);
                 run("after", goodPipeline, goodGpu); });
        return cb;
    };

    GpuPipeline pipeline = nullptr;
    void* memory = nullptr;
    if (name == "heap-index")
    {
        pipeline = gpuCreateComputePipeline(gpu.device, ir);
        memory = gpuMalloc(gpu.device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR, "texture heap");
        auto probe = static_cast<HeapProbeData*>(gpuMalloc(gpu.device, sizeof(HeapProbeData), MEMORY_DEFAULT, "probe"));
        *probe = { static_cast<float4*>(gpuHostToDevicePointer(gpu.device, result)), 1u << 20 };
        gpu.run(dispatch(pipeline, gpuHostToDevicePointer(gpu.device, probe), gpuHostToDevicePointer(gpu.device, memory)));
        gpuFree(gpu.device, probe);
    }
    else if (inPass)
    {
        ColorTarget target = { .format = FORMAT_RGBA8_UNORM };
        auto vertexIR = loadIR(shaders + "RectVertex.spv");
        auto pixelIR = loadIR(shaders + "CrashPixel.spv");
        pipeline = gpuCreateGraphicsPipeline(gpu.device, vertexIR, pixelIR, { .colorTargets = Span<ColorTarget>(&target, 1) });
        const GpuTextureDesc desc = { .dimensions = { 256, 256 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_COLOR_ATTACHMENT };
        const GpuTextureSizeAlign size = gpuTextureSizeAlign(gpu.device, desc);
        memory = gpuMalloc(gpu.device, size.size, size.align, MEMORY_GPU, "target");
        GpuTexture texture = gpuCreateTexture(gpu.device, desc, memory);
        // Beside each other: a GPU can leave out what is drawn over.
        struct Rects
        {
            RectData rects[3] = { { .rect = { -1, -1, -0.4f, 1 } }, { .rect = { -0.3f, -1, 0.3f, 1 } }, { .rect = { 0.4f, -1, 1, 1 } } };
            uint32_t indices[6] = { 0, 1, 2, 2, 1, 3 };
        };
        auto rects = static_cast<Rects*>(gpuMalloc(gpu.device, sizeof(Rects), MEMORY_DEFAULT, "rectangles"));
        *rects = {};
        auto rectsGpu = static_cast<Rects*>(gpuHostToDevicePointer(gpu.device, rects));
        auto cb = gpuStartCommandRecording(gpu.queue);
        const auto draw = [&](const char* name, uint32_t rect, void* pixelData)
        {
            part(cb, name, [&]
                 { gpuDrawIndexedInstanced(cb, &rectsGpu->rects[rect], pixelData, rectsGpu->indices, 6, 1); });
        };
        part(cb, "frame", [&]
             {
                 gpuBeginRenderPass(cb, { .color = { { texture } } });
                 part(cb, "pass", [&]
                      {
                          gpuSetPipeline(cb, pipeline);
                          draw("before", 0, goodGpu);
                          draw("the bad one", 1, dataGpu);
                          draw("after", 2, goodGpu); });
                 gpuEndRenderPass(cb); });
        gpu.run(cb);
        gpuDestroyTexture(texture);
        gpuFree(gpu.device, rects);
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
    gpuFree(gpu.device, good);
    gpuFreePipeline(goodPipeline);
    gpuFree(gpu.device, data);
    gpuFree(gpu.device, result);
    gpuFreePipeline(pipeline);
    gpuDestroySemaphore(gpu.semaphore);
    gpuDestroyQueue(gpu.queue);
    gpuDestroyDevice(gpu.device);
}

int main(int argc, char** argv)
{
    std::vector<const How*> chosen;
    int device = -1;
    bool overlap = false;
    bool compute = false;
    bool ok = true;
    for (int i = 1; i < argc; i++)
    {
        const std::string argument = argv[i];
        if (argument == "--device" && i + 1 < argc)
        {
            device = std::atoi(argv[++i]);
            continue;
        }
        const auto how = std::find_if(std::begin(hows), std::end(hows), [&](const How& each)
                                      { return argument == each.name; });
        if (how != std::end(hows))
        {
            chosen.push_back(how);
        }
        overlap = overlap || argument == "--overlap";
        compute = compute || argument == "--compute";
        ok = ok && (how != std::end(hows) || argument == "--overlap" || argument == "--compute");
    }
    gpuCreateInstance();
    ok = ok && !chosen.empty() && device >= 0 && device < static_cast<int>(gpuDeviceCount());
    if (!ok || ((overlap || compute) && std::any_of(chosen.begin(), chosen.end(), isPixel)))
    {
        return usage();
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    gpuSetMessageHook(onMessage);
    bool all = true;
    for (const How* how : chosen)
    {
        crashed = false;
        crash(device, how, overlap, compute);
        all = all && crashed;
    }
    gpuDestroyInstance();
    std::printf("crash: everything is destroyed\n");
    return all ? 0 : 1;
}
