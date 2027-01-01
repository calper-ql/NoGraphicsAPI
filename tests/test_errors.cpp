// What the library does when something fails: it says why, returns nullptr or
// RESULT_FAILURE, and works again once it can. Never does it end the program. A Vulkan
// layer (faults_layer.cpp) makes the calls fail. Needs a window system, as test_swapchain.
#define GPU_EXPOSE_INTERNAL // gpuCreateSurface
#include "test_common.h"
#include "test_window.h"

#include "DeviceFault.h" // DEVICE_FAULT_SINCE
#include "Utilities.h"   // loadIR
#include "faults_layer.h"
#include "window.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int failures = 0;
    Faults* faults = nullptr;
    std::vector<std::string> messages;

    void check(bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
        if (!ok)
        {
            failures++;
            for (const std::string& message : messages)
            {
                std::cout << "       message: " << message << "\n";
            }
        }
    }

    void onMessage(const char* message)
    {
        if (test::saysFullBarriers(message))
        {
            return;
        }
        static std::mutex mutex; // it comes on the thread that made the mistake
        std::lock_guard lock(mutex);
        messages.push_back(message);
    }

    // Whether there was that one message since the last time, with all of `parts` in it.
    bool said(const std::vector<std::string>& parts)
    {
        bool ok = messages.size() == 1;
        for (const std::string& part : parts)
        {
            ok = ok && messages[0].find(part) != std::string::npos;
        }
        if (ok)
        {
            messages.clear();
        }
        return ok;
    }

    std::vector<uint8_t> shader(const std::string& name)
    {
        return loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/" + name + ".spv");
    }

    void testInstanceAndDevice(uint32_t deviceIndex)
    {
        check(gpuCreateDevice(deviceIndex) == nullptr && said({ "gpuCreateInstance" }), "a device without an instance");

        faults->createInstance = VK_ERROR_INITIALIZATION_FAILED;
        check(gpuCreateInstance() == RESULT_FAILURE && said({ "can't create the instance" }), "no instance");
        check(gpuCreateDevice(deviceIndex) == nullptr && gpuDeviceCount() == 0, "no device either then");
        messages.clear();
        faults->createInstance = VK_SUCCESS;

        faults->missingExtension = "VK_EXT_mesh_shader";
        check(gpuCreateInstance() == RESULT_SUCCESS, "it can be created after that");
        check(gpuDeviceCount() == 0 && said({ "no GPU here can be used", "VK_EXT_mesh_shader" }), "no GPU with what the library needs: the message says what it lacks");
        check(gpuDeviceCount() == 0 && gpuCreateDevice(0) == nullptr && messages.empty(), "which is said once");
        gpuDestroyInstance();
        gpuCreateInstance();
        check(gpuCreateDevice(0) == nullptr && said({ "no GPU here can be used", "VK_EXT_mesh_shader" }), "the same without asking how many there are");
        gpuDestroyInstance();
        faults->missingExtension = nullptr;

        for (const char* value : { "0", "", "1" })
        {
            setenv("NGAPI_VALIDATION", value, 1);
            gpuCreateInstance();
            const bool mayBeMissing = *value == '1' && std::getenv("NGAPI_TEST_ALLOW_NO_VALIDATION") != nullptr;
            check(mayBeMissing || faults->validation == (*value == '1'), "NGAPI_VALIDATION=" + std::string(value) + (*value == '1' ? " turns validation on" : " doesn't turn validation on"));
            gpuDestroyInstance();
        }

        gpuCreateInstance();
        check(gpuCreateDevice(1000) == nullptr && said({ "device 1000" }), "a device that isn't there");
        faults->createDevice = VK_ERROR_INITIALIZATION_FAILED;
        check(gpuCreateDevice(deviceIndex) == nullptr && said({ "can't create device" }), "a device that can't be created");
        faults->createDevice = VK_SUCCESS;
        auto device = gpuCreateDevice(deviceIndex);
        check(device != nullptr && messages.empty(), "it can be created after that");
        gpuDestroyDevice(device);
        gpuDestroyInstance();
    }

    // Calls `create` with memory for nothing, then for one object, for two, and so on until
    // it works. Before that it has to return nullptr, and say each time that memory ran out.
    template <typename Create>
    auto createWithLittleMemory(const std::string& what, Create create)
    {
        decltype(create()) result = nullptr;
        bool ok = true;
        uint32_t objects = 0;
        for (; result == nullptr && ok && objects < 100; objects++)
        {
            faults->creations = objects;
            result = create();
            faults->creations = UINT32_MAX;
            ok = result != nullptr ? messages.empty() : said({ "memory" });
        }
        check(ok && result != nullptr, what + " without the memory for it (" + std::to_string(objects - 1) + " objects)");
        return result;
    }

    // The shader with other static samplers: `lod` is the lowest mip that they read, times 16,
    // and what they add to it (see Sampler.h).
    std::vector<uint8_t> withSamplers(std::vector<uint8_t> ir, uint64_t lod)
    {
        std::vector<uint32_t> words(ir.size() / sizeof(uint32_t));
        std::memcpy(words.data(), ir.data(), ir.size());
        for (size_t at = 5; at < words.size() && words[at] >> 16 != 0; at += words[at] >> 16)
        {
            constexpr uint32_t specConstantOf64Bits = 5 << 16 | 50;
            if (words[at] == specConstantOf64Bits && words[at + 4] >> 16 == 0x4E47)
            {
                const uint64_t state = (uint64_t(words[at + 4]) << 32 | words[at + 3]) ^ lod << 23;
                words[at + 3] = static_cast<uint32_t>(state);
                words[at + 4] = static_cast<uint32_t>(state >> 32);
            }
        }
        std::memcpy(ir.data(), words.data(), ir.size());
        return ir;
    }

    void testLittleMemory(uint32_t deviceIndex)
    {
        auto device = createWithLittleMemory("a device", [&]
                                             { return gpuCreateDevice(deviceIndex); });
        if (device == nullptr)
        {
            return;
        }
        auto queue = createWithLittleMemory("a queue", [&]
                                            { return gpuCreateQueue(device); });
        auto heap = createWithLittleMemory("a texture heap", [&]
                                           { return gpuMalloc(device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR); });
        auto memory = createWithLittleMemory("memory", [&]
                                             { return gpuMalloc(device, 1024 * sizeof(GpuTextureDescriptor)); });
        auto sampling = shader("tests/Textures");
        gpuFreePipeline(createWithLittleMemory("a pipeline with samplers", [&]
                                               { return gpuCreateComputePipeline(device, sampling, "sampleTexture"); }));

        auto commandBuffer = gpuStartCommandRecording(queue);
        gpuSetActiveTextureHeapPtr(commandBuffer, gpuHostToDevicePointer(device, memory));
        check(said({ "gpuSetActiveTextureHeapPtr", "MEMORY_DESCRIPTOR" }), "a texture heap in other memory");
        gpuSetActiveTextureHeapPtr(commandBuffer, static_cast<char*>(gpuHostToDevicePointer(device, heap)) + 1);
        check(said({ "gpuSetActiveTextureHeapPtr", "multiple of" }), "a texture heap that starts anywhere");
        gpuSetActiveTextureHeapPtr(commandBuffer, nullptr);
        check(said({ "gpuSetActiveTextureHeapPtr", "MEMORY_DESCRIPTOR" }), "no texture heap");
        gpuSetActiveTextureHeapPtr(commandBuffer, gpuHostToDevicePointer(device, heap));
        check(messages.empty(), "one as it should be");
        auto semaphore = gpuCreateSemaphore(device, 0);
        gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, 1);
        gpuWaitSemaphore(semaphore, 1);
        gpuDestroySemaphore(semaphore);

        // The samplers are made before the pipeline, which would take longer.
        uint32_t shaders = 1;
        faults->createPipelines = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        do
        {
            messages.clear();
            auto other = withSamplers(sampling, shaders++);
            gpuCreateComputePipeline(device, other, "sampleTexture");
        } while (shaders < 1100 && messages.size() == 1 && messages[0].find("samplers") == std::string::npos);
        faults->createPipelines = VK_SUCCESS;
        check(said({ "samplers", "1023" }), "too many different samplers (in " + std::to_string(shaders) + " shaders)");
        auto another = withSamplers(sampling, shaders);
        check(gpuCreateComputePipeline(device, another, "sampleTexture") == nullptr && said({ "samplers" }), "  and still too many");
        auto pipeline = gpuCreateComputePipeline(device, sampling, "sampleTexture");
        check(pipeline != nullptr && messages.empty(), "  but those there are can be used");

        gpuFreePipeline(pipeline);
        gpuFree(device, memory);
        gpuFree(device, heap);
        gpuDestroyQueue(queue);
        gpuDestroyDevice(device);
    }

    // When a pool can't have another block, the spare ones of all pools go back first.
    void testSpares(uint32_t deviceIndex)
    {
        constexpr size_t MB = 1 << 20;
        auto device = gpuCreateDevice(deviceIndex);
        const auto reserved = [&](MEMORY memory)
        { return gpuMemoryStats(device, memory).reserved; };
        const uint64_t before = reserved(MEMORY_DEFAULT);
        const auto leaveSpares = [&]
        {
            // Too large for what is left of the first block.
            gpuFree(device, gpuMalloc(device, 60 * MB, MEMORY_DEFAULT));
            gpuFree(device, gpuMalloc(device, 60 * MB, MEMORY_GPU));
            gpuFree(device, gpuMalloc(device, 1 * MB, MEMORY_READBACK));
        };
        leaveSpares();
        const uint64_t spares = reserved(MEMORY_DEFAULT) - before + reserved(MEMORY_GPU) + reserved(MEMORY_READBACK);
        messages.clear();

        // Room for a block of 601 MB, but only once the spares are gone.
        const uint64_t left = faults->memoryLeft;
        faults->memoryLeft = 610 * MB - spares;
        void* large = gpuMalloc(device, 600 * MB, MEMORY_GPU);
        check(spares >= 256 * MB && large != nullptr && messages.empty() && reserved(MEMORY_DEFAULT) == before && reserved(MEMORY_READBACK) == 0,
              "the spare blocks of all pools go back when there is no memory for another");
        check(gpuMalloc(device, 600 * MB, MEMORY_GPU, "too much") == nullptr && messages.size() == 1 && messages[0].find("no memory left") != std::string::npos && messages[0].find("\"too much\"") != std::string::npos,
              "  and if that isn't enough, it is said once");
        gpuFree(device, large);

        // What was reserved isn't given up for that.
        messages.clear();
        faults->memoryLeft = left;
        gpuReserveMemory(device, MEMORY_READBACK, 40 * MB);
        leaveSpares();
        faults->memoryLeft = 0;
        const uint64_t readback = reserved(MEMORY_READBACK);
        check(gpuMalloc(device, 1000 * MB, MEMORY_GPU) == nullptr && messages.size() == 1 && readback >= 40 * MB && reserved(MEMORY_READBACK) >= 40 * MB && reserved(MEMORY_GPU) == 0,
              "  but what was reserved stays");
        gpuReserveMemory(device, MEMORY_READBACK, 1000 * MB);
        check(messages.size() == 2, "there is a message when there isn't as much as is to be reserved");
        const uint64_t most = reserved(MEMORY_READBACK);
        faults->memoryLeft = left;
        gpuFree(device, gpuMalloc(device, 100 * MB, MEMORY_READBACK));
        check(most < 1000 * MB && reserved(MEMORY_READBACK) == most, "  and as much as there was stays, but no more");

        // The others that need new memory give the spares back too: 256 MB of MEMORY_GPU here.
        messages.clear();
        faults->memoryLeft = left;
        leaveSpares();
        faults->memoryLeft = 1 * MB;
        void* heap = gpuMalloc(device, 32 * MB, MEMORY_DESCRIPTOR);
        check(heap != nullptr && messages.empty() && reserved(MEMORY_GPU) == 0, "the spares go back for a texture heap");
        gpuFree(device, heap);
        faults->memoryLeft = left;
        leaveSpares();
        faults->memoryLeft = 70 * MB;
        const uint64_t more = reserved(MEMORY_READBACK) + 200 * MB; // the first blocks of it fit without the spares
        gpuReserveMemory(device, MEMORY_READBACK, more);
        check(messages.empty() && reserved(MEMORY_READBACK) >= more && reserved(MEMORY_GPU) == 0, "  and for gpuReserveMemory");
        faults->memoryLeft = left;
        gpuDestroyDevice(device);
        check(messages.empty(), "the device can be destroyed after that");
    }

    // How much memory the driver can still give: what it says, or else what the library hasn't taken.
    void testAvailable(uint32_t deviceIndex)
    {
        constexpr uint64_t MB = 1 << 20;
        const GpuDeviceDesc desc = gpuDeviceDesc(deviceIndex);
        auto device = gpuCreateDevice(deviceIndex);
        const auto stats = [&](MEMORY memory)
        { return gpuMemoryStats(device, memory); };

        const GpuMemoryStats before = stats(MEMORY_GPU);
        check(before.available > 0 && before.available < desc.dedicatedMemory, "what the library has isn't available");
        gpuReserveMemory(device, MEMORY_GPU, before.reserved + 300 * MB);
        const GpuMemoryStats after = stats(MEMORY_GPU);
        check(after.reserved >= before.reserved + 300 * MB && before.available - after.available == after.reserved - before.reserved, "  nor is what it takes");
        void* heap = gpuMalloc(device, 4 * MB, MEMORY_DESCRIPTOR);
        const uint64_t withHeap = stats(MEMORY_GPU).available;
        gpuFree(device, heap);
        check(withHeap <= after.available - 4 * MB && stats(MEMORY_GPU).available == after.available, "  a texture heap too, until it is freed");
        gpuDestroyDevice(device);

        faults->memoryBudget = true;
        faults->heapBudget[0] = 1000 * MB;
        faults->heapBudget[1] = 2000 * MB;
        faults->heapUsage = 300 * MB;
        device = gpuCreateDevice(deviceIndex);
        check(stats(MEMORY_GPU).available == 700 * MB && stats(MEMORY_DEFAULT).available == 700 * MB, "if the driver tells what is available, it is that");
        const uint64_t readback = stats(MEMORY_READBACK).available;
        check(readback == 1700 * MB || (readback == 700 * MB && !desc.discrete), "  for each kind of memory where that is");
        check(stats(MEMORY_DESCRIPTOR).available == 0, "  but not for MEMORY_DESCRIPTOR, which has no pool");
        faults->heapUsage = 1000 * MB;
        const uint64_t none = stats(MEMORY_GPU).available;
        faults->heapUsage = 1100 * MB;
        check(none == 0 && stats(MEMORY_GPU).available == 0, "  and never less than nothing, also if the program has more than it should");
        gpuDestroyDevice(device);
        faults->memoryBudget = false;
        check(messages.empty(), "  without a message");
    }

    void testPipelines(GpuDevice device)
    {
        auto compute = shader("compute/Compute");
        auto vertex = shader("tests/RectVertex");
        auto pixel = shader("tests/RectPixel");
        auto mesh = shader("tests/RectMesh");
        std::string source = "[shader(\"compute\")] void computeMain() {} // not compiled....";
        source.resize(source.size() / 4 * 4);
        std::vector<uint8_t> text(source.begin(), source.end());
        ColorTarget target = { .format = FORMAT_RGBA8_UNORM };
        const GpuRasterDesc desc = { .colorTargets = Span<ColorTarget>(&target, 1) };

        check(gpuCreateComputePipeline(device, {}) == nullptr && said({ "compute shader is empty" }), "an empty shader");
        check(gpuCreateComputePipeline(device, text) == nullptr && said({ "compute shader isn't SPIR-V" }), "a shader that isn't compiled");
        check(gpuCreateComputePipeline(device, ByteSpan(compute.data(), 12)) == nullptr && said({ "isn't SPIR-V" }), "the first few bytes of a shader");
        check(gpuCreateComputePipeline(device, compute, "mian") == nullptr && said({ "no compute entry point \"mian\", only \"main\" (compute)" }), "another entry point");
        const std::string longName(3000, 'x');
        check(gpuCreateComputePipeline(device, compute, longName.c_str()) == nullptr && said({ longName + "\", only \"main\" (compute)" }), "messages can be long");
        check(gpuCreateComputePipeline(device, pixel) == nullptr && said({ "no compute entry point \"main\", only \"main\" (pixel)" }), "a pixel shader to compute with");
        check(gpuCreateGraphicsPipeline(device, pixel, vertex, desc) == nullptr && said({ "no vertex entry point \"main\", only \"main\" (pixel)" }), "vertex and pixel shader swapped");
        check(gpuCreateGraphicsPipeline(device, vertex, vertex, desc) == nullptr && said({ "no pixel entry point \"main\", only \"main\" (vertex)" }), "a vertex shader for the pixels");
        check(gpuCreateGraphicsPipeline(device, vertex, text, desc) == nullptr && said({ "pixel shader isn't SPIR-V" }), "a pixel shader that isn't compiled");
        check(gpuCreateGraphicsMeshletPipeline(device, vertex, pixel, desc) == nullptr && said({ "no mesh entry point \"main\", only \"main\" (vertex)" }), "a vertex shader for the meshlets");

        faults->createPipelines = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        check(gpuCreateComputePipeline(device, compute) == nullptr && said({ "compute pipeline", "out of memory" }), "a compute pipeline the driver can't create");
        faults->createPipelines = VK_ERROR_UNKNOWN;
        check(gpuCreateGraphicsPipeline(device, vertex, pixel, desc) == nullptr && said({ "graphics pipeline", "-13" }), "a graphics pipeline the driver can't create");
        faults->createPipelines = VK_SUCCESS;

        const GpuPipeline pipelines[] = {
            gpuCreateComputePipeline(device, compute),
            gpuCreateGraphicsPipeline(device, vertex, pixel, desc),
            gpuCreateGraphicsMeshletPipeline(device, mesh, pixel, desc)
        };
        bool all = true;
        for (GpuPipeline pipeline : pipelines)
        {
            all = all && pipeline != nullptr;
            gpuFreePipeline(pipeline);
        }
        check(all && messages.empty(), "all three kinds can be created after that");
    }

    void testObjects(GpuDevice device)
    {
        check(gpuMalloc(device, size_t(1) << 50, MEMORY_GPU) == nullptr && said({ "MEMORY_GPU: no 1073741824 MB" }), "too much memory");

        faults->createSemaphore = VK_ERROR_OUT_OF_HOST_MEMORY;
        check(gpuCreateSemaphore(device, 0) == nullptr && said({ "semaphore", "out of memory" }), "a semaphore");
        faults->createSemaphore = VK_SUCCESS;

        GpuAccelerationStructureTrianglesDesc triangles = {};
        GpuAccelerationStructureBuildRange range = { .primitiveCount = 1 };
        GpuAccelerationStructureBlasDesc blas = { .type = GEOMETRY_TYPE_TRIANGLES, .triangles = Span<GpuAccelerationStructureTrianglesDesc>(&triangles, 1) };
        GpuAccelerationStructureDesc desc = { .type = TYPE_BOTTOM_LEVEL, .blasDesc = blas, .buildRanges = Span<GpuAccelerationStructureBuildRange>(&range, 1) };
        void* memory = gpuMalloc(device, 65536, MEMORY_GPU);
        faults->createAccelerationStructure = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        check(gpuCreateAccelerationStructure(device, desc, memory, 65536) == nullptr && said({ "acceleration structure", "out of memory" }), "an acceleration structure");
        faults->createAccelerationStructure = VK_SUCCESS;
        gpuFree(device, memory);

        // Debuggers see the name of a texture's memory.
        const GpuTextureDesc texture = { .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM };
        const auto size = gpuTextureSizeAlign(device, texture);
        for (const char* name : { "a texture", static_cast<const char*>(nullptr) })
        {
            std::memset(faults->objectName, 0, sizeof(faults->objectName));
            void* named = gpuMalloc(device, 3 * size.align + size.size, size.align, MEMORY_GPU, name);
            void* others = gpuMalloc(device, 100, MEMORY_GPU, "another");
            gpuDestroyTexture(gpuCreateTexture(device, texture, static_cast<char*>(named) + 3 * size.align));
            check(std::string(faults->objectName) == (name != nullptr ? name : ""), name != nullptr ? "a texture has the name of the memory it is in" : "  and none if that has none");
            gpuFree(device, named);
            gpuFree(device, others);
        }

        // Without a hook, messages go to stderr.
        std::fflush(stderr);
        const int screen = dup(STDERR_FILENO);
        std::FILE* file = std::tmpfile();
        dup2(fileno(file), STDERR_FILENO);
        gpuSetMessageHook(nullptr);
        gpuCreateComputePipeline(device, {});
        std::fflush(stderr);
        gpuSetMessageHook(onMessage);
        dup2(screen, STDERR_FILENO);
        close(screen);
        char text[256] = {};
        std::rewind(file);
        const size_t length = std::fread(text, 1, sizeof(text) - 1, file);
        std::fclose(file);
        check(messages.empty() && std::string(text, length) == "NoGraphicsAPI: can't create a pipeline: the compute shader is empty\n", "messages go to stderr without a hook");
    }

    // No memory for command buffers: the app's, and those the library records itself.
    void testCommandBuffers(GpuDevice device)
    {
        auto queue = gpuCreateQueue(device);
        auto semaphore = gpuCreateSemaphore(device, 0);
        uint64_t value = 0;
        const auto submit = [&](GpuCommandBuffer cb)
        {
            const bool submitted = gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, value + 1) == RESULT_SUCCESS;
            return submitted && gpuWaitSemaphore(semaphore, ++value) == RESULT_SUCCESS;
        };
        for (VkResult Faults::* fault : { &Faults::createCommandPool, &Faults::allocateCommandBuffers, &Faults::beginCommandBuffer })
        {
            const char* what = fault == &Faults::createCommandPool ? "no command pool" : fault == &Faults::allocateCommandBuffers ? "no command buffer"
                                                                                                                                  : "no memory to record with";
            faults->*fault = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            std::vector<GpuCommandBuffer> started; // used again as long as there are any
            while (started.size() < 10 && (started.empty() || started.back() != nullptr))
            {
                started.push_back(gpuStartCommandRecording(queue));
            }
            check(started.back() == nullptr && said({ "command buffer", "out of memory" }), what);
            faults->*fault = VK_SUCCESS;
            started.back() = gpuStartCommandRecording(queue);
            bool submitted = true;
            for (GpuCommandBuffer cb : started)
            {
                submitted = submitted && cb != nullptr && submit(cb);
            }
            check(submitted && messages.empty(), "  and it can be recorded after that");
        }

        // A new texture, which the next submission sets up.
        const GpuTextureDesc desc = { .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC };
        const auto size = gpuTextureSizeAlign(device, desc);
        void* memory = gpuMalloc(device, size.size, size.align, MEMORY_GPU);
        auto texture = gpuCreateTexture(device, desc, memory);
        auto texels = static_cast<uint32_t*>(gpuMalloc(device, 64));
        auto back = static_cast<uint32_t*>(gpuMalloc(device, 64, MEMORY_READBACK));
        std::fill_n(texels, 16, 0x12345678u);
        const auto copy = [&]
        {
            auto cb = gpuStartCommandRecording(queue);
            gpuCopyToTexture(cb, gpuHostToDevicePointer(device, texels), texture);
            gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
            gpuCopyFromTexture(cb, gpuHostToDevicePointer(device, back), texture);
            return cb;
        };
        auto cb = copy();
        faults->beginCommandBuffer = VK_ERROR_OUT_OF_HOST_MEMORY;
        check(!submit(cb) && said({ "work not submitted", "out of memory" }), "no memory to set up a new texture");
        faults->beginCommandBuffer = VK_SUCCESS;
        check(submit(copy()) && back[0] == texels[0] && back[15] == texels[0] && messages.empty(), "  the next submission does");
        gpuDestroyTexture(texture);
        gpuFree(device, memory);
        gpuFree(device, texels);
        gpuFree(device, back);
        gpuDestroySemaphore(semaphore);
        gpuDestroyQueue(queue);
    }

    // An app's frames, that go on drawing when there is no image.
    struct Frames
    {
        TestWindow& testWindow;
        GpuQueue queue;
        GpuSwapchain swapchain;
        GpuSemaphore semaphore;
        uint64_t frame = 0;
        int images = 0; // of the last draw()
        RESULT submitted = RESULT_SUCCESS;

        void draw(int count)
        {
            images = 0;
            for (int i = 0; i < count && submitted == RESULT_SUCCESS; i++)
            {
                testWindow.stopIfClosed(failures > 0);
                auto cb = gpuStartCommandRecording(queue);
                if (GpuTexture image = gpuSwapchainImage(swapchain))
                {
                    images++;
                    gpuBeginRenderPass(cb, { .color = { { image } } });
                    gpuEndRenderPass(cb);
                }
                submitted = gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, frame + 1);
                if (submitted == RESULT_SUCCESS)
                {
                    gpuPresent(swapchain, semaphore, ++frame);
                }
                if (frame > 2)
                {
                    gpuWaitSemaphore(semaphore, frame - 2);
                }
            }
        }
    };

    void testSwapchain(GpuDevice device, TestWindow& testWindow, ngapi::Window* window, GpuSurface surface)
    {
        auto queue = gpuCreateQueue(device);
        const auto create = [&]()
        { return gpuCreateSwapchain(device, surface, 2, PRESENT_MODE_FIFO); };

        check(gpuCreateSwapchain(device, nullptr, 2) == nullptr && said({ "can't create a swapchain", "no surface" }), "a swapchain without a surface");
        auto noSurface = gpuCreateSurface(nullptr); // as when the window system couldn't make one
        check(gpuCreateSwapchain(device, noSurface, 2) == nullptr && said({ "can't create a swapchain", "no surface" }), "  or with an empty one");
        gpuDestroySurface(noSurface);
        faults->createSwapchain = VK_ERROR_SURFACE_LOST_KHR;
        check(create() == nullptr && said({ "can't create a swapchain", "surface is lost" }), "a swapchain that can't be created");
        faults->createSwapchain = VK_SUCCESS;

        Frames frames = { testWindow, queue, create(), gpuCreateSemaphore(device, 0) };
        const GpuTextureDesc desc = gpuSwapchainDesc(frames.swapchain);
        const auto size = [&]
        {
            const uint3 dimensions = gpuSwapchainDesc(frames.swapchain).dimensions;
            return std::to_string(dimensions.x) + " x " + std::to_string(dimensions.y);
        };
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "it can be created after that");

        // Each of these for a few frames, and then no more.
        struct Failure
        {
            const char* name;
            VkResult Faults::* call;
            VkResult result;
            int images; // of the 5
            const char* message;
        };
        const Failure swapchainFailures[] = {
            { "the surface is lost while acquiring", &Faults::acquireNextImage, VK_ERROR_SURFACE_LOST_KHR, 0, "no image to draw to: the window's surface is lost" },
            { "out of memory while acquiring", &Faults::acquireNextImage, VK_ERROR_OUT_OF_DEVICE_MEMORY, 0, "no image to draw to: the driver is out of memory" },
            { "the window changes all the time", &Faults::acquireNextImage, VK_ERROR_OUT_OF_DATE_KHR, 0, "no image to draw to: the window keeps changing" },
            { "it can't be presented", &Faults::queuePresent, VK_ERROR_SURFACE_LOST_KHR, 5, "image not presented: the window's surface is lost" },
            { "each present finds it out of date", &Faults::queuePresent, VK_ERROR_OUT_OF_DATE_KHR, 5, nullptr },
        };
        for (const Failure& failure : swapchainFailures)
        {
            faults->*failure.call = failure.result;
            frames.draw(5);
            faults->*failure.call = VK_SUCCESS;
            const int images = frames.images;
            // Every present says so, but no image only once.
            bool ok = failure.message == nullptr ? messages.empty() : messages.size() == (images == 0 ? 1 : 5);
            for (const std::string& message : messages)
            {
                ok = ok && message.find(failure.message) == 0;
            }
            check(images == failure.images && ok, failure.name);
            messages.clear();
            frames.draw(5);
            check(frames.images == 5 && frames.submitted == RESULT_SUCCESS && messages.empty(), "  and works again after that");
        }

        uint32_t before = faults->swapchainsCreated;
        faults->outOfDate = 2;
        frames.draw(5);
        check(frames.images == 5 && messages.empty() && faults->swapchainsCreated == before + 2, "out of date now and then: rebuilt without missing a frame");

        before = faults->swapchainsCreated;
        faults->queuePresent = VK_ERROR_SURFACE_LOST_KHR;
        frames.draw(1);
        faults->queuePresent = VK_SUCCESS;
        messages.clear();
        frames.draw(5);
        check(frames.images == 5 && faults->swapchainsCreated == before + 1, "it is rebuilt after it couldn't be presented");

        before = faults->presents;
        gpuPresent(frames.swapchain, frames.semaphore, frames.frame);
        check(faults->presents == before && messages.empty(), "an image is presented once");

        auto cb = gpuStartCommandRecording(queue);
        gpuBeginRenderPass(cb, { .color = { { gpuSwapchainImage(frames.swapchain) } } });
        gpuEndRenderPass(cb);
        gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), frames.semaphore, ++frames.frame);
        before = faults->presents;
        faults->beginCommandBuffer = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        gpuPresent(frames.swapchain, frames.semaphore, frames.frame);
        faults->beginCommandBuffer = VK_SUCCESS;
        check(faults->presents == before && said({ "image not presented", "out of memory" }), "no memory to present with");
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "  and works again after that");

        // It has to be rebuilt, which can't be done.
        faults->queuePresent = VK_ERROR_OUT_OF_DATE_KHR;
        faults->createSwapchain = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        frames.draw(1);
        faults->queuePresent = VK_SUCCESS;
        check(frames.images == 1 && messages.empty(), "it can't be rebuilt");
        frames.draw(5);
        faults->createSwapchain = VK_SUCCESS;
        check(frames.images == 0 && said({ "no image to draw to", "out of memory" }), "  so there is no image");
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "  and works again after that");

        // Minimized: the window's events and the rest of the frame go on.
        faults->minimized = true;
        faults->queuePresent = VK_ERROR_OUT_OF_DATE_KHR;
        frames.draw(1);
        faults->queuePresent = VK_SUCCESS;
        std::string last = size();
        const uint32_t created = faults->swapchainsCreated;
        const uint32_t presents = faults->presents;
        const uint32_t idleWaits = faults->idleWaits;
        const auto start = std::chrono::steady_clock::now();
        frames.draw(20);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        check(frames.images == 0 && frames.submitted == RESULT_SUCCESS && messages.empty(), "minimized: no image, and no message");
        check(faults->swapchainsCreated == created && faults->presents == presents, "  nothing is made or presented meanwhile");
        check(faults->idleWaits == idleWaits, "  no frame waits for the GPU");
        check(ms >= 190 && ms < 5000, "  20 frames take a bit of time (" + std::to_string(static_cast<int>(ms)) + " ms), but not long");
        check(size() == last, "  its size is still the last one");
        faults->minimized = false;
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "  and works again after that");

        // Minimized while it is being rebuilt, after the library looked.
        faults->minimizedAfter = 1;
        faults->queuePresent = VK_ERROR_OUT_OF_DATE_KHR;
        frames.draw(1);
        faults->queuePresent = VK_SUCCESS;
        frames.draw(2);
        check(frames.images == 0 && messages.empty(), "minimized while it is rebuilt");
        faults->minimizedAfter = UINT32_MAX;
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "  and works again after that");

        // Lost for good: a swapchain for another surface takes over.
        faults->createSwapchain = faults->acquireNextImage = VK_ERROR_SURFACE_LOST_KHR;
        frames.draw(2);
        check(frames.images == 0 && said({ "surface is lost" }), "the surface is lost");
        gpuDestroySwapchain(frames.swapchain);
        faults->createSwapchain = faults->acquireNextImage = VK_SUCCESS;
        frames.swapchain = create();
        frames.draw(5);
        check(frames.images == 5 && messages.empty(), "  and a new swapchain works");
        gpuWaitSemaphore(frames.semaphore, frames.frame);
        last = size();
        gpuDestroySwapchain(frames.swapchain);

        faults->minimized = true;
        frames.swapchain = create();
        const GpuTextureDesc none = frames.swapchain != nullptr ? gpuSwapchainDesc(frames.swapchain) : GpuTextureDesc{};
        check(frames.swapchain != nullptr && none.format == desc.format && none.dimensions.x == 0 && none.dimensions.y == 0, "created minimized: the format is known, and the size 0");
        frames.draw(2);
        check(frames.images == 0 && messages.empty(), "  no image");
        faults->minimized = false;
        frames.draw(5);
        check(frames.images == 5 && size() == last && messages.empty(), "  and works after that, with its size");

        faults->minimized = true;
        auto unused = create();
        gpuDestroySwapchain(unused);
        faults->minimized = false;
        check(messages.empty(), "a swapchain that never was can be destroyed");

        gpuWaitSemaphore(frames.semaphore, frames.frame);
        gpuDestroySwapchain(frames.swapchain);

        // Where only the window knows its size, and nothing gets OUT_OF_DATE when it changes.
        faults->size = { UINT32_MAX, UINT32_MAX };
        frames.swapchain = create();
        check(size() == last, "a surface that doesn't report its size has the window's");
        bool followed = true;
        for (int width : { 400, 300, 350 })
        {
            ngapi::resizeWindow(window, width, 64);
            for (int i = 0; i < 100 && size() != std::to_string(width) + " x 64"; i++)
            {
                frames.draw(1);
            }
            followed = followed && size() == std::to_string(width) + " x 64";
        }
        check(followed && messages.empty(), "  and follows it");
        before = faults->swapchainsCreated;
        frames.draw(5);
        check(faults->swapchainsCreated == before, "  without being rebuilt when it stays the same");
        gpuSetSurfaceSize(surface, 50, 30);
        check(gpuSwapchainImage(frames.swapchain) != nullptr && size() == "50 x 30" && faults->swapchainsCreated == before + 1, "  the next image has the new size");
        gpuPresent(frames.swapchain, frames.semaphore, frames.frame);
        gpuSetSurfaceSize(surface, 0, 0);
        check(gpuSwapchainImage(frames.swapchain) != nullptr && size() == "50 x 30", "  and keeps it while there is no other");
        gpuPresent(frames.swapchain, frames.semaphore, frames.frame);
        faults->size = { 350, 64 };
        gpuSetSurfaceSize(nullptr, 1, 1);
        gpuWaitSemaphore(frames.semaphore, frames.frame);
        gpuDestroySwapchain(frames.swapchain);
        frames.swapchain = create();
        before = faults->swapchainsCreated;
        gpuSetSurfaceSize(surface, 50, 30);
        frames.draw(5);
        check(size() == "350 x 64" && faults->swapchainsCreated == before, "a surface that reports its size has that one");
        faults->size = { 0, 0 };
        gpuWaitSemaphore(frames.semaphore, frames.frame);
        gpuDestroySwapchain(frames.swapchain);
        gpuDestroySemaphore(frames.semaphore);
        gpuDestroyQueue(queue);
    }

    // A GPU that crashed, as the driver tells it.
    struct Crash
    {
        GpuDevice device;
        std::vector<void*> memory = {}; // to free afterwards
        std::string where = "";         // the last address, as the library writes it
        VkDeviceAddress copiedHeap = 0; // what the library copies texture heaps to, on a GPU where it does

        char* allocate(size_t bytes, MEMORY kind, const char* name)
        {
            memory.push_back(gpuMalloc(device, bytes, kind, name));
            return static_cast<char*>(memory.back());
        }

        void at(const void* address, VkDeviceSize precision = 1, VkDeviceFaultAddressTypeEXT type = VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT)
        {
            const auto value = reinterpret_cast<unsigned long long>(address);
            faults->addresses[faults->addressCount++] = { type, value, precision };
            precision = std::max<VkDeviceSize>(precision, 1);
            char text[64];
            std::snprintf(text, sizeof(text), precision > 1 ? "0x%llx to 0x%llx" : "0x%llx", value / precision * precision, value / precision * precision + precision - 1);
            where = text;
        }
    };

    // Loses a device after `crash`, and compares what is said about the reason. @ is where it was.
    template <typename How>
    void lose(uint32_t deviceIndex, const std::string& what, std::string expected, How how)
    {
        Crash crash = { gpuCreateDevice(deviceIndex) };
        faults->lastBuffer = 0;
        auto queue = gpuCreateQueue(crash.device);
        crash.copiedHeap = faults->lastBuffer;
        auto semaphore = gpuCreateSemaphore(crash.device, 0);
        faults->addressCount = 0;
        how(crash);
        faults->queueSubmit = VK_ERROR_DEVICE_LOST;
        auto commandBuffer = gpuStartCommandRecording(queue);
        gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, 1);
        faults->queueSubmit = VK_SUCCESS;

        if (const size_t at = expected.find('@'); at != std::string::npos)
        {
            expected.replace(at, 1, crash.where);
        }
        expected = "the device is lost: the GPU crashed or hung, and does no more work" + expected;
        const std::vector<std::string> said = std::move(messages);
        messages.clear();
        for (void* allocation : crash.memory)
        {
            gpuFree(crash.device, allocation);
        }
        gpuDestroySemaphore(semaphore);
        gpuDestroyQueue(queue);
        gpuDestroyDevice(crash.device);
        const bool ok = said.size() == 1 && said[0] == expected && messages.empty();
        messages.insert(messages.begin(), said.begin(), said.end());
        check(ok, what);
        if (!ok)
        {
            std::cout << "       expected: " << expected << "\n";
        }
        messages.clear();
    }

    // Whether validation is from before VK_KHR_device_fault. It would complain about that, so the
    // library does without then.
    bool validationIsOlder()
    {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> layers(count);
        vkEnumerateInstanceLayerProperties(&count, layers.data());
        return std::any_of(layers.begin(), layers.end(), [](const VkLayerProperties& layer)
                           { return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0 && layer.specVersion < DEVICE_FAULT_SINCE; });
    }

    // `reports`: with VK_KHR_device_fault, and not VK_EXT_device_fault.
    void testWhyLost(uint32_t deviceIndex, bool reports)
    {
        bool& extension = reports ? faults->reportExtension : faults->faultExtension;
        bool& feature = reports ? faults->reportFeature : faults->faultFeature;
        std::cout << (reports ? "  why the device is lost, from VK_KHR_device_fault\n" : "  why the device is lost, from VK_EXT_device_fault\n");
        const auto expect = [&](const std::string& what, const std::string& expected, auto how)
        { lose(deviceIndex, what, expected, how); };
        const auto null = [](Crash& crash)
        { crash.at(nullptr); };

        expect("a device that doesn't tell why it is lost", "", null);
        extension = true;
        expect("one with only the extension for it", "", null);
        feature = true;
        faults->getFaultInfo = VK_ERROR_OUT_OF_HOST_MEMORY;
        expect("one that fails to", "", null);
        faults->getFaultInfo = VK_SUCCESS;

        // Some know the address, and some only the page that it is in.
        expect("a null pointer", "\n  it read 0x0: a null pointer", null);
        expect("  a member", "\n  it read 0x18: 24 bytes past a null pointer", [](Crash& crash)
               { crash.at(reinterpret_cast<void*>(0x18)); });
        expect("  its page", "\n  it read 0x0 to 0xfff: a null pointer, or close to one", [](Crash& crash)
               { crash.at(reinterpret_cast<void*>(0x18), 4096); });
        expect("  an element", "\n  it wrote to 0x5000 to 0x5fff: about 20 KB past a null pointer", [](Crash& crash)
               { crash.at(reinterpret_cast<void*>(0x5123), 4096, VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT); });

        const auto shadowMap = [](ptrdiff_t offset, VkDeviceFaultAddressTypeEXT type = VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT)
        {
            return [offset, type](Crash& crash)
            { crash.at(crash.allocate(1 << 20, MEMORY_GPU, "shadow map") + offset, 1, type); };
        };
        const std::string itsName = "\"shadow map\" (1048576 bytes of MEMORY_GPU)";
        expect("the start of an allocation", "\n  it read @: in " + itsName, shadowMap(0));
        expect("  its last byte", "\n  it wrote to @: in " + itsName, shadowMap((1 << 20) - 1, VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT));
        expect("  past it", "\n  it ran @: 512 bytes past the end of " + itsName, shadowMap((1 << 20) + 512, VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT));
        expect("  far past it", "\n  it read @: about 33 MB past the end of " + itsName, shadowMap(34 << 20));
        expect("  before it", "\n  it read @: 1 byte before " + itsName, shadowMap(-1));
        expect("nowhere", "\n  it read @: nowhere near any memory from gpuMalloc", [](Crash& crash)
               { crash.at(reinterpret_cast<void*>(0x4141414141414141)); });
        // Sizes are rounded up to 256 bytes, and to 1024 on NVIDIA's GPUs: these come out the same.
        expect("memory without a name", "\n  it read @: in memory without a name (1024 bytes of MEMORY_GPU)", [](Crash& crash)
               { crash.at(crash.allocate(1000, MEMORY_GPU, nullptr)); });
        constexpr size_t PAGE = 16384;
        const std::string small = "\"small\" (1024 bytes of MEMORY_GPU)";
        expect("many in the same page", "\n  it read @: in or near " + small + ", " + small + ", " + small + " or 13 more", [](Crash& crash)
               {
                   const char* first = crash.allocate(1024, MEMORY_GPU, "small");
                   for (int i = 0; i < 40; i++)
                   {
                       crash.allocate(1024, MEMORY_GPU, "small");
                   }
                   crash.at(first + PAGE, PAGE); });
        expect("  what has the most of the page first", "\n  it read @: in or near \"particles\" (65536 bytes of MEMORY_GPU), \"large\" (4096 bytes of MEMORY_GPU), \"before\" (17408 bytes of MEMORY_GPU) or 2 more", [](Crash& crash)
               {
                   // A page with the end of one, two small ones, a larger one, and the start of the one that it was.
                   // (gpuMalloc's align wouldn't do: it is from the start of a block, which can be anywhere on lavapipe.)
                   const auto end = reinterpret_cast<uintptr_t>(crash.allocate(1024, MEMORY_GPU, "first")) + 1024;
                   if (end % PAGE != 0)
                   {
                       crash.allocate(PAGE - end % PAGE, MEMORY_GPU, "up to a page");
                   }
                   char* before = crash.allocate(PAGE + 1024, MEMORY_GPU, "before");
                   crash.allocate(1024, MEMORY_GPU, "small");
                   crash.allocate(1024, MEMORY_GPU, "small");
                   crash.allocate(4096, MEMORY_GPU, "large");
                   crash.allocate(65536, MEMORY_GPU, "particles");
                   crash.at(before + PAGE, PAGE); });
        expect("freed memory", "\n  it read @: in \"old heap\" (32768 bytes of MEMORY_DESCRIPTOR), which was freed", [](Crash& crash)
               {
                   void* heap = gpuMalloc(crash.device, 32768, MEMORY_DESCRIPTOR, "old heap");
                   crash.at(static_cast<char*>(gpuHostToDevicePointer(crash.device, heap)) + 32);
                   gpuFree(crash.device, heap); });

        // Larger than a pool's blocks, so it has one of its own, which goes back when it is freed.
        constexpr size_t LEVEL = 300 << 20;
        const auto oldLevel = [](size_t offset)
        {
            return [offset](Crash& crash)
            {
                void* level = gpuMalloc(crash.device, LEVEL, MEMORY_GPU, "old level");
                crash.at(static_cast<char*>(level) + offset);
                gpuFree(crash.device, level);
            };
        };
        expect("  of a pool", "\n  it read @: in \"old level\" (314572800 bytes of MEMORY_GPU), which was freed", oldLevel(12345));
        expect("  beside it in its block", "\n  it read @: in a block of MEMORY_GPU, which was freed", oldLevel(LEVEL + 100));
        expect("  many in a block", "\n  it read @: in \"new\" (1048576 bytes of MEMORY_GPU), which was freed", [](Crash& crash)
               {
                   // Two blocks, and the first goes back: the second is the spare.
                   void* large = gpuMalloc(crash.device, 200 << 20, MEMORY_GPU);
                   std::vector<void*> all;
                   for (int i = 0; i < 100; i++)
                   {
                       all.push_back(gpuMalloc(crash.device, 1 << 20, MEMORY_GPU, "old"));
                   }
                   void* old = all.front(); // in the first block
                   gpuFree(crash.device, old);
                   all.front() = gpuMalloc(crash.device, 1 << 20, MEMORY_GPU, "new");
                   crash.at(static_cast<char*>(old) + 5);
                   const bool same = all.front() == old;
                   gpuFree(crash.device, large);
                   for (void* ptr : all)
                   {
                       gpuFree(crash.device, ptr);
                   }
                   check(same && gpuMemoryStats(crash.device, MEMORY_GPU).blocks == 1, "  (one block went back)"); });
        expect("  whose address is used again", "\n  it read @: 100 bytes past the end of \"new level\" (314572800 bytes of MEMORY_GPU)", [&](Crash& crash)
               {
                   oldLevel(0)(crash);
                   faults->addressCount = 0;
                   crash.at(crash.allocate(LEVEL, MEMORY_GPU, "new level") + LEVEL + 100); });

        bool copiesHeaps = false;
        lose(deviceIndex, "the device", "\n  it read 0x0: a null pointer", [&](Crash& crash)
             {
                 crash.at(nullptr);
                 copiesHeaps = crash.copiedHeap != 0; });
        if (copiesHeaps)
        {
            expect("the library's copy of a texture heap", "\n  it read @: in the library's copy of a texture heap", [](Crash& crash)
                   { crash.at(reinterpret_cast<void*>(crash.copiedHeap)); });
        }

        // As on a GPU, whose addresses aren't the CPU's.
        faults->addressOffset = 1ull << 40;
        for (const auto& [kind, name] : { std::pair(MEMORY_DEFAULT, "MEMORY_DEFAULT"), std::pair(MEMORY_READBACK, "MEMORY_READBACK"), std::pair(MEMORY_DESCRIPTOR, "MEMORY_DESCRIPTOR") })
        {
            const std::string particles = "\n  it read @: in \"particles\" (1024 bytes of " + std::string(name) + ")";
            expect("the CPU's address of " + std::string(name), particles + ", but at the CPU's address: gpuHostToDevicePointer has the GPU's", [kind](Crash& crash)
                   { crash.at(crash.allocate(1024, kind, "particles") + 512); });
            expect("  the GPU's", particles, [kind](Crash& crash)
                   { crash.at(gpuHostToDevicePointer(crash.device, crash.allocate(1024, kind, "particles") + 512)); });
        }
        const std::string tiny = "\"tiny\" (1024 bytes of MEMORY_DEFAULT)";
        expect("  many in the same page", "\n  it read @: in or near " + tiny + ", " + tiny + ", " + tiny + " or 13 more, but at the CPU's address: gpuHostToDevicePointer has the GPU's", [](Crash& crash)
               {
                   const char* first = crash.allocate(1024, MEMORY_DEFAULT, "tiny");
                   for (int i = 0; i < 40; i++)
                   {
                       crash.allocate(1024, MEMORY_DEFAULT, "tiny");
                   }
                   crash.at(first + PAGE, PAGE); });
        faults->addressOffset = 0;

        const std::string unknown = "\n  the driver knows of no bad address: a shader that doesn't end can be the reason";
        const auto nothing = [](Crash&) {};
        expect("no address", unknown, nothing);
        expect("  only an instruction's", unknown, [](Crash& crash)
               {
                   crash.at(nullptr, 1, VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT);
                   crash.at(nullptr, 1, VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT);
                   crash.at(nullptr, 0, VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT); });
        faults->description = "it was too hot";
        faults->vendorDescription = "a fan stopped";
        faults->dumpSize = 100000;
        expect("  the driver's own words", unknown + "\n  the driver says: it was too hot\n  the driver says: a fan stopped", nothing);
        expect("  which an address is better than", "\n  it used 0x0 to 0xfff: a null pointer, or close to one", [](Crash& crash)
               { crash.at(nullptr, 4096, VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT); });
        faults->description = "";
        faults->vendorDescription = nullptr;
        faults->dumpSize = 0;

        std::string eight;
        for (int i = 2; i <= 9; i++)
        {
            eight += "\n  it read 0x" + std::to_string(i) + ": " + std::to_string(i) + " bytes past a null pointer";
        }
        expect("many addresses", eight, [](Crash& crash)
               {
                   for (uintptr_t i = 2; i <= 13; i++)
                   {
                       crash.at(reinterpret_cast<void*>(i));
                   } });
        expect("the same one again", "\n  it read 0x0: a null pointer\n  it wrote to 0x0: a null pointer", [](Crash& crash)
               {
                   crash.at(nullptr);
                   crash.at(nullptr, 1, VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT);
                   crash.at(nullptr); });
        extension = feature = false;
    }

    // Which of the two the library asks, where a device has both.
    void testWhichReports(uint32_t deviceIndex, bool mayReport)
    {
        const auto null = [](Crash& crash)
        { crash.at(nullptr); };
        const std::string why = "\n  it read 0x0: a null pointer";
        faults->faultExtension = faults->faultFeature = faults->reportExtension = true;
        lose(deviceIndex, "VK_KHR_device_fault without its feature: the other one is asked", why, null);
        check(!faults->reports, "  and that isn't turned on");
        faults->reportFeature = true;
        lose(deviceIndex, "both", why, null);
        check(faults->reports == mayReport, mayReport ? "  VK_KHR_device_fault is asked" : "  VK_KHR_device_fault isn't asked, as validation doesn't know it");
        faults->faultExtension = faults->faultFeature = faults->reportExtension = faults->reportFeature = false;
    }

    // Freeing a texture heap that is still used would crash the GPU, which not every driver notices.
    void testHeapInUse(uint32_t deviceIndex)
    {
        auto device = gpuCreateDevice(deviceIndex);
        auto queue = gpuCreateQueue(device);
        auto computeQueue = gpuCreateQueue(device, QUEUE_COMPUTE);
        auto semaphore = gpuCreateSemaphore(device, 0);
        uint64_t submitted = 0;
        constexpr size_t MEGABYTE = 1 << 20;
        auto bytes = static_cast<char*>(gpuMalloc(device, 2 * MEGABYTE, MEMORY_GPU, "bytes"));
        const auto newHeap = [&](const char* name)
        { return gpuMalloc(device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR, name); };
        const auto record = [&](GpuQueue on, std::vector<void*> heaps, int copies = 0)
        {
            auto cb = gpuStartCommandRecording(on);
            for (void* heap : heaps)
            {
                gpuSetActiveTextureHeapPtr(cb, gpuHostToDevicePointer(device, heap));
            }
            for (int i = 0; i < copies; i++)
            {
                gpuMemCpy(cb, bytes, bytes + MEGABYTE, MEGABYTE);
                gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
            }
            return cb;
        };
        const auto submit = [&](GpuQueue to, GpuCommandBuffer cb)
        { return gpuSubmit(to, Span<GpuCommandBuffer>(&cb, 1), semaphore, submitted + 1) == RESULT_SUCCESS && ++submitted != 0; };
        const auto wait = [&]
        { return gpuWaitSemaphore(semaphore, submitted) == RESULT_SUCCESS; };
        const auto refuses = [&](void* heap, const std::string& name)
        {
            gpuFree(device, heap);
            const bool ok = messages == std::vector<std::string>{ "gpuFree does nothing: the GPU isn't done with a command buffer that uses the texture heap" + name };
            messages.clear();
            return ok;
        };
        const auto frees = [&](void* heap)
        {
            gpuFree(device, heap);
            return messages.empty();
        };

        void* heap = newHeap("old heap");
        void* second = newHeap(nullptr);
        void* unused = newHeap("unused heap");
        auto cb = record(queue, { heap, second, heap });
        check(refuses(heap, " \"old heap\"") && refuses(second, ""), "freeing a texture heap that a command buffer uses");
        check(frees(unused), "  but not another one");
        check(submit(queue, cb) && wait() && messages.empty(), "  the command buffer can still be submitted");
        check(frees(heap) && frees(second), "  and the heap freed once that is done");

        for (GpuQueue each : { queue, computeQueue })
        {
            heap = newHeap("old heap");
            bool ok = submit(each, record(each, { heap }, 2000)) && refuses(heap, " \"old heap\"");
            ok = wait() && frees(heap) && ok;
            check(ok, each == queue ? "freeing one that the GPU uses" : "  on another queue");
        }

        heap = newHeap("old heap");
        bool freed = false;
        bool ok = submit(queue, record(queue, { heap }));
        for (int i = 0; i < 10000 && !freed; i++) // it frees it once it says nothing
        {
            gpuFree(device, heap);
            freed = messages.empty();
            messages.clear();
            std::this_thread::sleep_for(std::chrono::milliseconds(freed ? 0 : 1));
        }
        check(ok && freed, "freeing one that the GPU is done with, though nothing waited for it");

        // What one thread waited for can be taken back by another, at the same time.
        std::vector<std::thread> threads;
        std::atomic<bool> allDone = true;
        for (int thread = 0; thread < 4; thread++)
        {
            threads.emplace_back([&]
                                 {
                                     auto own = gpuCreateSemaphore(device, 0);
                                     for (uint64_t i = 1; i <= 200; i++)
                                     {
                                         void* mine = newHeap("a thread's heap");
                                         auto commandBuffer = record(queue, { mine });
                                         if (gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), own, i) != RESULT_SUCCESS || gpuWaitSemaphore(own, i) != RESULT_SUCCESS)
                                         {
                                             allDone = false;
                                         }
                                         gpuFree(device, mine);
                                     }
                                     gpuDestroySemaphore(own); });
        }
        for (std::thread& thread : threads)
        {
            thread.join();
        }
        check(allDone && messages.empty(), "four threads that each free one after waiting");
        messages.clear();

        heap = newHeap("old heap");
        check(!submit(queue, record(computeQueue, { heap })) && said({ "work not submitted" }) && frees(heap), "freeing one after the work that uses it was refused");

        gpuFree(device, bytes);
        gpuDestroySemaphore(semaphore);
        gpuDestroyQueue(computeQueue);
        gpuDestroyQueue(queue);
        gpuDestroyDevice(device);
        check(messages.empty(), "  all of them are gone");
        messages.clear();
    }

    // As on a GPU that crashed and was reset, which the driver doesn't tell: work that was cut short
    // counts as done. With VK_KHR_device_fault (`reports`) it still says why.
    void testCutShort(uint32_t deviceIndex, bool driverNotices, bool noticedByWait, bool reports = false)
    {
        faults->faultExtension = faults->faultFeature = true;
        faults->reportExtension = faults->reportFeature = reports;
        faults->addressCount = 1;
        faults->addresses[0] = { VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT, 0, 4096 };
        auto device = gpuCreateDevice(deviceIndex);
        auto queue = gpuCreateQueue(device);
        auto transferQueue = gpuCreateQueue(device, QUEUE_TRANSFER);
        auto semaphore = gpuCreateSemaphore(device, 0);
        void* heap = gpuMalloc(device, 1024 * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR, "heap");
        uint64_t submitted = 0;
        const auto submit = [&](GpuQueue to, size_t count = 2, VkResult setUp = VK_SUCCESS)
        {
            GpuCommandBuffer commandBuffers[] = { gpuStartCommandRecording(to), count == 2 ? gpuStartCommandRecording(to) : nullptr };
            if (to == queue)
            {
                gpuSetActiveTextureHeapPtr(commandBuffers[0], gpuHostToDevicePointer(device, heap));
            }
            faults->beginCommandBuffer = setUp;
            const RESULT result = gpuSubmit(to, Span<GpuCommandBuffer>(commandBuffers, count), semaphore, ++submitted);
            faults->beginCommandBuffer = VK_SUCCESS;
            return result == RESULT_SUCCESS;
        };

        bool ok = true;
        for (int i = 0; i < 10; i++) // so that the command buffers were used before
        {
            ok = submit(queue) && gpuWaitSemaphore(semaphore, submitted) == RESULT_SUCCESS && ok;
        }
        // Nor is work that never started, as setting up the texture failed. The library uses its
        // second command buffer for that then.
        const GpuTextureDesc desc = { .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_TRANSFER_DST };
        const GpuTextureSizeAlign size = gpuTextureSizeAlign(device, desc);
        void* memory = gpuMalloc(device, size.size, size.align, MEMORY_GPU, "texture");
        auto texture = gpuCreateTexture(device, desc, memory);
        ok = !submit(queue, 2, VK_ERROR_OUT_OF_HOST_MEMORY) && said({ "work not submitted" }) && ok;
        ok = submit(queue, 1) && gpuWaitSemaphore(semaphore, submitted) == RESULT_SUCCESS && ok;
        faults->cutShort = true;
        ok = submit(transferQueue) && gpuWaitSemaphore(semaphore, submitted) == RESULT_SUCCESS && ok; // which has no events
        check(ok && messages.empty(), "work that isn't cut short");

        ok = submit(queue);
        const uint32_t idleWaits = faults->idleWaits;
        faults->queueSubmit = driverNotices ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
        if (noticedByWait)
        {
            check(ok && gpuWaitSemaphore(semaphore, submitted) == RESULT_FAILURE, "waiting for work that was cut short fails");
        }
        else
        {
            for (int i = 0; i < 1000 && ok; i++)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ok = submit(queue);
            }
            check(!ok, "submitting after work that was cut short fails");
        }
        check(faults->idleWaits == idleWaits + 1, "  once nothing runs any more");
        const std::string why = driverNotices || reports ? "\n  it read 0x0 to 0xfff: a null pointer, or close to one" : "\n  the driver didn't notice, so it can't say why";
        check(messages == std::vector<std::string>{ "the device is lost: the GPU crashed or hung, and does no more work" + why },
              driverNotices ? "  and then the driver says why" : reports ? "  also if the driver never notices, and it says why"
                                                                         : "  also if the driver never notices");
        messages.clear();
        check(!submit(queue) && gpuWaitSemaphore(semaphore, submitted) == RESULT_FAILURE && gpuWaitSemaphore(semaphore, 1) == RESULT_FAILURE && messages.empty(),
              "  nothing works from then on, and it isn't said again");
        faults->cutShort = false;
        faults->queueSubmit = VK_SUCCESS;

        const uint32_t semaphoreCalls = faults->semaphoreCalls;
        gpuDestroyTexture(texture);
        check(faults->semaphoreCalls == semaphoreCalls, "  destroying a texture doesn't wait for the GPU");
        gpuDestroyTexture(gpuCreateTexture(device, desc, memory)); // which is never set up
        check(!submit(queue) && messages.empty(), "  a new one can be destroyed too, and then nothing uses it");
        gpuFree(device, memory);
        gpuFree(device, heap);
        gpuDestroySemaphore(semaphore);
        gpuDestroyQueue(transferQueue);
        gpuDestroyQueue(queue);
        gpuDestroyDevice(device);
        check(messages.empty(), "  and everything can be destroyed");
        faults->addressCount = 0;
        faults->faultExtension = faults->faultFeature = faults->reportExtension = faults->reportFeature = false;
    }

    // Which part of a frame, named with gpuBeginMarker, the message says the GPU was in.
    // `severalQueues`: only of work on those, in an instance that has them.
    void testParts(uint32_t deviceIndex, bool severalQueues)
    {
        struct Frame
        {
            GpuDevice device;
            GpuQueue queue;
            GpuSemaphore semaphore;
            uint8_t* memory; // the GPU's
            uint64_t submitted = 0;
            uint32_t copies = 0;

            Frame(GpuDevice device, QUEUE kind = QUEUE_GRAPHICS)
                : device(device), queue(gpuCreateQueue(device, kind)), semaphore(gpuCreateSemaphore(device, 0)),
                  memory(static_cast<uint8_t*>(gpuMalloc(device, 1 << 20, MEMORY_GPU)))
            {
            }

            void destroy()
            {
                gpuFree(device, memory);
                gpuDestroySemaphore(semaphore);
                gpuDestroyQueue(queue);
            }

            void work(GpuCommandBuffer cb)
            {
                gpuMemCpy(cb, memory + 16 * ++copies, memory, 16); // each to its own place, so that none has to wait
            }

            void parts(GpuCommandBuffer cb, const std::vector<std::string>& names)
            {
                for (std::string name : names) // copies, which don't live as long as the frame
                {
                    gpuBeginMarker(cb, name.c_str());
                    work(cb);
                    gpuEndMarker(cb);
                    name.assign(name.size(), '#');
                }
            }

            bool submit(GpuCommandBuffer cb)
            {
                return gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, ++submitted) == RESULT_SUCCESS;
            }

            // The GPU wrote so many marks until it crashed: one where the first part begins, and one after
            // each work that something else of another part follows, or nothing.
            void crash(GpuCommandBuffer cb, uint32_t marks)
            {
                faults->marksLeft = marks;
                faults->queueSubmit = VK_ERROR_DEVICE_LOST;
                submit(cb);
                faults->queueSubmit = VK_SUCCESS;
                faults->marksLeft = UINT32_MAX;
            }
        };
        const auto expect = [&](const std::string& what, const std::string& where, auto how)
        {
            Frame frame(gpuCreateDevice(deviceIndex));
            messages.clear();
            how(frame);
            const bool ok = messages == std::vector<std::string>{ "the device is lost: the GPU crashed or hung, and does no more work" + where };
            check(ok, what);
            if (!ok)
            {
                std::cout << "       expected: " << where << "\n";
            }
            messages.clear();
            frame.destroy();
            gpuDestroyDevice(frame.device);
            check(messages.empty(), "  and everything can be destroyed");
            messages.clear();
        };
        const auto in = [](const std::string& where)
        {
            return "\n  it was in " + where + ", or in a later part that didn't wait for it\n  with NGAPI_FULL_BARRIERS=1 all parts wait, to know which one";
        };
        const std::string unnamed = in("work without a name");
        const std::string noNames = "\n  name the parts of a frame with gpuBeginMarker to know which one it was in";
        const auto three = [&](uint32_t marks)
        {
            return [marks](Frame& frame)
            {
                auto cb = gpuStartCommandRecording(frame.queue);
                frame.parts(cb, { "shadows", "lighting", "fog" });
                frame.crash(cb, marks);
            };
        };
        if (severalQueues)
        {
            faults->bufferMarkers = true;
            expect("work on several queues", in("\"particles\" or \"upload\""), [&](Frame& frame)
                   {
                       Frame compute(frame.device, QUEUE_COMPUTE);
                       Frame transfer(frame.device, QUEUE_TRANSFER);
                       auto done = gpuStartCommandRecording(frame.queue);
                       frame.parts(done, { "shadows" });
                       frame.submit(done);
                       faults->nothingDone = true;
                       auto particles = gpuStartCommandRecording(compute.queue);
                       compute.parts(particles, { "particles", "sorting" });
                       faults->marksLeft = 1;
                       compute.submit(particles);
                       auto upload = gpuStartCommandRecording(transfer.queue);
                       transfer.parts(upload, { "earlier upload", "upload" });
                       faults->marksLeft = 2;
                       transfer.submit(upload);
                       auto never = gpuStartCommandRecording(frame.queue);
                       frame.parts(never, { "never started" });
                       frame.crash(never, 0);
                       faults->nothingDone = false;
                       transfer.destroy();
                       compute.destroy(); });
            faults->bufferMarkers = false;
            return;
        }

        expect("parts of a frame, on a device that can't mark them", "", three(2));
        faults->bufferMarkers = true;
        expect("before the first part", unnamed, three(0));
        expect("  in it", in("\"shadows\""), three(1));
        expect("  in the second", in("\"lighting\""), three(2));
        expect("  in the last", in("\"fog\""), three(3));
        expect("  after it", unnamed, three(4));
        setenv("NGAPI_FULL_BARRIERS", "1", 1);
        expect("  for sure, with NGAPI_FULL_BARRIERS", "\n  it was in \"lighting\"", three(2));
        unsetenv("NGAPI_FULL_BARRIERS");
        expect("a frame without names", noNames, [](Frame& frame)
               {
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.work(cb);
                   frame.crash(cb, 0); });

        const std::string nested[] = { "work without a name", "\"frame\"", "\"frame > lighting > sun\"", "\"frame > lighting > \"", "\"frame > lighting\"", "\"frame\"",
                                       "work without a name", "\"next\"", "work without a name" };
        for (uint32_t marks = 0; marks < std::size(nested); marks++)
        {
            expect("parts in others, after " + std::to_string(marks) + " marks: " + nested[marks], in(nested[marks]), [&](Frame& frame)
                   {
                       auto cb = gpuStartCommandRecording(frame.queue);
                       frame.work(cb);
                       gpuBeginMarker(cb, "frame");
                       frame.work(cb);
                       frame.work(cb);
                       gpuBeginMarker(cb, "nothing to do");
                       gpuEndMarker(cb);
                       gpuBeginMarker(cb, "lighting");
                       frame.parts(cb, { "sun" });
                       gpuBeginMarker(cb, nullptr);
                       frame.work(cb);
                       gpuEndMarker(cb);
                       gpuInsertMarker(cb, "not a part");
                       frame.work(cb);
                       gpuEndMarker(cb);
                       frame.work(cb);
                       gpuEndMarker(cb);
                       gpuEndMarker(cb); // of nothing
                       frame.work(cb);
                       frame.parts(cb, { "next" });
                       frame.work(cb);
                       frame.crash(cb, marks); });
        }
        expect("a part with nothing to do, after work without a name", in("\"real\""), [&](Frame& frame)
               {
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.work(cb);
                   gpuBeginMarker(cb, "nothing to do");
                   gpuEndMarker(cb);
                   frame.parts(cb, { "real" });
                   frame.crash(cb, 1); });
        expect("a part that is never ended", in("\"open\""), [&](Frame& frame)
               {
                   // It ends with its command buffer.
                   faults->nothingDone = true; // the first counts as running
                   auto first = gpuStartCommandRecording(frame.queue);
                   gpuBeginMarker(first, "earlier");
                   gpuBeginMarker(first, "inside");
                   frame.work(first);
                   frame.submit(first);
                   auto second = gpuStartCommandRecording(frame.queue);
                   gpuBeginMarker(second, "open");
                   frame.work(second);
                   frame.crash(second, 1);
                   faults->nothingDone = false; });

        // A barrier can't be in a render pass, so NGAPI_FULL_BARRIERS has none there.
        const std::string inPass = ", or in a later part of the render pass";
        const std::string passes[] = { "\"pass\"" + inPass, "\"pass > first\"" + inPass, "\"pass > second\"" + inPass, "\"after\"" };
        setenv("NGAPI_FULL_BARRIERS", "1", 1);
        for (uint32_t step = 0; step < std::size(passes); step++)
        {
            expect("draws: " + passes[step], "\n  it was in " + passes[step], [&](Frame& frame)
                   {
                       ColorTarget target = { .format = FORMAT_RGBA8_UNORM };
                       auto vertexIR = shader("tests/RectVertex");
                       auto pixelIR = shader("tests/RectPixel");
                       auto pipeline = gpuCreateGraphicsPipeline(frame.device, ByteSpan(vertexIR), ByteSpan(pixelIR), { .colorTargets = Span<ColorTarget>(&target, 1) });
                       const GpuTextureDesc desc = { .dimensions = { 16, 16 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_COLOR_ATTACHMENT };
                       const GpuTextureSizeAlign size = gpuTextureSizeAlign(frame.device, desc);
                       void* memory = gpuMalloc(frame.device, size.size, size.align, MEMORY_GPU);
                       GpuTexture texture = gpuCreateTexture(frame.device, desc, memory);
                       frame.submit(gpuStartCommandRecording(frame.queue)); // sets the texture up
                       auto cb = gpuStartCommandRecording(frame.queue);
                       gpuBeginMarker(cb, "pass");
                       gpuBeginRenderPass(cb, { .color = { { texture } } });
                       gpuSetPipeline(cb, pipeline);
                       for (const char* name : { "first", "second" })
                       {
                           gpuBeginMarker(cb, name);
                           gpuDrawIndexedInstanced(cb, frame.memory, frame.memory, frame.memory, 3, 1);
                           gpuEndMarker(cb);
                       }
                       gpuEndRenderPass(cb);
                       gpuEndMarker(cb);
                       frame.parts(cb, { "after" });
                       frame.crash(cb, step + 1);
                       gpuDestroyTexture(texture);
                       gpuFree(frame.device, memory);
                       gpuFreePipeline(pipeline); });
        }
        unsetenv("NGAPI_FULL_BARRIERS");

        std::vector<std::string> many;
        for (int i = 0; i < 1000; i++)
        {
            many.push_back("part " + std::to_string(i));
        }
        expect("very many parts", in("\"part 700\""), [&](Frame& frame)
               {
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.parts(cb, many);
                   frame.crash(cb, 701); });

        const auto usedBefore = [&](Frame& frame)
        {
            for (int i = 0; i < 10; i++)
            {
                auto cb = gpuStartCommandRecording(frame.queue);
                gpuBeginMarker(cb, "old");
                frame.parts(cb, i == 0 ? many : std::vector<std::string>{ "old 1", "old 2", "old 3" });
                gpuEndMarker(cb);
                frame.submit(cb);
                gpuWaitSemaphore(frame.semaphore, frame.submitted);
            }
        };
        expect("command buffers that were used before", in("\"new 1\""), [&](Frame& frame)
               {
                   usedBefore(frame);
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.parts(cb, { "new 0", "new 1", "new 2" });
                   frame.crash(cb, 2); });
        expect("  and don't get to the first part now", unnamed, [&](Frame& frame)
               {
                   usedBefore(frame);
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.parts(cb, { "new 0", "new 1", "new 2", "new 3", "new 4" });
                   frame.crash(cb, 0); });
        expect("  and have no names now", noNames, [&](Frame& frame)
               {
                   usedBefore(frame);
                   frame.crash(gpuStartCommandRecording(frame.queue), 0); });
        expect("work that counts as done, though it was cut short", in("\"lighting\""), [&](Frame& frame)
               {
                   faults->cutShort = true;
                   faults->marksLeft = 2;
                   auto cb = gpuStartCommandRecording(frame.queue);
                   frame.parts(cb, { "shadows", "lighting", "fog" });
                   frame.submit(cb);
                   gpuWaitSemaphore(frame.semaphore, frame.submitted);
                   faults->cutShort = false;
                   faults->marksLeft = UINT32_MAX; });

        // Without memory for the marks there are none, and that is all.
        {
            Frame frame(gpuCreateDevice(deviceIndex));
            auto cb = gpuStartCommandRecording(frame.queue);
            messages.clear();
            faults->creations = 0;
            gpuBeginMarker(cb, "frame");
            frame.parts(cb, { "shadows", "lighting" });
            gpuEndMarker(cb);
            faults->creations = UINT32_MAX;
            check(said({ "MEMORY_READBACK", "no memory left" }) && frame.submit(cb) && messages.empty(), "no memory for the marks: said once, and the work is done");
            gpuWaitSemaphore(frame.semaphore, frame.submitted);
            auto next = gpuStartCommandRecording(frame.queue);
            frame.parts(next, { "fog" });
            const GpuMemoryStats stats = gpuMemoryStats(frame.device, MEMORY_READBACK);
            check(stats.blocks == 1 && stats.used == 0 && stats.peak == 0 && stats.allocations == 0, "  which don't count as used memory");
            frame.crash(next, 1);
            check(said({ "it was in \"fog\"" }), "  and there are marks again later");
            frame.destroy();
            gpuDestroyDevice(frame.device);
        }
        faults->bufferMarkers = false;
    }

    enum class Notices
    {
        Submit,
        Swapchain,
        Wait
    };

    // Everything fails from some frame on, as when the GPU hangs.
    void testLost(GpuDevice device, TestWindow& testWindow, GpuSurface surface, Notices first)
    {
        auto queue = gpuCreateQueue(device);
        Frames frames = { testWindow, queue, gpuCreateSwapchain(device, surface, 2, PRESENT_MODE_FIFO), gpuCreateSemaphore(device, 0) };
        frames.draw(5);
        faults->queueSubmit = faults->waitSemaphores = faults->createSwapchain = VK_ERROR_DEVICE_LOST;
        if (first == Notices::Swapchain)
        {
            faults->acquireNextImage = faults->queuePresent = VK_ERROR_DEVICE_LOST;
        }
        if (first == Notices::Wait)
        {
            check(gpuWaitSemaphore(frames.semaphore, frames.frame) == RESULT_FAILURE && messages.size() == 1, "gpuWaitSemaphore notices that the device is lost");
        }
        frames.draw(5);
        check(frames.submitted == RESULT_FAILURE && said({ "the device is lost" }),
              first == Notices::Submit ? "gpuSubmit notices that the device is lost" : first == Notices::Swapchain ? "the swapchain notices that the device is lost"
                                                                                                                   : "  which is said once, and gpuSubmit fails");
        check(gpuWaitSemaphore(frames.semaphore, frames.frame + 1) == RESULT_FAILURE && messages.empty(), "  waiting fails, and it isn't said again");
        faults->acquireNextImage = VK_ERROR_DEVICE_LOST;
        check(gpuSwapchainImage(frames.swapchain) == nullptr && gpuSwapchainImage(frames.swapchain) == nullptr && messages.empty(), "  there is no image");
        gpuPresent(frames.swapchain, frames.semaphore, frames.frame + 1);

        gpuDestroySwapchain(frames.swapchain);
        gpuDestroySemaphore(frames.semaphore);
        gpuDestroyQueue(queue);
        faults->queueSubmit = faults->waitSemaphores = faults->createSwapchain = faults->acquireNextImage = faults->queuePresent = VK_SUCCESS;
        check(messages.empty(), "  and everything can be destroyed");
    }
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);

    test::useLayer("VK_LAYER_NGAPI_faults_layer", NGAPI_TEST_LAYER_DIR);
    // The loader will find it loaded. It stays, and so do the faults, from one instance to the next.
    void* layer = dlopen(NGAPI_TEST_FAULTS_LAYER, RTLD_NOW);
    if (layer == nullptr)
    {
        std::cerr << "FAIL [errors]: no layer to make calls fail: " << dlerror() << "\n";
        return 1;
    }
    faults = reinterpret_cast<FaultsLayerFunction>(dlsym(layer, NGAPI_TEST_FAULTS_LAYER_FAULTS))();
    gpuSetMessageHook(onMessage);

    testInstanceAndDevice(args.device);

    gpuCreateInstance();
    test::beginValidationCapture();
    testLittleMemory(args.device);
    testSpares(args.device);
    testAvailable(args.device);
    testWhyLost(args.device, false);
    testWhichReports(args.device, !validationIsOlder());
    testHeapInUse(args.device);
    testParts(args.device, false);
    for (int part = 0; part < 4; part++)
    {
        testCutShort(args.device, part % 2 == 0, part < 2);
    }
    // On a device of its own, and only drawn between the tests: what they make fail isn't for this window.
    auto windowsDevice = gpuCreateDevice(args.device);
    if (!windowsDevice)
    {
        std::cerr << "FAIL [errors]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    auto testWindow = std::make_unique<TestWindow>(windowsDevice, "NoGraphicsAPI - errors test",
                                                   "It pretends that things go wrong, such as a GPU that crashes, to see what the library does then.\n"
                                                   "It should look like a black rectangle that is sometimes larger, or not there.");
    auto window = testWindow->open(350, 64);
    auto surface = ngapi::createSurface(window);
    for (int part = 0; part < 4; part++)
    {
        auto device = gpuCreateDevice(args.device);
        if (!device)
        {
            std::cerr << "FAIL [errors]: no suitable device at index " << args.device << "\n";
            return 1;
        }
        testWindow->show(part == 0 ? "Right now: pictures that can't be shown, and no memory left" : "Right now: a GPU that crashes, but not really");
        if (part == 0)
        {
            testPipelines(device);
            testCommandBuffers(device); // first: the device has no command buffers yet
            testObjects(device);
            testSwapchain(device, *testWindow, window, surface);
        }
        else
        {
            testLost(device, *testWindow, surface, part == 1 ? Notices::Submit : part == 2 ? Notices::Swapchain
                                                                                           : Notices::Wait);
        }
        gpuDestroyDevice(device);
    }
    ngapi::destroySurface(window, surface);
    ngapi::destroyWindow(window);
    testWindow.reset();
    gpuDestroyDevice(windowsDevice);
    test::endValidationCapture();
    gpuDestroyInstance();

    // VK_KHR_device_fault, without validation if that is too old for it.
    const std::string layers = std::getenv("VK_INSTANCE_LAYERS");
    const bool validates = !validationIsOlder();
    if (!validates)
    {
        setenv("VK_INSTANCE_LAYERS", "VK_LAYER_NGAPI_faults_layer", 1);
        setenv("NGAPI_VALIDATION", "0", 1);
    }
    gpuCreateInstance();
    if (validates)
    {
        test::beginValidationCapture();
    }
    testWhyLost(args.device, true);
    testWhichReports(args.device, true);
    testCutShort(args.device, false, true, true);
    testCutShort(args.device, false, false, true);
    test::endValidationCapture();
    gpuDestroyInstance();
    setenv("VK_INSTANCE_LAYERS", layers.c_str(), 1);
    setenv("NGAPI_VALIDATION", "1", 1);

    // With queues that lavapipe doesn't have.
    test::useLayer("VK_LAYER_NGAPI_queues_layer", NGAPI_TEST_LAYER_DIR);
    setenv("NGAPI_TEST_QUEUES", "gct1 ct4 t1", 1);
    gpuCreateInstance();
    test::beginValidationCapture();
    testParts(args.device, true);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [errors]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [errors]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [errors]\n";
    return 0;
}
