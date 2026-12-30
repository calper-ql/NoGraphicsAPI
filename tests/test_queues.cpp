// Headless checks of what orders work: the kinds of queues and waiting between them,
// gpuSignalAfter / gpuWaitBefore, gpuWriteTimestamp, and NGAPI_FULL_BARRIERS. On the device's own queues,
// and on those that other GPUs have, which queues_layer.cpp makes up.
#include "test_common.h"

#include "NoGraphicsAPI.h"
#include "Utilities.h"        // LinearAllocator, loadIR
#include "shaders/Commands.h" // CopyRectData
#include "shaders/HeapProbe.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef NGAPI_TEST_QUEUES_LAYER
#include "queues_layer.h"
#include <dlfcn.h>
#endif

namespace
{
    int failures = 0;

    // Also fails if validation reported anything since the last check.
    bool reported = false;
    void check(bool ok, const std::string& what)
    {
        const bool invalid = test::validationFailed() && !reported;
        reported = reported || invalid;
        ok = ok && !invalid;
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << (invalid ? " (validation messages)" : "") << std::endl;
        failures += ok ? 0 : 1;
    }

    // What a device has, and which of it the library should use.
    struct Setup
    {
        const char* name;
        const char* queues; // see queues_layer.cpp; null: the device's own
        uint32_t family[3]; // by QUEUE
        uint32_t index[3];
        bool sharedBuffers;
        bool sharedImages;
    };
    const Setup setups[] = {
        { "the device's own queues", nullptr },
        { "all kinds, as AMD on Windows", "gct1 ct4 t1", { 0, 1, 2 }, { 0, 0, 0 }, false, false },
        { "no copy queue, as AMD on Linux", "gct1 ct4", { 0, 1, 1 }, { 0, 0, 1 }, false, false },
        { "a video queue first, as NVIDIA", "gct16 tv1 t2 ct8", { 0, 3, 2 }, { 0, 0, 0 }, false, false },
        { "a single compute queue", "ct1 gct1", { 1, 0, 0 }, { 0, 0, 0 }, false, false },
        { "a copy queue but no compute queue", "gct1 t1", { 0, 0, 1 }, { 0, 0, 0 }, false, false },
        { "a copy queue that can't do parts of textures", "gct1 ct1 xt1", { 0, 1, 1 }, { 0, 0, 0 }, false, false },
        { "textures for one queue at a time, as older Intel", "gct1 ct1 t1 own", { 0, 1, 2 }, { 0, 0, 0 }, false, true },
        { "a driver that doesn't tell", "gct1 ct1 t1 old", { 0, 1, 2 }, { 0, 0, 0 }, true, true },
    };

    struct Context
    {
        GpuDevice device;
        GpuPipeline probe; // reads texel (0, 0) of a texture
        GpuQueue queue[3];
        GpuSemaphore semaphore[3];
        std::atomic<uint64_t> submitted[3] = {};

        explicit Context(GpuDevice device)
            : device(device)
        {
            auto ir = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/HeapProbe.spv");
            probe = gpuCreateComputePipeline(device, ByteSpan(ir.data(), ir.size()));
            for (int kind = QUEUE_GRAPHICS; kind <= QUEUE_TRANSFER; kind++)
            {
                queue[kind] = gpuCreateQueue(device, static_cast<QUEUE>(kind));
                semaphore[kind] = gpuCreateSemaphore(device, 0);
            }
        }

        ~Context()
        {
            for (int kind = QUEUE_GRAPHICS; kind <= QUEUE_TRANSFER; kind++)
            {
                wait(static_cast<QUEUE>(kind));
                gpuDestroySemaphore(semaphore[kind]);
                gpuDestroyQueue(queue[kind]);
            }
            gpuFreePipeline(probe);
        }

        GpuCommandBuffer start(QUEUE kind)
        {
            return gpuStartCommandRecording(queue[kind]);
        }

        // By one thread at a time for each kind.
        RESULT submit(QUEUE kind, GpuCommandBuffer cb)
        {
            const RESULT result = gpuSubmit(queue[kind], Span<GpuCommandBuffer>(&cb, 1), semaphore[kind], submitted[kind] + 1);
            submitted[kind] += result == RESULT_SUCCESS ? 1 : 0;
            return result;
        }

        // On the CPU, for all that was submitted to it.
        void wait(QUEUE kind)
        {
            gpuWaitSemaphore(semaphore[kind], submitted[kind]);
        }

        // On the GPU, likewise.
        RESULT waitFor(QUEUE waiting, QUEUE kind)
        {
            return gpuWaitSemaphore(queue[waiting], semaphore[kind], submitted[kind]);
        }
    };

    const char* const kindNames[] = { "graphics", "compute", "transfer" };

    struct Texel
    {
        GpuDevice device;
        void* memory;
        GpuTexture texture;
        GpuTextureDescriptor* heap; // with it in slot 0

        explicit Texel(GpuDevice device)
            : device(device)
        {
            const GpuTextureDesc desc = { .dimensions = { 1, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = static_cast<USAGE_FLAGS>(USAGE_SAMPLED | USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC) };
            const auto size = gpuTextureSizeAlign(device, desc);
            memory = gpuMalloc(device, size.size, size.align, MEMORY_GPU);
            texture = gpuCreateTexture(device, desc, memory);
            heap = static_cast<GpuTextureDescriptor*>(gpuMalloc(device, sizeof(GpuTextureDescriptor) * 16, MEMORY_DESCRIPTOR));
            heap[0] = gpuTextureViewDescriptor(texture, {});
        }

        ~Texel()
        {
            gpuDestroyTexture(texture);
            gpuFree(device, memory);
            gpuFree(device, heap);
        }

        void bind(GpuCommandBuffer cb) const
        {
            gpuSetActiveTextureHeapPtr(cb, gpuHostToDevicePointer(device, heap));
        }
    };

    template <typename T>
    struct Memory
    {
        GpuDevice device;
        T* cpu;
        T* gpu;

        Memory(GpuDevice device, size_t count, MEMORY memory = MEMORY_DEFAULT)
            : device(device), cpu(static_cast<T*>(gpuMalloc(device, sizeof(T) * count, memory))), gpu(static_cast<T*>(gpuHostToDevicePointer(device, cpu)))
        {
            std::memset(static_cast<void*>(cpu), 0, sizeof(T) * count);
        }
        ~Memory()
        {
            gpuFree(device, cpu);
        }
    };

    uint32_t color(uint32_t i)
    {
        return 0xff000000u | (i * 37 & 0xff) << 16 | (i * 11 & 0xff) << 8 | (i + 1);
    }

    bool isColor(const float4& texel, uint32_t expected)
    {
        const float channels[] = { texel.x, texel.y, texel.z, texel.w };
        for (uint32_t i = 0; i < 4; i++)
        {
            if (static_cast<uint32_t>(channels[i] * 255.0f + 0.5f) != (expected >> 8 * i & 0xff))
            {
                return false;
            }
        }
        return true;
    }

    // Each frame's texture is uploaded on one queue, read by a shader on the next, and
    // the result copied on the third, without the CPU ever waiting in between.
    void testFrames(GpuDevice device)
    {
        Context ctx(device);
        constexpr uint32_t FRAMES = 6;
        Memory<uint32_t> upload(device, FRAMES);
        Memory<HeapProbeData> data(device, FRAMES);
        Memory<float4> results(device, FRAMES);
        Memory<float4> readback(device, FRAMES, MEMORY_READBACK);
        std::vector<std::unique_ptr<Texel>> texels;
        bool ok = true;
        for (uint32_t i = 0; i < FRAMES; i++)
        {
            texels.push_back(std::make_unique<Texel>(device));
            upload.cpu[i] = color(i);
            data.cpu[i] = { results.gpu + i, 0 };

            auto cb = ctx.start(QUEUE_TRANSFER);
            gpuCopyToTexture(cb, upload.gpu + i, texels[i]->texture);
            ok = ok && ctx.submit(QUEUE_TRANSFER, cb) == RESULT_SUCCESS;

            ok = ok && ctx.waitFor(QUEUE_COMPUTE, QUEUE_TRANSFER) == RESULT_SUCCESS;
            cb = ctx.start(QUEUE_COMPUTE);
            texels[i]->bind(cb);
            gpuSetPipeline(cb, ctx.probe);
            gpuDispatch(cb, data.gpu + i, { 1, 1, 1 });
            ok = ok && ctx.submit(QUEUE_COMPUTE, cb) == RESULT_SUCCESS;

            ok = ok && ctx.waitFor(QUEUE_GRAPHICS, QUEUE_COMPUTE) == RESULT_SUCCESS;
            cb = ctx.start(QUEUE_GRAPHICS);
            gpuMemCpy(cb, readback.gpu + i, results.gpu + i, sizeof(float4));
            ok = ok && ctx.submit(QUEUE_GRAPHICS, cb) == RESULT_SUCCESS;
        }
        ctx.wait(QUEUE_GRAPHICS);
        for (uint32_t i = 0; i < FRAMES; i++)
        {
            ok = ok && isColor(readback.cpu[i], color(i));
        }
        check(ok, "uploads, shaders and copies, each on a queue that waits for the last");
    }

    // The order the queues are used in shouldn't matter to textures: also destroyed
    // unused, first used by any of them, and by all at once.
    void testThreads(GpuDevice device)
    {
        Context ctx(device);
        std::atomic<int> wrong = 0;
        std::vector<std::thread> threads;
        for (int k = QUEUE_GRAPHICS; k <= QUEUE_TRANSFER; k++)
        {
            threads.emplace_back([&, kind = static_cast<QUEUE>(k)]
                                 {
                                     Memory<uint32_t> upload(device, 1);
                                     Memory<uint32_t> readback(device, 1, MEMORY_READBACK);
                                     Memory<HeapProbeData> data(device, 1);
                                     Memory<float4> result(device, 1);
                                     data.cpu[0] = { result.gpu, 0 };
                                     for (uint32_t i = 0; i < 60; i++)
                                     {
                                         const uint32_t expected = color(i + 60 * kind);
                                         upload.cpu[0] = expected;
                                         Texel texel(device);
                                         if (i % 4 == 0)
                                         {
                                             continue;
                                         }
                                         auto cb = ctx.start(kind);
                                         gpuCopyToTexture(cb, upload.gpu, texel.texture);
                                         gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
                                         gpuCopyFromTexture(cb, readback.gpu, texel.texture);
                                         if (kind != QUEUE_TRANSFER)
                                         {
                                             gpuBarrier(cb, STAGE_TRANSFER, STAGE_COMPUTE, HAZARD_DESCRIPTORS);
                                             texel.bind(cb);
                                             gpuSetPipeline(cb, ctx.probe);
                                             gpuDispatch(cb, data.gpu, { 1, 1, 1 });
                                         }
                                         wrong += ctx.submit(kind, cb) == RESULT_SUCCESS ? 0 : 1;
                                         ctx.wait(kind);
                                         wrong += readback.cpu[0] == expected && (kind == QUEUE_TRANSFER || isColor(result.cpu[0], expected)) ? 0 : 1;
                                     } });
        }
        for (auto& thread : threads)
        {
            thread.join();
        }
        check(wrong == 0, "a thread for each queue, with textures of its own");
    }

#ifdef NGAPI_TEST_QUEUES_LAYER
    // Which queues are used, how things are shared, and what is waited for because of new
    // textures.
    void testChoices(GpuDevice device, const Setup& setup, QueuesLayerLog& log)
    {
        Context ctx(device);
        bool ok = true;
        for (int k = QUEUE_GRAPHICS; k <= QUEUE_TRANSFER; k++)
        {
            const QUEUE kind = static_cast<QUEUE>(k);
            ctx.submit(kind, ctx.start(kind));
            const auto& submission = log.submissions.back();
            ok = ok && submission.family == setup.family[k] && submission.index == setup.index[k] && submission.waits.empty();
        }
        check(ok, "the right queue for each kind");
        check(log.mostSignals == 1, "the library's own signal comes before the app's, in a batch of its own");

        const auto unused = std::make_unique<Texel>(device);
        ok = setup.sharedBuffers ? log.ownBuffers == 0 && log.sharedBuffers > 0 : log.sharedBuffers == 0 && log.ownBuffers > 0;
        ok = ok && (setup.sharedImages ? log.ownImages == 0 && log.sharedImages > 0 : log.sharedImages == 0 && log.ownImages > 0);
        check(ok, "memory and textures are only shared by queue families where they have to be");

        const auto same = [&](int a, int b)
        { return setup.family[a] == setup.family[b] && setup.index[a] == setup.index[b]; };
        Memory<uint32_t> memory(device, 3);
        const auto copyOn = [&](QUEUE kind, const Texel& texel)
        {
            auto cb = ctx.start(kind);
            gpuCopyFromTexture(cb, memory.gpu + kind, texel.texture);
            ctx.submit(kind, cb);
            return log.submissions.back();
        };
        const auto bindOn = [&](QUEUE kind, const Texel& texel)
        {
            auto cb = ctx.start(kind);
            texel.bind(cb);
            ctx.submit(kind, cb);
            return log.submissions.back();
        };

        if (!same(QUEUE_COMPUTE, QUEUE_GRAPHICS))
        {
            size_t before = log.submissions.size();
            const auto first = bindOn(QUEUE_COMPUTE, *unused);
            const auto& setUp = log.submissions[before];
            check(log.submissions.size() == before + 2 && setUp.family == setup.family[QUEUE_GRAPHICS] && setUp.commandBuffers == 1 && setUp.waits.empty() &&
                      first.waits.size() == 1 && first.waits[0].handle == setUp.signals[0].handle && first.waits[0].value == setUp.signals[0].value,
                  "shaders on another queue wait until the graphics queue has set up new textures");
            before = log.submissions.size();
            const auto second = bindOn(QUEUE_COMPUTE, *unused);
            check(log.submissions.size() == before + 1 && second.waits.empty(), "but only once");
        }
        if (!same(QUEUE_TRANSFER, QUEUE_GRAPHICS))
        {
            Texel copied(device);
            const size_t before = log.submissions.size();
            const auto upload = copyOn(QUEUE_TRANSFER, copied);
            check(log.submissions.size() == before + 1 && upload.commandBuffers == 2 && upload.waits.empty(), "copies on another queue set up their texture themselves, without waiting");
            for (QUEUE kind : { QUEUE_GRAPHICS, QUEUE_COMPUTE })
            {
                if (kind == QUEUE_GRAPHICS || !(same(QUEUE_COMPUTE, QUEUE_TRANSFER) || same(QUEUE_COMPUTE, QUEUE_GRAPHICS)))
                {
                    const auto other = copyOn(kind, copied);
                    check(other.waits.size() == 1 && other.waits[0].handle == upload.signals.front().handle,
                          std::string("and the ") + kindNames[kind] + " queue waits for that");
                }
            }
            for (int kind = QUEUE_GRAPHICS; kind <= QUEUE_TRANSFER; kind++)
            {
                ctx.wait(static_cast<QUEUE>(kind));
            }
        }
        for (int kind = QUEUE_GRAPHICS; kind <= QUEUE_TRANSFER; kind++)
        {
            ctx.wait(static_cast<QUEUE>(kind));
        }
    }
#endif

    void testSignals(GpuDevice device, QUEUE kind)
    {
        Context ctx(device);
        constexpr size_t N = 1 << 16;
        Memory<uint8_t> memory(device, 6 * N);
        uint8_t* const at[] = { memory.gpu, memory.gpu + N, memory.gpu + 2 * N, memory.gpu + 3 * N, memory.gpu + 4 * N, memory.gpu + 5 * N };
        void* const name = memory.gpu;
        const STAGE T = STAGE_TRANSFER;
        const auto reset = [&]
        {
            ctx.wait(kind);
            std::memset(memory.cpu, 0, 6 * N);
            std::memset(memory.cpu, 7, N);
            std::memset(memory.cpu + 5 * N, 9, N);
            return ctx.start(kind);
        };
        const auto holds = [&](uint8_t first, uint8_t last)
        {
            ctx.wait(kind);
            return memory.cpu[4 * N] == first && memory.cpu[5 * N - 1] == last;
        };

        auto cb = reset();
        gpuMemCpy(cb, at[1], at[0], N);
        gpuSignalAfter(cb, T, name, 1, SIGNAL_ATOMIC_MAX);
        gpuMemCpy(cb, at[3], at[2], N);
        gpuWaitBefore(cb, T, name, 1, OP_GREATER_EQUAL);
        gpuMemCpy(cb, at[4], at[1], N);
        ctx.submit(kind, cb);
        bool ok = holds(7, 7);

        // Several that are waited for at once, a bit each: also the one before the
        // last, which is of another stage where there is one.
        cb = reset();
        gpuMemCpy(cb, at[1], at[0], N);
        gpuSignalAfter(cb, T, name, 1, SIGNAL_ATOMIC_OR);
        gpuMemCpy(cb, at[3], at[5], N);
        gpuSignalAfter(cb, T, name, 2, SIGNAL_ATOMIC_OR);
        gpuSignalAfter(cb, kind == QUEUE_TRANSFER ? T : STAGE_COMPUTE, name, 4, SIGNAL_ATOMIC_OR);
        gpuWaitBefore(cb, T, name, 7, OP_EQUAL, HAZARD_NONE, 7);
        gpuMemCpy(cb, at[4], at[1], N / 2);
        gpuMemCpy(cb, at[4] + N / 2, at[3], N / 2);
        ctx.submit(kind, cb);
        ok = ok && holds(7, 9);

        // From an earlier command buffer.
        cb = reset();
        gpuMemCpy(cb, at[1], at[0], N);
        gpuSignalAfter(cb, T, name, 1, SIGNAL_ATOMIC_SET);
        ctx.submit(kind, cb);
        cb = ctx.start(kind);
        gpuWaitBefore(cb, T, name, 1, OP_EQUAL);
        gpuMemCpy(cb, at[4], at[1], N);
        ctx.submit(kind, cb);
        ok = ok && holds(7, 7);
        check(ok, std::string("signals and waits on a ") + kindNames[kind] + " queue");

        // Every stage the queue has, with every hazard.
        std::vector<STAGE> stages = { STAGE_TRANSFER };
        if (kind != QUEUE_TRANSFER)
        {
            stages.insert(stages.end(), { STAGE_COMPUTE, STAGE_ACCELERATION_STRUCTURE_BUILD });
        }
        if (kind == QUEUE_GRAPHICS)
        {
            stages.insert(stages.end(), { STAGE_RASTER_COLOR_OUT, STAGE_PIXEL_SHADER, STAGE_VERTEX_SHADER, STAGE_TASK_SHADER, STAGE_MESH_SHADER });
        }
        cb = ctx.start(kind);
        uint64_t value = 0;
        for (STAGE before : stages)
        {
            for (STAGE after : stages)
            {
                for (int hazards = 0; hazards < 16; hazards++)
                {
                    gpuBarrier(cb, before, after, static_cast<HAZARD_FLAGS>(hazards));
                    gpuSignalAfter(cb, before, name, ++value, SIGNAL_ATOMIC_MAX);
                    gpuWaitBefore(cb, after, name, value, OP_GREATER_EQUAL, static_cast<HAZARD_FLAGS>(hazards));
                }
            }
        }
        ok = ctx.submit(kind, cb) == RESULT_SUCCESS;
        ctx.wait(kind);
        check(ok, "    and between all of its stages");
    }

    void testTimestamps(GpuDevice device, QUEUE kind, uint32_t deviceIndex)
    {
        Context ctx(device);
        constexpr uint32_t COUNT = 200; // more than the library makes at once
        constexpr size_t N = 1 << 20;
        Memory<uint64_t> times(device, COUNT, MEMORY_READBACK);
        Memory<uint8_t> memory(device, 2 * N);
        bool ok = true;
        for (int again = 0; again < 2; again++) // with what the first command buffer used
        {
            std::fill_n(times.cpu, COUNT, 0);
            const auto start = std::chrono::steady_clock::now();
            auto cb = ctx.start(kind);
            for (uint32_t i = 0; i < COUNT; i++)
            {
                if (i == COUNT - 1)
                {
                    gpuMemCpy(cb, memory.gpu + N, memory.gpu, N);
                }
                gpuWriteTimestamp(cb, times.gpu + i);
            }
            ok = ok && ctx.submit(kind, cb) == RESULT_SUCCESS;
            ctx.wait(kind);
            const double elapsed = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
            const double period = gpuDeviceDesc(deviceIndex).timestampPeriod;
            ok = ok && times.cpu[0] != 0 && std::is_sorted(times.cpu, times.cpu + COUNT) && times.cpu[COUNT - 1] > times.cpu[COUNT - 2] &&
                 period > 0.0 && static_cast<double>(times.cpu[COUNT - 1] - times.cpu[0]) * period < elapsed;
        }
        check(ok, std::string("timestamps on a ") + kindNames[kind] + " queue");
    }

    // An acceleration structure of a single triangle.
    struct Blas
    {
        GpuDevice device;
        Memory<float3> vertices;
        void* memory;
        void* scratch;
        GpuAccelerationStructure blas;

        explicit Blas(GpuDevice device)
            : device(device), vertices(device, 3)
        {
            vertices.cpu[1] = { 1, 0, 0 };
            vertices.cpu[2] = { 0, 1, 0 };
            GpuAccelerationStructureTrianglesDesc triangles = { .vertexDataGpu = vertices.gpu, .vertexCount = 3, .vertexStride = sizeof(float3), .vertexFormat = FORMAT_RGB32_FLOAT };
            GpuAccelerationStructureBuildRange range = { .primitiveCount = 1 };
            const GpuAccelerationStructureDesc desc = {
                .type = TYPE_BOTTOM_LEVEL,
                .blasDesc = { .type = GEOMETRY_TYPE_TRIANGLES, .triangles = Span<GpuAccelerationStructureTrianglesDesc>(&triangles, 1) },
                .buildRanges = Span<GpuAccelerationStructureBuildRange>(&range, 1)
            };
            const auto sizes = gpuAccelerationStructureSizes(device, desc);
            memory = gpuMalloc(device, sizes.size, MEMORY_GPU);
            scratch = gpuMalloc(device, sizes.buildScratchSize, MEMORY_GPU);
            blas = gpuCreateAccelerationStructure(device, desc, memory, sizes.size);
        }

        ~Blas()
        {
            gpuDestroyAccelerationStructure(blas);
            gpuFree(device, scratch);
            gpuFree(device, memory);
        }

        void build(GpuCommandBuffer cb)
        {
            gpuBuildAccelerationStructures(cb, Span<GpuAccelerationStructure>(&blas, 1), scratch, MODE_BUILD);
        }
    };

    void testAccelerationStructure(GpuDevice device)
    {
        Context ctx(device);
        Blas structure(device);
        auto cb = ctx.start(QUEUE_COMPUTE);
        structure.build(cb);
        gpuBarrier(cb, STAGE_ACCELERATION_STRUCTURE_BUILD, STAGE_COMPUTE, HAZARD_ACCELERATION_STRUCTURE);
        const bool ok = ctx.submit(QUEUE_COMPUTE, cb) == RESULT_SUCCESS;
        ctx.wait(QUEUE_COMPUTE);
        check(ok, "an acceleration structure built on a compute queue");
    }

#ifdef NGAPI_TEST_QUEUES_LAYER
    // With NGAPI_FULL_BARRIERS=1, work that needs barriers and has none gives the right results.
    void testNoBarriers(Context& ctx, QUEUE kind)
    {
        constexpr uint32_t COUNT = 200;
        GpuDevice device = ctx.device;
        Memory<RectData> steps(device, COUNT + 1);
        Memory<CopyRectData> copies(device, COUNT);
        Memory<HeapProbeData> probe(device, 1);
        Memory<float4> result(device, 1);
        Memory<uint32_t> readback(device, 1, MEMORY_READBACK);
        Texel first(device);
        Texel second(device);
        auto ir = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/Commands.spv");
        GpuPipeline copyRect = gpuCreateComputePipeline(device, ByteSpan(ir), "copyRect");
        const uint32_t expected = color(5);
        std::memcpy(&steps.cpu[0], &expected, sizeof(expected));
        probe.cpu[0] = { result.gpu, 0 };

        // Each step copies what the last one did, with a shader and without in turn.
        auto cb = ctx.start(kind);
        for (uint32_t i = 0; i < COUNT; i++)
        {
            if (kind == QUEUE_TRANSFER || i % 2 == 0)
            {
                gpuMemCpy(cb, steps.gpu + i + 1, steps.gpu + i, sizeof(RectData));
                continue;
            }
            copies.cpu[i] = { steps.gpu + i, steps.gpu + i + 1 };
            gpuSetPipeline(cb, copyRect);
            gpuDispatch(cb, copies.gpu + i, { 1, 1, 1 });
        }
        gpuCopyToTexture(cb, steps.gpu + COUNT, first.texture);
        if (kind == QUEUE_GRAPHICS)
        {
            gpuBlitTexture(cb, second.texture, first.texture);
        }
        const Texel& last = kind == QUEUE_GRAPHICS ? second : first;
        gpuCopyFromTexture(cb, readback.gpu, last.texture);
        if (kind != QUEUE_TRANSFER)
        {
            last.bind(cb);
            gpuSetPipeline(cb, ctx.probe);
            gpuDispatch(cb, probe.gpu, { 1, 1, 1 });
        }
        const bool ok = ctx.submit(kind, cb) == RESULT_SUCCESS;
        ctx.wait(kind);
        check(ok && readback.cpu[0] == expected && (kind == QUEUE_TRANSFER || isColor(result.cpu[0], expected)),
              std::string("on a ") + kindNames[kind] + " queue, work without the barriers it needs");
        gpuFreePipeline(copyRect);
    }

    // Each command that uses memory, with memory of its own.
    void recordAll(Context& ctx, QUEUE kind)
    {
        Memory<uint32_t> memory(ctx.device, 8);
        Memory<uint3> threads(ctx.device, 1); // none
        Memory<HeapProbeData> probe(ctx.device, 1);
        Memory<float4> results(ctx.device, 1);
        std::vector<std::unique_ptr<Texel>> texels;
        for (int i = 0; i < 5; i++)
        {
            texels.push_back(std::make_unique<Texel>(ctx.device));
        }
        GpuTextureDesc desc = { .dimensions = { 1, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_COLOR_ATTACHMENT };
        const auto size = gpuTextureSizeAlign(ctx.device, desc);
        void* targetMemory = gpuMalloc(ctx.device, size.size, size.align, MEMORY_GPU);
        auto target = gpuCreateTexture(ctx.device, desc, targetMemory);
        Blas structure(ctx.device);
        probe.cpu[0] = { results.gpu, 0 };

        auto cb = ctx.start(kind);
        gpuMemCpy(cb, memory.gpu, memory.gpu + 1, 4);
        gpuCopyToTexture(cb, memory.gpu + 2, texels[0]->texture);
        gpuCopyFromTexture(cb, memory.gpu + 3, texels[1]->texture);
        if (kind != QUEUE_TRANSFER)
        {
            texels[2]->bind(cb);
            gpuSetPipeline(cb, ctx.probe);
            gpuDispatch(cb, probe.gpu, { 1, 1, 1 });
            gpuDispatchIndirect(cb, probe.gpu, threads.gpu);
            structure.build(cb);
        }
        if (kind == QUEUE_GRAPHICS)
        {
            gpuBlitTexture(cb, texels[3]->texture, texels[4]->texture);
            GpuRenderPassDesc pass;
            pass.color[0] = { .texture = target };
            gpuBeginRenderPass(cb, pass);
            gpuEndRenderPass(cb);
        }
        ctx.submit(kind, cb);
        ctx.wait(kind);
        gpuDestroyTexture(target);
        gpuFree(ctx.device, targetMemory);
    }

    // Also counts the commands that wait for all before them, if the layer is there to see them.
    void testFullBarriers(uint32_t deviceIndex, const QueuesLayerLog* log)
    {
        static uint32_t said;
        for (const char* value : { "0", "1" })
        {
            const bool on = *value == '1';
            setenv("NGAPI_FULL_BARRIERS", value, 1);
            said = 0;
            gpuSetMessageHook([](const char* message)
                              { said += test::saysFullBarriers(message) ? 1 : 100; });
            auto device = gpuCreateDevice(deviceIndex);
            gpuSetMessageHook(nullptr);
            unsetenv("NGAPI_FULL_BARRIERS");
            check(said == (on ? 1 : 0), "NGAPI_FULL_BARRIERS=" + std::string(value) + (on ? ": a message says that it is on" : ": no message"));
            {
                Context ctx(device);
                for (QUEUE kind : { QUEUE_GRAPHICS, QUEUE_COMPUTE, QUEUE_TRANSFER })
                {
                    if (log != nullptr)
                    {
                        const uint32_t least = kind == QUEUE_TRANSFER ? 3 : kind == QUEUE_COMPUTE ? 6
                                                                                                  : 8;
                        const uint32_t commandsBefore = log->commands;
                        const uint32_t waitedBefore = log->waitForAll;
                        recordAll(ctx, kind);
                        const uint32_t commands = log->commands - commandsBefore;
                        check(commands >= least && log->waitForAll - waitedBefore == (on ? commands : 0),
                              "NGAPI_FULL_BARRIERS=" + std::string(value) + ": " + (on ? "every" : "no") + " command on a " + kindNames[kind] + " queue waits for all before it");
                    }
                    if (on)
                    {
                        testNoBarriers(ctx, kind);
                    }
                }
            }
            gpuDestroyDevice(device);
        }
    }
#endif

    // What the library says no to, on every device: also where the queue could do it, as
    // it is the graphics queue for want of another.
    void testRefused(GpuDevice device)
    {
        Context ctx(device);
        std::cout << "  (the next messages are what is checked)" << std::endl;

        bool ok = gpuWaitSemaphore(ctx.queue[QUEUE_COMPUTE], ctx.semaphore[QUEUE_GRAPHICS], 1) == RESULT_FAILURE;
        ok = ok && ctx.submit(QUEUE_COMPUTE, ctx.start(QUEUE_COMPUTE)) == RESULT_SUCCESS; // which would never run otherwise
        ctx.wait(QUEUE_COMPUTE);
        check(ok, "waiting for what nothing submitted gets to");

        auto semaphore = gpuCreateSemaphore(device, 5);
        ok = gpuWaitSemaphore(ctx.queue[QUEUE_COMPUTE], semaphore, 5) == RESULT_SUCCESS;
        gpuDestroySemaphore(semaphore);
        ok = ok && ctx.submit(QUEUE_COMPUTE, ctx.start(QUEUE_COMPUTE)) == RESULT_SUCCESS;
        ctx.wait(QUEUE_COMPUTE);
        check(ok, "but not a semaphore's first value, nor destroying it before anything waits");

        ok = ctx.submit(QUEUE_GRAPHICS, ctx.start(QUEUE_COMPUTE)) == RESULT_FAILURE && ctx.submit(QUEUE_TRANSFER, ctx.start(QUEUE_GRAPHICS)) == RESULT_FAILURE;
        check(ok, "command buffers for another kind of queue");

        const GpuTextureDesc desc = { .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = static_cast<USAGE_FLAGS>(USAGE_COLOR_ATTACHMENT | USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC) };
        const GpuTextureDesc depthDesc = { .dimensions = { 4, 4 }, .format = FORMAT_D32_FLOAT, .usage = static_cast<USAGE_FLAGS>(USAGE_DEPTH_STENCIL_ATTACHMENT | USAGE_TRANSFER_SRC) };
        void* memory = gpuMalloc(device, gpuTextureSizeAlign(device, desc).size, gpuTextureSizeAlign(device, desc).align, MEMORY_GPU);
        void* depthMemory = gpuMalloc(device, gpuTextureSizeAlign(device, depthDesc).size, gpuTextureSizeAlign(device, depthDesc).align, MEMORY_GPU);
        auto texture = gpuCreateTexture(device, desc, memory);
        auto depth = gpuCreateTexture(device, depthDesc, depthMemory);
        Memory<uint32_t> data(device, 64);
        for (QUEUE kind : { QUEUE_COMPUTE, QUEUE_TRANSFER })
        {
            auto cb = ctx.start(kind);
            GpuRenderPassDesc pass;
            pass.color[0] = { .texture = texture };
            gpuBeginRenderPass(cb, pass);
            gpuSetViewport(cb, {});
            gpuSetScissor(cb, {});
            gpuSetDepthStencilState(cb, {});
            gpuDrawIndexedInstanced(cb, nullptr, nullptr, data.gpu, 3, 1);
            gpuEndRenderPass(cb);
            gpuBlitTexture(cb, texture, texture);
            gpuCopyFromTexture(cb, data.gpu, depth);
            gpuBarrier(cb, STAGE_TRANSFER, STAGE_PIXEL_SHADER); // still a barrier, after everything
            gpuSignalAfter(cb, STAGE_RASTER_COLOR_OUT, data.gpu, 1, SIGNAL_ATOMIC_MAX);
            gpuWaitBefore(cb, STAGE_VERTEX_SHADER, data.gpu, 1, OP_GREATER_EQUAL);
            if (kind == QUEUE_TRANSFER)
            {
                gpuSetPipeline(cb, ctx.probe);
                gpuSetActiveTextureHeapPtr(cb, data.gpu);
                gpuDispatch(cb, data.gpu, { 1, 1, 1 });
                gpuDispatchIndirect(cb, data.gpu, data.gpu);
                gpuWriteTimestamp(cb, data.gpu);
            }
            gpuBeginMarker(cb, "a marker"); // harmless on any queue
            gpuInsertMarker(cb, "another");
            gpuEndMarker(cb);
            ok = ctx.submit(kind, cb) == RESULT_SUCCESS;
            ctx.wait(kind);
            ok = ok && std::all_of(data.cpu, data.cpu + 64, [](uint32_t value)
                                   { return value == 0; });
            check(ok, std::string("what a ") + kindNames[kind] + " queue can't do");
        }

        auto cb = ctx.start(QUEUE_GRAPHICS);
        GpuRenderPassDesc pass;
        pass.color[0] = { .texture = texture };
        gpuBeginRenderPass(cb, pass);
        gpuWriteTimestamp(cb, data.gpu);
        gpuEndRenderPass(cb);
        ok = ctx.submit(QUEUE_GRAPHICS, cb) == RESULT_SUCCESS;
        ctx.wait(QUEUE_GRAPHICS);
        check(ok && data.cpu[0] == 0 && data.cpu[1] == 0, "timestamps inside a render pass");

        gpuDestroyTexture(texture);
        gpuDestroyTexture(depth);
        gpuFree(device, memory);
        gpuFree(device, depthMemory);
    }

    bool run(const Setup& setup, uint32_t deviceIndex)
    {
        std::cout << setup.name << std::endl;
#ifdef NGAPI_TEST_QUEUES_LAYER
        if (setup.queues != nullptr)
        {
            test::useLayer("VK_LAYER_NGAPI_queues_layer", NGAPI_TEST_LAYER_DIR);
            setenv("NGAPI_TEST_QUEUES", setup.queues, 1);
        }
#endif
        gpuCreateInstance();
        test::beginValidationCapture();
        reported = false;
        auto device = gpuCreateDevice(deviceIndex);
        if (!device)
        {
            std::cerr << "FAIL [queues]: no suitable device at index " << deviceIndex << "\n";
            return false;
        }
#ifdef NGAPI_TEST_QUEUES_LAYER
        QueuesLayerLog* log = nullptr;
        void* layer = nullptr;
        if (setup.queues != nullptr)
        {
            layer = dlopen(NGAPI_TEST_QUEUES_LAYER, RTLD_NOW | RTLD_NOLOAD);
            log = layer != nullptr ? reinterpret_cast<QueuesLayerLogFunction>(dlsym(layer, NGAPI_TEST_QUEUES_LAYER_LOG))() : nullptr;
            check(log != nullptr, "the layer that makes them up is there");
            if (log != nullptr)
            {
                testChoices(device, setup, *log);
            }
        }
#endif
        testFrames(device);
        testThreads(device);
        for (QUEUE kind : { QUEUE_GRAPHICS, QUEUE_COMPUTE, QUEUE_TRANSFER })
        {
            testSignals(device, kind);
        }
        testTimestamps(device, QUEUE_GRAPHICS, deviceIndex);
        testTimestamps(device, QUEUE_COMPUTE, deviceIndex);
        testAccelerationStructure(device);
        testRefused(device);
#ifdef NGAPI_TEST_QUEUES_LAYER
        if (log != nullptr)
        {
            check(log->stuck == 0 && log->staleEvents == 0, "nothing waited for what was never submitted, or for an event that was still set");
        }
#endif
        gpuDestroyDevice(device);
#ifdef NGAPI_TEST_QUEUES_LAYER
        testFullBarriers(deviceIndex, log);
#endif
        test::endValidationCapture();
#ifdef NGAPI_TEST_QUEUES_LAYER
        if (layer != nullptr)
        {
            dlclose(layer);
        }
#endif
        gpuDestroyInstance();
        check(true, "nothing left behind");
        return true;
    }
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);
#ifdef _WIN32
    _putenv_s("NGAPI_MARKERS", "1");
#else
    setenv("NGAPI_MARKERS", "1", 1); // so that these do something
#endif
    for (const Setup& setup : setups)
    {
#ifndef NGAPI_TEST_QUEUES_LAYER
        if (setup.queues != nullptr)
        {
            continue;
        }
#endif
        if (!run(setup, args.device))
        {
            return 1;
        }
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [queues]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [queues]\n";
    return 0;
}
