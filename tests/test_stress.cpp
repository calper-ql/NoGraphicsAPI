// What a game does, all at once and for as long as asked: textures come and go while other threads
// record what is drawn with them, a simulation runs on the compute queue, pipelines are replaced and
// the picture changes its size. Every pixel is checked, and every number of the simulation.
//
//   test_stress                     5 seconds, without a window
//     --seconds N, --frames N       how long
//     --seed N                      other sizes, textures and orders
//     --window                      show it, in a window that says what it is. Closing that ends the
//                                   test, with exit code 130 if nothing had failed.
//     --queues "gct1 ct4 t1"        with these queues instead of the device's (see queues_layer.cpp)
//     --without PART                streaming, threads, compute, pipelines or resizing: to find out
//                                   which one a failure needs. More than once for more of them.
//     --device N
//
// On lavapipe the process grows by 20 MB or so a second: for each different size of a texture, it
// keeps a table of 128 KB with the functions that sample it, until the device is destroyed. The
// validation layer makes it grow too, by 1 MB or so a second on a GPU. To measure without it, set
// NGAPI_TEST_ALLOW_NO_VALIDATION=1 and VK_LOADER_LAYERS_DISABLE=VK_LAYER_KHRONOS_validation.
#include "test_common.h"
#include "test_window.h"

#include "Utilities.h" // loadIR
#include "queues_layer.h"
#include "shaders/Commands.h"
#include "shaders/Stress.h"
#include "window.h"

#ifdef NGAPI_TEST_QUEUES_LAYER
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    constexpr uint64_t FRAMES_IN_FLIGHT = 3;
    constexpr uint32_t WORKERS = 4;
    constexpr uint32_t LOADERS = 2;
    constexpr uint32_t STEPS = 4;      // of the simulation that are kept
    constexpr uint32_t TEXTURES = 250; // at most, at once
    constexpr uint32_t HEAP_SIZE = 1024;
    constexpr uint64_t TIMEOUT = 30'000'000'000; // nanoseconds: nothing here takes that long

    using Random = std::mt19937;
    uint32_t pick(Random& random, uint32_t count) // 0 to count - 1
    {
        return static_cast<uint32_t>(random() % count);
    }

    // ---- Options and failures ------------------------------------------------

    uint32_t seed = 1;
    std::set<std::string> without;
    bool has(const char* part)
    {
        return !without.contains(part);
    }

    std::atomic<uint64_t> currentFrame = 0;
    std::atomic<bool> stop = false;
    bool closed = false; // by the user, before the time was up
    std::atomic<int> failures = 0;

    // From any thread. The test then ends, and says no more after a few of them.
    void fail(const std::string& what)
    {
        if (failures++ < 8)
        {
            std::cerr << "FAIL [stress]: seed " + std::to_string(seed) + ", frame " + std::to_string(currentFrame) + ": " + what + "\n";
        }
        stop = true;
    }

    void onMessage(const char* message)
    {
        if (test::saysFullBarriers(message))
        {
            return;
        }
        fail(std::string("the library says: ") + message);
    }

    // There is no way on when the GPU hangs: everything that is destroyed would wait for it.
    void waitFor(GpuSemaphore semaphore, uint64_t value, const char* what)
    {
        if (gpuWaitSemaphore(semaphore, value, TIMEOUT) != RESULT_SUCCESS)
        {
            fail(std::string(what) + " " + std::to_string(value) + " didn't finish");
            std::_Exit(1);
        }
    }

    // ---- How long the library's calls take -----------------------------------

    struct Calls
    {
        uint64_t count = 0;
        double total = 0; // milliseconds
        double slowest = 0;
    };
    std::mutex callsMutex;
    std::map<std::string, Calls> calls;
    thread_local std::vector<std::chrono::steady_clock::time_point> started;

    void onBegin(const char*)
    {
        started.push_back(std::chrono::steady_clock::now());
    }

    void onEnd(const char* name)
    {
        const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started.back()).count();
        started.pop_back();
        std::lock_guard lock(callsMutex);
        Calls& those = calls[name];
        those.count++;
        those.total += milliseconds;
        those.slowest = std::max(those.slowest, milliseconds);
    }

    // std::barrier, but made of what ThreadSanitizer can see into on macOS too. There, this one also found
    // a mistake that std::barrier's timing hid: see gpuSubmit in NoGraphicsAPI_Metal.mm.
    class Barrier
    {
    public:
        explicit Barrier(uint32_t threads)
            : threads(threads), missing(threads)
        {
        }

        void arrive_and_wait()
        {
            std::unique_lock lock(mutex);
            if (--missing == 0)
            {
                missing = threads;
                round++;
                all.notify_all();
                return;
            }
            all.wait(lock, [this, now = round]
                     { return round != now; });
        }

    private:
        std::mutex mutex;
        std::condition_variable all;
        const uint32_t threads;
        uint32_t missing;
        uint64_t round = 0;
    };

    // ---- What all threads use ------------------------------------------------

    GpuDevice device = nullptr;
    std::vector<uint8_t> stressIR;
    std::vector<uint8_t> vertexIR;
    std::vector<uint8_t> pixelIR;

    template <typename T>
    T* toGpu(T* ptr)
    {
        return static_cast<T*>(gpuHostToDevicePointer(device, ptr));
    }

    RESULT submit(GpuQueue queue, GpuCommandBuffer commandBuffer, GpuSemaphore semaphore, uint64_t value)
    {
        return gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, value);
    }

    // One heap for everything. An entry is only written again once the GPU is done with it.
    struct Heap
    {
        GpuTextureDescriptor* entries = nullptr;
        std::mutex mutex;
        std::vector<uint32_t> unused;

        uint32_t take()
        {
            std::lock_guard lock(mutex);
            const uint32_t index = unused.back();
            unused.pop_back();
            return index;
        }

        void giveBack(uint32_t index)
        {
            std::lock_guard lock(mutex);
            unused.push_back(index);
        }
    } heap;

    GpuPipeline createTilePipeline()
    {
        ColorTarget target = { .format = FORMAT_RGBA8_UNORM };
        return gpuCreateGraphicsPipeline(device, vertexIR, pixelIR, { .depthFormat = FORMAT_D32_FLOAT, .colorTargets = Span<ColorTarget>(&target, 1) });
    }

    // ---- Streaming -----------------------------------------------------------

    struct Streamed
    {
        GpuTexture texture = nullptr;
        void* memory = nullptr;
        uint32_t id = 0;
        uint32_t slot = 0; // in the heap
        uint32_t use = 0;
        GpuTextureDesc desc = {};
        uint32_t layers = 1;
        uint32_t loader = 0;
        uint64_t loadedAt = 0; // its loader's semaphore
    };

    std::atomic<uint32_t> nextId = 1;
    std::atomic<uint32_t> alive = 0;
    std::atomic<uint64_t> uploaded = 0; // bytes
    std::array<GpuSemaphore, LOADERS> loaderSemaphores;
    std::mutex loadedMutex;
    std::vector<Streamed> loaded; // not seen by the main thread yet
    GpuPipeline newPipeline = nullptr;

    void destroy(const Streamed& streamed)
    {
        gpuDestroyTexture(streamed.texture);
        gpuFree(device, streamed.memory);
        heap.giveBack(streamed.slot);
        alive--;
    }

    Streamed createTexture(Random& random)
    {
        const auto size = [&](uint32_t most)
        { return 1 + pick(random, most); };
        Streamed streamed;
        GpuTextureDesc& desc = streamed.desc;
        desc = { .dimensions = { size(300), size(300), 1 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_SAMPLED | USAGE_TRANSFER_DST };
        streamed.use = STRESS_2D;
        switch (pick(random, 10))
        {
        case 0:
            desc.type = TEXTURE_1D;
            desc.dimensions = { size(1024), 1, 1 };
            streamed.use = STRESS_1D;
            break;
        case 1:
            desc.type = TEXTURE_3D;
            desc.dimensions = { size(40), size(40), size(40) };
            streamed.use = STRESS_3D;
            break;
        case 2:
            desc.type = TEXTURE_1D_ARRAY;
            desc.dimensions = { size(500), 1, 1 };
            desc.layerCount = streamed.layers = size(6);
            streamed.use = STRESS_1D_ARRAY;
            break;
        case 3:
            desc.type = TEXTURE_2D_ARRAY;
            desc.dimensions = { size(100), size(100), 1 };
            desc.layerCount = streamed.layers = size(6);
            streamed.use = STRESS_2D_ARRAY;
            break;
        case 4:
            desc.type = TEXTURE_CUBE;
            desc.dimensions.x = desc.dimensions.y = size(100);
            streamed.layers = 6;
            streamed.use = STRESS_2D_ARRAY;
            break;
        case 5:
            desc.dimensions = pick(random, 8) == 0 ? uint3{ 1024, 1024, 1 } : desc.dimensions;
            break;
        }
        desc.mipCount = pick(random, 4) != 0 ? gpuMipCount(desc.dimensions) : 1;

        streamed.id = nextId++;
        const std::string name = "streamed texture " + std::to_string(streamed.id);
        const GpuTextureSizeAlign needs = gpuTextureSizeAlign(device, desc);
        streamed.memory = gpuMalloc(device, needs.size, needs.align, MEMORY_GPU, name.c_str());
        streamed.texture = gpuCreateTexture(device, desc, streamed.memory);
        streamed.slot = heap.take();
        switch (streamed.use)
        {
        case STRESS_1D:
            gpuSetHeapTexture<Tex1D>(heap.entries, streamed.slot, streamed.texture);
            break;
        case STRESS_2D:
            gpuSetHeapTexture<Tex2D>(heap.entries, streamed.slot, streamed.texture);
            break;
        case STRESS_3D:
            gpuSetHeapTexture<Tex3D>(heap.entries, streamed.slot, streamed.texture);
            break;
        case STRESS_1D_ARRAY:
            gpuSetHeapTexture<Tex1DArray>(heap.entries, streamed.slot, streamed.texture);
            break;
        case STRESS_2D_ARRAY:
            gpuSetHeapTexture<Tex2DArray>(heap.entries, streamed.slot, streamed.texture);
            break;
        }
        return streamed;
    }

    // Records the upload of all mips, some in two halves. Returns the memory they come from.
    void* upload(GpuCommandBuffer commandBuffer, const Streamed& streamed, Random& random)
    {
        const GpuTextureDesc& desc = streamed.desc;
        size_t bytes = 0;
        for (uint32_t mip = 0; mip < desc.mipCount; mip++)
        {
            bytes += gpuTextureDataSize(desc, { .mip = static_cast<uint8_t>(mip) });
        }
        auto* staging = static_cast<uint32_t*>(gpuMalloc(device, bytes, MEMORY_DEFAULT, "staging"));
        uint32_t* texel = staging;
        for (uint32_t mip = 0; mip < desc.mipCount; mip++)
        {
            const uint3 size = gpuMipDimensions(desc.dimensions, mip);
            uint32_t* const from = texel;
            for (uint32_t slice = 0; slice < std::max(size.z, streamed.layers); slice++)
            {
                for (uint32_t y = 0; y < size.y; y++)
                {
                    for (uint32_t x = 0; x < size.x; x++)
                    {
                        *texel++ = stressTexel(streamed.id, mip, slice, x, y);
                    }
                }
            }

            const uint8_t level = static_cast<uint8_t>(mip);
            if (size.y > 1 && pick(random, 4) == 0)
            {
                const uint32_t half = 1 + pick(random, size.y - 1);
                const GpuTextureLayout layout = { .rowPitch = size.x * 4, .slicePitch = size.x * size.y * 4 };
                gpuCopyToTexture(commandBuffer, toGpu(from), streamed.texture, { .mip = level, .size = { 0, half, 0 } }, layout);
                gpuCopyToTexture(commandBuffer, toGpu(from + size.x * half), streamed.texture, { .mip = level, .offset = { 0, half, 0 } }, layout);
            }
            else
            {
                gpuCopyToTexture(commandBuffer, toGpu(from), streamed.texture, { .mip = level });
            }
        }
        uploaded += bytes;
        return staging;
    }

    // A thread that loads textures as long as there are too few, and pipelines now and then.
    void load(uint32_t loader)
    {
        Random random(seed * 100 + loader);
        const GpuQueue queue = gpuCreateQueue(device, QUEUE_TRANSFER);
        const GpuSemaphore semaphore = loaderSemaphores[loader];
        std::deque<std::pair<uint64_t, std::vector<void*>>> uploads; // with the staging memory of each
        const auto finishOldest = [&]
        {
            waitFor(semaphore, uploads.front().first, "upload");
            for (void* staging : uploads.front().second)
            {
                gpuFree(device, staging);
            }
            uploads.pop_front();
        };

        uint64_t value = 0;
        while (!stop)
        {
            if (loader == 0 && has("pipelines") && pick(random, 4) == 0)
            {
                GpuPipeline pipeline = createTilePipeline();
                {
                    std::lock_guard lock(loadedMutex);
                    std::swap(pipeline, newPipeline);
                }
                gpuFreePipeline(pipeline); // one that was never used, or none
            }
            if (alive >= TEXTURES)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            const GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
            gpuBeginMarker(commandBuffer, "streaming"); // to the end
            std::vector<Streamed> batch(1 + pick(random, 4));
            std::vector<void*> staging;
            for (Streamed& streamed : batch)
            {
                alive++;
                streamed = createTexture(random);
                staging.push_back(upload(commandBuffer, streamed, random));
                streamed.loader = loader;
                streamed.loadedAt = value + 1;
            }
            // Some aren't needed after all, which the driver may still be setting up.
            std::vector<Streamed> unneeded(pick(random, 3));
            for (Streamed& streamed : unneeded)
            {
                alive++;
                streamed = createTexture(random);
            }
            if (!unneeded.empty() && pick(random, 2) == 0)
            {
                destroy(unneeded.back());
                unneeded.pop_back();
            }
            if (submit(queue, commandBuffer, semaphore, ++value) != RESULT_SUCCESS)
            {
                fail("an upload wasn't submitted");
                std::_Exit(1);
            }
            for (const Streamed& streamed : unneeded)
            {
                destroy(streamed);
            }
            uploads.push_back({ value, std::move(staging) });
            {
                std::lock_guard lock(loadedMutex);
                loaded.insert(loaded.end(), batch.begin(), batch.end());
            }
            if (uploads.size() > 4)
            {
                finishOldest();
            }
        }
        while (!uploads.empty())
        {
            finishOldest();
        }
        gpuDestroyQueue(queue);
    }

    // ---- Simulation ----------------------------------------------------------

    // Runs on the compute queue as fast as it can, and the frames show the latest step there is. The two
    // queues wait for each other: frames for the step, and a step for the last frame that shows what it
    // is about to overwrite.
    struct Simulation
    {
        GpuSemaphore semaphore = nullptr;
        uint32_t* states[STEPS] = {}; // on the GPU
        uint32_t* between = nullptr;
        const GpuTextureDesc imageDesc = { .dimensions = { STRESS_IMAGE, STRESS_IMAGE, 1 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_STORAGE | USAGE_TRANSFER_SRC };
        GpuTexture images[STEPS] = {};
        void* imageMemory[STEPS] = {};
        uint32_t slots[STEPS] = {};

        std::mutex mutex; // for what follows, and submitting what depends on it
        uint64_t step = 0;
        uint64_t shownBy[STEPS] = {}; // the last frame

        void create()
        {
            semaphore = gpuCreateSemaphore(device, 0);
            between = static_cast<uint32_t*>(gpuMalloc(device, STRESS_STATE * 4, MEMORY_GPU, "between two states"));
            const GpuTextureSizeAlign needs = gpuTextureSizeAlign(device, imageDesc);
            for (uint32_t i = 0; i < STEPS; i++)
            {
                states[i] = static_cast<uint32_t*>(gpuMalloc(device, STRESS_STATE * 4, MEMORY_GPU, "state"));
                imageMemory[i] = gpuMalloc(device, needs.size, needs.align, MEMORY_GPU, "simulation's image");
                slots[i] = heap.take();
                createImage(i);
            }
        }

        void createImage(uint32_t i)
        {
            images[i] = gpuCreateTexture(device, imageDesc, imageMemory[i]);
            gpuSetHeapTexture<RWTex2D>(heap.entries, slots[i], images[i]);
        }

        void destroy()
        {
            for (uint32_t i = 0; i < STEPS; i++)
            {
                gpuDestroyTexture(images[i]);
                gpuFree(device, imageMemory[i]);
                gpuFree(device, states[i]);
                heap.giveBack(slots[i]);
            }
            gpuFree(device, between);
            gpuDestroySemaphore(semaphore);
        }
    } simulation;

    struct StepData
    {
        StressSimulateData simulate[2];
        StressPaintData paint;
    };

    void simulate(GpuSemaphore frameSemaphore)
    {
        Random random(seed * 100 + 50);
        const GpuQueue queue = gpuCreateQueue(device, QUEUE_COMPUTE);
        GpuPipeline pipeline = gpuCreateComputePipeline(device, stressIR, "simulate");
        GpuPipeline paint = gpuCreateComputePipeline(device, stressIR, "paint");
        std::deque<StepData*> inFlight;
        uint64_t step = 1;
        for (; !stop; step++)
        {
            if (inFlight.size() == 3)
            {
                waitFor(simulation.semaphore, step - 3, "simulation step");
                gpuFree(device, inFlight.front());
                inFlight.pop_front();
            }
            const uint32_t slot = step % STEPS;
            if (step > STEPS && pick(random, 20) == 0)
            {
                // A new image in the same memory, once nothing uses the last one. No later frame
                // shows it: they take the step before this one.
                uint64_t shownBy = 0;
                {
                    std::lock_guard lock(simulation.mutex);
                    shownBy = simulation.shownBy[slot];
                }
                waitFor(simulation.semaphore, step - STEPS, "simulation step");
                waitFor(frameSemaphore, shownBy, "frame");
                gpuDestroyTexture(simulation.images[slot]);
                simulation.createImage(slot);
            }
            auto* data = static_cast<StepData*>(gpuMalloc(device, sizeof(StepData), MEMORY_DEFAULT, "step"));
            data->simulate[0] = { .from = step > 1 ? simulation.states[(step - 1) % STEPS] : nullptr, .to = simulation.between };
            data->simulate[1] = { .from = simulation.between, .to = simulation.states[slot] };
            data->paint = { .image = { simulation.slots[slot] }, .id = static_cast<uint32_t>(step) };
            inFlight.push_back(data);

            const GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
            gpuSetActiveTextureHeapPtr(commandBuffer, toGpu(heap.entries));
            gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_COMPUTE); // for the step before
            gpuBeginMarker(commandBuffer, "simulation");
            gpuSetPipeline(commandBuffer, pipeline);
            gpuDispatch(commandBuffer, toGpu(&data->simulate[0]), { STRESS_STATE / 64, 1, 1 });
            const bool split = pick(random, 2) == 0;
            if (split)
            {
                gpuSignalAfter(commandBuffer, STAGE_COMPUTE, simulation.between, step, SIGNAL_ATOMIC_MAX);
            }
            gpuBeginMarker(commandBuffer, "paint");
            gpuSetPipeline(commandBuffer, paint);
            gpuDispatch(commandBuffer, toGpu(&data->paint), { STRESS_IMAGE / 8, STRESS_IMAGE / 8, 1 });
            gpuEndMarker(commandBuffer);
            if (split)
            {
                gpuWaitBefore(commandBuffer, STAGE_COMPUTE, simulation.between, step, OP_GREATER_EQUAL);
            }
            else
            {
                gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_COMPUTE);
            }
            gpuSetPipeline(commandBuffer, pipeline);
            gpuDispatch(commandBuffer, toGpu(&data->simulate[1]), { STRESS_STATE / 64, 1, 1 });
            gpuEndMarker(commandBuffer);

            std::lock_guard lock(simulation.mutex);
            if (simulation.shownBy[slot] != 0 && gpuWaitSemaphore(queue, frameSemaphore, simulation.shownBy[slot]) != RESULT_SUCCESS)
            {
                fail("the compute queue can't wait for a frame");
            }
            if (submit(queue, commandBuffer, simulation.semaphore, step) != RESULT_SUCCESS)
            {
                fail("a simulation step wasn't submitted");
                std::_Exit(1);
            }
            simulation.step = step;
        }
        waitFor(simulation.semaphore, step - 1, "simulation step");
        for (StepData* data : inFlight)
        {
            gpuFree(device, data);
        }
        gpuFreePipeline(pipeline);
        gpuFreePipeline(paint);
        gpuDestroyQueue(queue);
    }

    // ---- Frames --------------------------------------------------------------

    struct Targets
    {
        uint2 size = { 0, 0 };
        GpuTexture color = nullptr;
        GpuTexture depth = nullptr;
        GpuTexture post = nullptr;
        void* memory[3] = {};
        uint32_t colorSlot = 0;
        uint32_t postSlot = 0;

        void create(uint2 newSize)
        {
            size = newSize;
            const auto make = [&](int i, FORMAT format, USAGE_FLAGS usage, const char* name)
            {
                const GpuTextureDesc desc = { .dimensions = { size.x, size.y, 1 }, .format = format, .usage = usage };
                const GpuTextureSizeAlign needs = gpuTextureSizeAlign(device, desc);
                memory[i] = gpuMalloc(device, needs.size, needs.align, MEMORY_GPU, name);
                return gpuCreateTexture(device, desc, memory[i]);
            };
            color = make(0, FORMAT_RGBA8_UNORM, USAGE_COLOR_ATTACHMENT | USAGE_SAMPLED, "color");
            depth = make(1, FORMAT_D32_FLOAT, USAGE_DEPTH_STENCIL_ATTACHMENT, "depth");
            post = make(2, FORMAT_RGBA8_UNORM, USAGE_STORAGE | USAGE_TRANSFER_SRC, "post");
            colorSlot = heap.take();
            postSlot = heap.take();
            gpuSetHeapTexture<Tex2D>(heap.entries, colorSlot, color);
            gpuSetHeapTexture<RWTex2D>(heap.entries, postSlot, post);
        }

        void destroy()
        {
            for (GpuTexture texture : { color, depth, post })
            {
                gpuDestroyTexture(texture);
            }
            for (void* allocation : memory)
            {
                gpuFree(device, allocation);
            }
            heap.giveBack(colorSlot);
            heap.giveBack(postSlot);
        }
    };

    // What a tile has to look like.
    struct Tile
    {
        const char* type = nullptr; // null: nothing was drawn there
        uint32_t id = 0;
        uint32_t mip = 0;
        uint32_t slice = 0;
        uint3 at = {};
        uint3 size = {};
    };

    struct Frame
    {
        uint64_t number = 0;
        uint2 size = {};
        std::vector<Tile> tiles; // row after row
        uint32_t* pixels = nullptr;
        uint64_t* times = nullptr;
        uint64_t step = 0; // of the simulation
        uint32_t* state = nullptr;
        uint32_t* image = nullptr;

        // To destroy or free once the GPU is done with the frame.
        std::vector<Streamed> textures;
        std::vector<Targets> targets;
        std::vector<GpuPipeline> pipelines;
        void* tileData[WORKERS] = {};
        StressPostData* post = nullptr;
    };

    uint2 tileCount(uint2 size)
    {
        return { (size.x + STRESS_TILE - 1) / STRESS_TILE, (size.y + STRESS_TILE - 1) / STRESS_TILE };
    }

    // Draws a worker's share of the rows. Each has its tiles, and behind them others that mustn't show.
    GpuCommandBuffer recordRows(uint32_t worker, Frame& frame, Random& random, const std::vector<Streamed>& textures, const Targets& targets, GpuQueue queue,
                                GpuPipeline pipeline, GpuDepthStencilState depthTest, const RectData* rects, const uint32_t* quad)
    {
        const uint2 count = tileCount(frame.size);
        const uint32_t first = count.y * worker / WORKERS;
        const uint32_t end = count.y * (worker + 1) / WORKERS;
        auto* data = static_cast<StressTile*>(gpuMalloc(device, std::max<size_t>(1, (end - first) * count.x * 2) * sizeof(StressTile), MEMORY_DEFAULT, "tiles"));
        frame.tileData[worker] = data;
        if (!textures.empty())
        {
            for (uint32_t i = 0; i < (end - first) * count.x * 2; i++)
            {
                static const char* const names[] = { "1D", "2D", "3D", "1D array", "2D array or cube" };
                const Streamed& streamed = textures[pick(random, static_cast<uint32_t>(textures.size()))];
                Tile tile = { .type = names[streamed.use], .id = streamed.id, .mip = pick(random, streamed.desc.mipCount) };
                tile.size = gpuMipDimensions(streamed.desc.dimensions, tile.mip);
                tile.at = { pick(random, tile.size.x), pick(random, tile.size.y), pick(random, tile.size.z) };
                const uint32_t layer = pick(random, streamed.layers);
                tile.slice = streamed.use == STRESS_3D ? tile.at.z : layer;
                data[i] = { .index = streamed.slot, .use = streamed.use, .mip = tile.mip, .layer = layer, .at = { tile.at.x, tile.at.y, tile.at.z, 0 }, .size = { tile.size.x, tile.size.y, tile.size.z, 1 } };
                if (i % (2 * count.x) < count.x)
                {
                    frame.tiles[(first + i / (2 * count.x)) * count.x + i % (2 * count.x)] = tile;
                }
            }
        }

        const GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
        if (worker == 0)
        {
            gpuWriteTimestamp(commandBuffer, toGpu(&frame.times[0]));
            gpuBarrier(commandBuffer, STAGE_COMPUTE, STAGE_RASTER_COLOR_OUT); // the last frame reads the colors
        }
        gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT, HAZARD_DEPTH_STENCIL);
        gpuSetActiveTextureHeapPtr(commandBuffer, toGpu(heap.entries));
        const LOAD_OP loadOp = worker == 0 ? LOAD_OP_CLEAR : LOAD_OP_LOAD;
        gpuBeginMarker(commandBuffer, "tiles");
        gpuBeginRenderPass(commandBuffer, { .color = { { .texture = targets.color, .loadOp = loadOp, .clearColor = { 0, 0, 0, 0 } } }, .depth = { .texture = targets.depth, .loadOp = loadOp } });
        gpuSetPipeline(commandBuffer, pipeline);
        gpuSetDepthStencilState(commandBuffer, depthTest);
        for (uint32_t row = first; row < end && !textures.empty(); row++)
        {
            gpuBeginMarker(commandBuffer, "row");
            gpuSetScissor(commandBuffer, { .offset = { 0, row * STRESS_TILE }, .size = { frame.size.x, STRESS_TILE } });
            const uint32_t before = pick(random, 2);
            for (uint32_t behind : { before, 1 - before })
            {
                StressTile* tiles = data + ((row - first) * 2 + behind) * count.x;
                gpuDrawIndexedInstanced(commandBuffer, toGpu(const_cast<RectData*>(rects + behind)), toGpu(tiles), toGpu(const_cast<uint32_t*>(quad)), 6, 1);
            }
            gpuEndMarker(commandBuffer);
        }
        gpuEndRenderPass(commandBuffer);
        gpuEndMarker(commandBuffer);
        return commandBuffer;
    }

    std::string hex(uint32_t number)
    {
        char text[16];
        std::snprintf(text, sizeof(text), "%08x", number);
        return text;
    }

    // Checks a worker's share of a finished frame, and destroys its share of what the frame was the last to use.
    void finishShare(uint32_t worker, const Frame& frame)
    {
        const uint32_t end = frame.size.y * (worker + 1) / WORKERS;
        for (uint32_t y = frame.size.y * worker / WORKERS; y < end; y++)
        {
            for (uint32_t x = 0; x < frame.size.x; x++)
            {
                const uint2 place = { x / STRESS_TILE, y / STRESS_TILE };
                const Tile& tile = frame.tiles[place.y * tileCount(frame.size).x + place.x];
                const uint32_t texelX = (tile.at.x + x % STRESS_TILE) % std::max(tile.size.x, 1u);
                const uint32_t texelY = (tile.at.y + y % STRESS_TILE) % std::max(tile.size.y, 1u);
                const uint32_t expected = tile.type != nullptr ? stressTexel(tile.id, tile.mip, tile.slice, texelX, texelY) : 0;
                const uint32_t pixel = frame.pixels[y * frame.size.x + x];
                if (pixel != expected)
                {
                    fail("frame " + std::to_string(frame.number) + " has " + hex(pixel) + " instead of " + hex(expected) + " at " + std::to_string(x) + ", " + std::to_string(y) + " of " +
                         std::to_string(frame.size.x) + " x " + std::to_string(frame.size.y) + ": " +
                         (tile.type != nullptr ? "texture " + std::to_string(tile.id) + " (" + tile.type + "), mip " + std::to_string(tile.mip) + ", layer or depth " + std::to_string(tile.slice) + ", texel " + std::to_string(texelX) + ", " + std::to_string(texelY)
                                               : "nothing is drawn there"));
                    y = end;
                    break;
                }
            }
        }

        for (size_t i = worker; i < frame.textures.size(); i += WORKERS)
        {
            destroy(frame.textures[i]);
        }
        for (size_t i = worker; i < frame.targets.size(); i += WORKERS)
        {
            Targets targets = frame.targets[i];
            targets.destroy();
        }
        for (size_t i = worker; i < frame.pipelines.size(); i += WORKERS)
        {
            gpuFreePipeline(frame.pipelines[i]);
        }
        gpuFree(device, frame.tileData[worker]);
    }

    // The numbers as they should be, computed along with the frames.
    struct ExpectedState
    {
        uint64_t step = 0;
        std::vector<uint32_t> numbers = std::vector<uint32_t>(STRESS_STATE, 0);
    } expectedState;

    // The rest of a finished frame, which is small. (After the shares: the pixels are freed here.)
    void finishRest(const Frame& frame)
    {
        if (frame.times[1] < frame.times[0])
        {
            fail("frame " + std::to_string(frame.number) + " ended before it began");
        }
        if (frame.step != 0)
        {
            for (; expectedState.step < frame.step; expectedState.step++)
            {
                for (uint32_t i = 0; i < STRESS_STATE; i++)
                {
                    expectedState.numbers[i] = stressStep(stressStep(expectedState.numbers[i], i), i);
                }
            }
            const auto same = std::mismatch(expectedState.numbers.begin(), expectedState.numbers.end(), frame.state);
            if (same.first != expectedState.numbers.end())
            {
                fail("frame " + std::to_string(frame.number) + ", simulation step " + std::to_string(frame.step) + ": number " + std::to_string(same.first - expectedState.numbers.begin()) + " is " +
                     hex(*same.second) + " instead of " + hex(*same.first));
            }
            for (uint32_t i = 0; i < STRESS_IMAGE * STRESS_IMAGE; i++)
            {
                const uint32_t expected = stressTexel(static_cast<uint32_t>(frame.step), 0, 0, i % STRESS_IMAGE, i / STRESS_IMAGE);
                if (frame.image[i] != expected)
                {
                    fail("frame " + std::to_string(frame.number) + ", simulation step " + std::to_string(frame.step) + ": texel " + std::to_string(i) + " of its image is " + hex(frame.image[i]) + " instead of " + hex(expected));
                    break;
                }
            }
        }
        gpuFree(device, frame.pixels);
        gpuFree(device, frame.times);
        gpuFree(device, frame.state);
        gpuFree(device, frame.image);
        gpuFree(device, frame.post);
    }

    struct Options
    {
        double seconds = 5;
        uint64_t frames = UINT64_MAX;
        bool window = false;
        const char* queues = nullptr;
        std::string deviceName;
    };

    void run(const Options& options)
    {
        Random random(seed * 100 + 99);

        uint2 size = { 640, 400 };
        uint2 largest = { 900, 600 };
        std::unique_ptr<TestWindow> testWindow;
        ngapi::Window* window = nullptr; // inside that one
        GpuSurface surface = nullptr;
        GpuSwapchain swapchain = nullptr;
        if (options.window)
        {
            testWindow = std::make_unique<TestWindow>(device, "NoGraphicsAPI - stress test",
                                                      "It does everything at once, as a game does, and checks every pixel.\n"
                                                      "It should look like noise that changes its size all the time.");
            size = largest = { TestWindow::INNER_WIDTH, TestWindow::INNER_HEIGHT };
            window = testWindow->open(TestWindow::INNER_WIDTH, TestWindow::INNER_HEIGHT);
            surface = ngapi::createSurface(window);
            swapchain = gpuCreateSwapchain(device, surface, 0, PRESENT_MODE_MAILBOX);
        }

        heap.entries = static_cast<GpuTextureDescriptor*>(gpuMalloc(device, HEAP_SIZE * sizeof(GpuTextureDescriptor), MEMORY_DESCRIPTOR, "texture heap"));
        for (uint32_t i = 0; i < HEAP_SIZE; i++)
        {
            heap.unused.push_back(i);
        }
        std::shuffle(heap.unused.begin(), heap.unused.end(), random);

        auto* rects = static_cast<RectData*>(gpuMalloc(device, 2 * sizeof(RectData), MEMORY_DEFAULT, "rects"));
        rects[0] = { .rect = { -1, -1, 1, 1 }, .depth = 0.25f };
        rects[1] = { .rect = { -1, -1, 1, 1 }, .depth = 0.75f };
        auto* quad = static_cast<uint32_t*>(gpuMalloc(device, 6 * sizeof(uint32_t), MEMORY_DEFAULT, "indices"));
        const uint32_t indices[] = { 0, 1, 2, 2, 1, 3 };
        std::memcpy(quad, indices, sizeof(indices));

        const GpuQueue queue = gpuCreateQueue(device);
        const GpuSemaphore semaphore = gpuCreateSemaphore(device, 0);
        const GpuDepthStencilState depthTest = gpuCreateDepthStencilState({ .depthMode = DEPTH_READ | DEPTH_WRITE, .depthTest = OP_LESS });
        GpuPipeline tilePipeline = createTilePipeline();
        GpuPipeline postPipeline = gpuCreateComputePipeline(device, stressIR, "post");

        // The other threads.
        for (GpuSemaphore& loaderSemaphore : loaderSemaphores)
        {
            loaderSemaphore = gpuCreateSemaphore(device, 0);
        }
        simulation.create();
        std::vector<std::thread> threads;
        for (uint32_t loader = 0; loader < LOADERS; loader++)
        {
            threads.emplace_back(load, loader);
        }
        if (has("compute"))
        {
            threads.emplace_back(simulate, semaphore);
        }

        // The workers do the same as each other, at the same time, once in every frame.
        Frame frames[FRAMES_IN_FLIGHT];
        Frame done; // to finish while the next one is recorded
        Frame* current = nullptr;
        std::vector<Streamed> textures;
        Targets targets;
        std::vector<GpuCommandBuffer> commandBuffers(WORKERS + 1);
        std::vector<Random> workerRandom;
        const auto work = [&](uint32_t worker)
        {
            if (done.number != 0)
            {
                finishShare(worker, done);
            }
            if (current != nullptr)
            {
                commandBuffers[worker] = recordRows(worker, *current, workerRandom[worker], textures, targets, queue, tilePipeline, depthTest, rects, quad);
            }
        };
        Barrier together(WORKERS + 1);
        bool noMoreWork = false;
        for (uint32_t worker = 0; worker < WORKERS; worker++)
        {
            workerRandom.emplace_back(seed * 100 + 10 + worker);
            if (has("threads"))
            {
                threads.emplace_back([&, worker]
                                     {
                                         for (;;)
                                         {
                                             together.arrive_and_wait();
                                             if (noMoreWork)
                                             {
                                                 return;
                                             }
                                             work(worker);
                                             together.arrive_and_wait();
                                         } });
            }
        }
        const auto workTogether = [&]
        {
            if (has("threads"))
            {
                together.arrive_and_wait();
                together.arrive_and_wait();
            }
            else
            {
                for (uint32_t worker = 0; worker < WORKERS; worker++)
                {
                    work(worker);
                }
            }
            if (done.number != 0)
            {
                finishRest(done);
            }
            done = {};
        };

        const auto start = std::chrono::steady_clock::now();
        const auto elapsed = [&]
        { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
        uint32_t resizes = 0;
        double shownAt = -1; // in the test's window
        uint2 shownSize = {};
        uint64_t drawnTextures = 0;
        double worstFrame = 0;
        double lastTime = 0;
        uint64_t number = 1;
        for (; !stop && number <= options.frames && elapsed() < options.seconds; number++)
        {
            if (testWindow != nullptr && testWindow->closed())
            {
                closed = true;
                break;
            }
            currentFrame = number;
            if (number > FRAMES_IN_FLIGHT)
            {
                waitFor(semaphore, number - FRAMES_IN_FLIGHT, "frame");
            }
            Frame& frame = frames[number % FRAMES_IN_FLIGHT];
            done = std::move(frame);
            frame = {};
            frame.number = number;

            // What was loaded in the meantime, once it is there; and what isn't needed any more.
            uint64_t loadedAt[LOADERS] = {};
            {
                std::lock_guard lock(loadedMutex);
                for (const Streamed& streamed : loaded)
                {
                    loadedAt[streamed.loader] = std::max(loadedAt[streamed.loader], streamed.loadedAt);
                }
                textures.insert(textures.end(), loaded.begin(), loaded.end());
                loaded.clear();
                if (newPipeline != nullptr)
                {
                    frame.pipelines.push_back(tilePipeline);
                    tilePipeline = std::exchange(newPipeline, nullptr);
                }
            }
            for (uint32_t loader = 0; loader < LOADERS; loader++)
            {
                if (loadedAt[loader] != 0 && gpuWaitSemaphore(queue, loaderSemaphores[loader], loadedAt[loader]) != RESULT_SUCCESS)
                {
                    fail("the graphics queue can't wait for an upload");
                }
            }
            if (has("streaming") && textures.size() > TEXTURES / 2)
            {
                // Mostly a few. Now and then most of them, as when the player goes somewhere else.
                const uint32_t most = static_cast<uint32_t>(textures.size());
                for (uint32_t i = pick(random, 60) == 0 ? most * 3 / 4 : pick(random, 12); i > 0; i--)
                {
                    std::swap(textures[pick(random, static_cast<uint32_t>(textures.size()))], textures.back());
                    frame.textures.push_back(textures.back());
                    textures.pop_back();
                }
            }
            drawnTextures += textures.size();

            // The window's size, which it may take from the next frame on.
            if (window != nullptr)
            {
                const uint3 now = gpuSwapchainDesc(swapchain).dimensions;
                size = now.x != 0 && now.y != 0 ? uint2{ now.x, now.y } : size;
            }
            if (has("resizing") && pick(random, 25) == 0)
            {
                const uint2 next = { 1 + pick(random, largest.x), 1 + pick(random, largest.y) };
                if (window != nullptr)
                {
                    ngapi::resizeWindow(window, static_cast<int>(next.x), static_cast<int>(next.y));
                }
                else
                {
                    size = next;
                }
                resizes++;
            }
            if (targets.size.x != size.x || targets.size.y != size.y)
            {
                if (targets.color != nullptr)
                {
                    frame.targets.push_back(targets);
                }
                targets = {};
                targets.create(size);
            }
            frame.size = size;
            frame.tiles.resize(size_t(tileCount(size).x) * tileCount(size).y);
            frame.times = static_cast<uint64_t*>(gpuMalloc(device, 2 * sizeof(uint64_t), MEMORY_READBACK, "times"));
            frame.pixels = static_cast<uint32_t*>(gpuMalloc(device, size_t(size.x) * size.y * 4, MEMORY_READBACK, "pixels"));
            frame.post = static_cast<StressPostData*>(gpuMalloc(device, sizeof(StressPostData), MEMORY_DEFAULT, "post"));
            *frame.post = { .from = { targets.colorSlot }, .to = { targets.postSlot }, .size = size };

            current = &frame;
            workTogether();

            // What comes after the drawing.
            const GpuCommandBuffer last = gpuStartCommandRecording(queue);
            commandBuffers[WORKERS] = last;
            gpuSetActiveTextureHeapPtr(last, toGpu(heap.entries));
            gpuBarrier(last, STAGE_TRANSFER, STAGE_COMPUTE); // the last frame copies the result
            gpuBarrier(last, STAGE_RASTER_COLOR_OUT, STAGE_COMPUTE);
            gpuBeginMarker(last, "post");
            gpuSetPipeline(last, postPipeline);
            gpuDispatch(last, toGpu(frame.post), { (size.x + 7) / 8, (size.y + 7) / 8, 1 });
            gpuBarrier(last, STAGE_COMPUTE, STAGE_TRANSFER);
            gpuCopyFromTexture(last, toGpu(frame.pixels), targets.post);
            gpuEndMarker(last);
            if (swapchain != nullptr)
            {
                if (pick(random, 300) == 0) // another setting
                {
                    gpuDestroySwapchain(swapchain);
                    const PRESENT_MODE modes[] = { PRESENT_MODE_MAILBOX, PRESENT_MODE_FIFO, PRESENT_MODE_IMMEDIATE };
                    swapchain = gpuCreateSwapchain(device, surface, pick(random, 5), modes[pick(random, 3)]);
                }
                if (GpuTexture image = gpuSwapchainImage(swapchain))
                {
                    gpuBlitTexture(last, image, targets.post);
                }
            }
            {
                std::lock_guard lock(simulation.mutex);
                frame.step = simulation.step;
                if (frame.step != 0)
                {
                    const uint32_t slot = frame.step % STEPS;
                    if (gpuWaitSemaphore(queue, simulation.semaphore, frame.step) != RESULT_SUCCESS)
                    {
                        fail("the graphics queue can't wait for the simulation");
                    }
                    frame.state = static_cast<uint32_t*>(gpuMalloc(device, STRESS_STATE * 4, MEMORY_READBACK, "state to check"));
                    frame.image = static_cast<uint32_t*>(gpuMalloc(device, STRESS_IMAGE * STRESS_IMAGE * 4, MEMORY_READBACK, "image to check"));
                    gpuMemCpy(last, toGpu(frame.state), simulation.states[slot], STRESS_STATE * 4);
                    gpuCopyFromTexture(last, toGpu(frame.image), simulation.images[slot]);
                    simulation.shownBy[slot] = number;
                }
                gpuWriteTimestamp(last, toGpu(&frame.times[1]));
                if (gpuSubmit(queue, commandBuffers, semaphore, number) != RESULT_SUCCESS)
                {
                    fail("the frame wasn't submitted");
                    std::_Exit(1);
                }
            }
            if (swapchain != nullptr)
            {
                gpuPresent(swapchain, semaphore, number);
            }
            // Also when the picture is smaller than before: on X11 the rest of the old one stays until then.
            if (testWindow != nullptr && (elapsed() - shownAt > 0.1 || size.x != shownSize.x || size.y != shownSize.y))
            {
                shownAt = elapsed();
                shownSize = size;
                char doing[512];
                std::snprintf(doing, sizeof(doing), "Frame %llu, %.0f of %s seconds, on %s\nRight now: %u x %u pixels with %zu textures, and step %llu of a simulation. No errors so far.",
                              static_cast<unsigned long long>(number), shownAt, options.seconds < 1e9 ? std::to_string(std::lround(options.seconds)).c_str() : "any number of",
                              options.deviceName.c_str(), size.x, size.y, textures.size(), static_cast<unsigned long long>(frame.step));
                testWindow->show(doing);
            }
            if (test::validationFailed())
            {
                fail("there are Vulkan validation messages");
            }

            const double time = elapsed();
            worstFrame = std::max(worstFrame, time - lastTime);
            lastTime = time;
        }
        const uint64_t last = number - 1;
        const double seconds = elapsed();

        // The end: everything stops, is checked, and goes.
        stop = true;
        for (uint32_t i = 0; i < threads.size() - (has("threads") ? WORKERS : 0); i++)
        {
            threads[i].join();
        }
        waitFor(semaphore, last, "frame");
        current = nullptr;
        for (uint64_t left = last >= FRAMES_IN_FLIGHT ? last - FRAMES_IN_FLIGHT + 1 : 1; left <= last; left++)
        {
            done = std::move(frames[left % FRAMES_IN_FLIGHT]);
            workTogether();
        }
        if (has("threads"))
        {
            noMoreWork = true;
            together.arrive_and_wait();
        }
        for (std::thread& thread : threads)
        {
            if (thread.joinable())
            {
                thread.join();
            }
        }

        textures.insert(textures.end(), loaded.begin(), loaded.end());
        for (const Streamed& streamed : textures)
        {
            destroy(streamed);
        }
        if (targets.color != nullptr)
        {
            targets.destroy();
        }
        std::printf("  %llu frames in %.1f s (the slowest took %.0f ms), %u resizes, %.0f textures at once\n"
                    "  %u textures and %.0f MB uploaded, %llu simulation steps\n",
                    static_cast<unsigned long long>(last), seconds, worstFrame * 1000, resizes, double(drawnTextures) / std::max<uint64_t>(last, 1),
                    nextId - 1, double(uploaded) / (1 << 20), static_cast<unsigned long long>(simulation.step));
        simulation.destroy();
        for (GpuSemaphore loaderSemaphore : loaderSemaphores)
        {
            gpuDestroySemaphore(loaderSemaphore);
        }
        gpuDestroySemaphore(semaphore);
        gpuFreePipeline(newPipeline);
        gpuFreePipeline(tilePipeline);
        gpuFreePipeline(postPipeline);
        gpuFreeDepthStencilState(depthTest);
        gpuFree(device, rects);
        gpuFree(device, quad);
        gpuFree(device, heap.entries);
        if (heap.unused.size() != HEAP_SIZE || alive != 0)
        {
            fail("the test itself lost track of its textures");
        }
        if (window != nullptr)
        {
            gpuDestroySwapchain(swapchain);
            ngapi::destroySurface(window, surface);
            ngapi::destroyWindow(window);
        }
        gpuDestroyQueue(queue);
    }
} // namespace

int main(int argc, char** argv)
{
    Options options;
    bool secondsGiven = false;
    std::vector<char*> others = { argv[0] };
    for (int i = 1; i < argc; i++)
    {
        const std::string option = argv[i];
        const bool more = i + 1 < argc;
        if (option == "--window")
            options.window = true;
        else if (option == "--seconds" && more)
            options.seconds = std::atof(argv[++i]), secondsGiven = true;
        else if (option == "--frames" && more)
            options.frames = std::strtoull(argv[++i], nullptr, 10);
        else if (option == "--seed" && more)
            seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (option == "--queues" && more)
            options.queues = argv[++i];
        else if (option == "--without" && more)
            without.insert(argv[++i]);
        else
            others.push_back(argv[i]);
    }
    if (options.frames != UINT64_MAX && !secondsGiven)
    {
        options.seconds = 1e9;
    }
    for (const std::string& part : without)
    {
        if (part != "streaming" && part != "threads" && part != "compute" && part != "pipelines" && part != "resizing")
        {
            std::cerr << "there is no part \"" << part << "\"\n";
            return 1;
        }
    }
    const test::Args args = test::parseArgs(static_cast<int>(others.size()), others.data());
    if (options.queues != nullptr)
    {
#ifdef NGAPI_TEST_LAYER_DIR
        setenv("NGAPI_TEST_QUEUES", (std::string(options.queues) + " mix").c_str(), 1);
        test::useLayer("VK_LAYER_NGAPI_queues_layer", NGAPI_TEST_LAYER_DIR);
#endif
    }

    gpuSetMessageHook(onMessage);
    gpuCreateInstance();
    test::beginValidationCapture();
    device = gpuCreateDevice(args.device, { .textureHeapSize = HEAP_SIZE });
    if (!device)
    {
        std::cerr << "FAIL [stress]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    options.deviceName = gpuDeviceDesc(args.device).name;
    std::cout << "stress: seed " << seed << ", " << options.deviceName << (options.window ? ", in a window" : "")
              << (options.queues != nullptr ? std::string(", queues ") + options.queues : "") << std::endl;
    const std::string shaders = std::string(NGAPI_TEST_SHADER_DIR) + "/tests/";
    stressIR = loadIR(shaders + "Stress.spv");
    vertexIR = loadIR(shaders + "RectVertex.spv");
    pixelIR = loadIR(shaders + "StressPixel.spv");

    const char* const memoryNames[] = { "MEMORY_DEFAULT", "MEMORY_GPU", "MEMORY_READBACK" };
    gpuSetProfileHooks(onBegin, onEnd);
    run(options);
    gpuSetProfileHooks(nullptr, nullptr);

    for (int memory = 0; memory < 3; memory++)
    {
        const GpuMemoryStats after = gpuMemoryStats(device, static_cast<MEMORY>(memory));
        std::printf("  %-15s %4.0f MB used at most, in %llu blocks of %.0f MB\n", memoryNames[memory], double(after.peak) / (1 << 20),
                    static_cast<unsigned long long>(after.blocks), double(after.reserved) / (1 << 20));
        if (after.used != 0 || after.allocations != 0)
        {
            fail(std::string(memoryNames[memory]) + ": " + std::to_string(after.used) + " bytes are still in use");
        }
    }
    for (const auto& [name, those] : calls)
    {
        std::printf("  %-28s %8llu calls, %8.3f ms on average, %8.3f ms at most\n", name.c_str(), static_cast<unsigned long long>(those.count), those.total / double(those.count), those.slowest);
    }
    std::fflush(stdout);

#ifdef NGAPI_TEST_QUEUES_LAYER
    if (options.queues != nullptr)
    {
        void* layer = dlopen(NGAPI_TEST_QUEUES_LAYER, RTLD_NOW | RTLD_NOLOAD);
        const QueuesLayerLog& log = *reinterpret_cast<QueuesLayerLogFunction>(dlsym(layer, NGAPI_TEST_QUEUES_LAYER_LOG))();
        size_t waits = 0;
        for (const auto& submission : log.submissions)
        {
            waits = std::max(waits, submission.waits.size());
        }
        std::printf("  %zu submissions that wait for %zu others at most, %u command pools\n", log.submissions.size(), waits, log.commandPools);
        if (log.stuck != 0 || log.staleEvents != 0)
        {
            fail("something waited for what was never submitted, or for an event that was still set");
        }
        if (waits > 20 || log.commandPools > 500)
        {
            fail("submissions wait for more and more, or command pools aren't used again");
        }
    }
#endif

    gpuDestroyDevice(device);
    test::endValidationCapture();
    gpuDestroyInstance();
    if (test::validationFailed() && failures == 0)
    {
        fail("there are Vulkan validation messages");
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [stress]: seed " << seed << ", " << failures << " failure(s)\n";
        return 1;
    }
    if (closed)
    {
        std::cout << "stopped: its window was closed. Nothing had failed until then\n";
        return TestWindow::EXIT_CODE_CLOSED;
    }
    std::cout << "PASS [stress]\n";
    return 0;
}
