// Headless checks of what goes along with a submission: setting up the textures
// created before it. That a texture can be destroyed at any point of that, that
// threads can create them while others submit, and that nothing is lost when a
// submission fails.
#include "test_common.h"

#include "NoGraphicsAPI.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifdef NGAPI_TEST_WRAP_DLSYM
#include <dlfcn.h>
#include <vulkan/vulkan.h>

// Comes between the library and the driver, to make submissions fail.
// vk-bootstrap finds the loader with dlsym, which the linker replaces with
// __wrap_dlsym in this program (see CMakeLists.txt).
namespace
{
    std::atomic<VkResult> submitResult = VK_SUCCESS; // what the next ones do; VK_SUCCESS: submit
    PFN_vkGetInstanceProcAddr realGetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr realGetDeviceProcAddr = nullptr;
    PFN_vkQueueSubmit2 realQueueSubmit2 = nullptr;
    std::atomic<uint32_t> submitWaits = 0; // of the last one

    VKAPI_ATTR VkResult VKAPI_CALL queueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
    {
        const VkResult result = submitResult;
        submitWaits = submits->waitSemaphoreInfoCount;
        return result == VK_SUCCESS ? realQueueSubmit2(queue, count, submits, fence) : result;
    }

    // The driver can't be asked why it lost a device that it didn't lose.
    VKAPI_ATTR VkResult VKAPI_CALL getDeviceFaultInfo(VkDevice, VkDeviceFaultCountsEXT*, VkDeviceFaultInfoEXT*)
    {
        return VK_ERROR_UNKNOWN;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice device, const char* name)
    {
        PFN_vkVoidFunction function = realGetDeviceProcAddr(device, name);
        if (function != nullptr && std::strcmp(name, "vkQueueSubmit2") == 0)
        {
            realQueueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(function);
            return reinterpret_cast<PFN_vkVoidFunction>(&queueSubmit2);
        }
        if (function != nullptr && std::strcmp(name, "vkGetDeviceFaultInfoEXT") == 0)
        {
            return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceFaultInfo);
        }
        return function;
    }

    VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance instance, const char* name)
    {
        PFN_vkVoidFunction function = realGetInstanceProcAddr(instance, name);
        if (function != nullptr && std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        {
            realGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(function);
            return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceProcAddr);
        }
        return function;
    }
} // namespace

extern "C" void* __real_dlsym(void* handle, const char* name);
extern "C" void* __wrap_dlsym(void* handle, const char* name)
{
    void* symbol = __real_dlsym(handle, name);
    if (symbol != nullptr && std::strcmp(name, "vkGetInstanceProcAddr") == 0)
    {
        realGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(symbol);
        return reinterpret_cast<void*>(&getInstanceProcAddr);
    }
    return symbol;
}
#endif // NGAPI_TEST_WRAP_DLSYM

namespace
{
    int failures = 0;

    // Also fails if validation reported anything since the last check.
    void check(bool ok, const std::string& what)
    {
        static bool reported = false;
        const bool invalid = test::validationFailed() && !reported;
        reported = reported || invalid;
        ok = ok && !invalid;
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << (invalid ? " (validation messages)" : "") << std::endl;
        failures += ok ? 0 : 1;
    }

    constexpr uint32_t TEXELS = 16;

    // A thread's own queue and semaphore, and memory to copy to and from.
    struct Worker
    {
        GpuDevice device;
        GpuQueue queue;
        GpuSemaphore semaphore;
        uint64_t submitted = 0;
        uint32_t* upload;
        uint32_t* readback;

        explicit Worker(GpuDevice device)
            : device(device), queue(gpuCreateQueue(device)), semaphore(gpuCreateSemaphore(device, 0)),
              upload(static_cast<uint32_t*>(gpuMalloc(device, TEXELS * 4))),
              readback(static_cast<uint32_t*>(gpuMalloc(device, TEXELS * 4, MEMORY_READBACK)))
        {
        }

        ~Worker()
        {
            wait();
            gpuFree(device, upload);
            gpuFree(device, readback);
            gpuDestroySemaphore(semaphore);
            gpuDestroyQueue(queue);
        }

        RESULT submit(GpuCommandBuffer cb)
        {
            const RESULT result = gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, submitted + 1);
            submitted += result == RESULT_SUCCESS ? 1 : 0;
            return result;
        }

        RESULT submitNothing()
        {
            return submit(gpuStartCommandRecording(queue));
        }

        void wait()
        {
            gpuWaitSemaphore(semaphore, submitted);
        }

        GpuCommandBuffer roundTrip(GpuTexture texture, uint32_t value)
        {
            std::fill_n(upload, TEXELS, value);
            std::fill_n(readback, TEXELS, 0);
            auto cb = gpuStartCommandRecording(queue);
            gpuCopyToTexture(cb, gpuHostToDevicePointer(device, upload), texture);
            gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
            gpuCopyFromTexture(cb, gpuHostToDevicePointer(device, readback), texture);
            return cb;
        }

        // Whether the texture holds what is copied to it.
        bool works(GpuTexture texture, uint32_t value)
        {
            const bool submitted = submit(roundTrip(texture, value)) == RESULT_SUCCESS;
            wait();
            return submitted && holds(value);
        }

        bool holds(uint32_t value) const
        {
            return std::all_of(readback, readback + TEXELS, [value](uint32_t texel)
                               { return texel == value; });
        }
    };

    const GpuTextureDesc desc = { .dimensions = { 4, 4 }, .format = FORMAT_RGBA8_UNORM, .usage = USAGE_TRANSFER_DST | USAGE_TRANSFER_SRC };

    void* textureMemory(GpuDevice device)
    {
        const auto size = gpuTextureSizeAlign(device, desc);
        return gpuMalloc(device, size.size, size.align, MEMORY_GPU);
    }

    void testCreation(GpuDevice device)
    {
        Worker worker(device);

        // Many at once, all set up by the first submission.
        std::vector<void*> memory(300);
        std::vector<GpuTexture> textures;
        for (auto& ptr : memory)
        {
            ptr = textureMemory(device);
            textures.push_back(gpuCreateTexture(device, desc, ptr));
        }
        bool work = true;
        for (uint32_t i = 0; i < textures.size(); i++)
        {
            work = work && worker.works(textures[i], i + 1);
        }
        check(work, "300 textures created before anything is submitted");
        for (uint32_t i = 0; i < textures.size(); i++)
        {
            gpuDestroyTexture(textures[i]);
        }

        // Destroyed before anything was submitted, and their memory used again.
        GpuTexture last = nullptr;
        for (int i = 0; i < 10; i++)
        {
            gpuDestroyTexture(last);
            last = gpuCreateTexture(device, desc, memory[0]);
        }
        check(worker.works(last, 0xabcd), "a texture where others were that never got used");
        gpuDestroyTexture(last);

        // Set up by a submission that has nothing to do with it, so there is
        // nothing to tell the app that it can't be destroyed yet.
        for (int i = 0; i < 20; i++)
        {
            GpuTexture unused = gpuCreateTexture(device, desc, memory[0]);
            worker.submitNothing();
            gpuDestroyTexture(unused);
        }
        check(true, "destroying an unused texture right after an unrelated submission");

        for (auto ptr : memory)
        {
            gpuFree(device, ptr);
        }
    }

    // Some threads create, use and destroy textures while others submit.
    void testThreads(GpuDevice device)
    {
        std::atomic<bool> done = false;
        std::atomic<int> wrong = 0;
        std::vector<std::thread> creators, submitters;
        for (uint32_t t = 0; t < 4; t++)
        {
            creators.emplace_back([&, t]
                                  {
                                      Worker worker(device);
                                      void* memory = textureMemory(device);
                                      for (uint32_t i = 0; i < 100; i++)
                                      {
                                          GpuTexture texture = gpuCreateTexture(device, desc, memory);
                                          if (i % 4 != 0) // the others are destroyed unused
                                          {
                                              wrong += worker.works(texture, t << 16 | i) ? 0 : 1;
                                          }
                                          gpuDestroyTexture(texture);
                                      }
                                      gpuFree(device, memory); });
        }
        for (uint32_t t = 0; t < 2; t++)
        {
            submitters.emplace_back([&]
                                    {
                                        Worker worker(device);
                                        while (!done)
                                        {
                                            worker.submitNothing();
                                            if (worker.submitted > 3)
                                            {
                                                gpuWaitSemaphore(worker.semaphore, worker.submitted - 3);
                                            }
                                        } });
        }
        for (auto& thread : creators)
        {
            thread.join();
        }
        done = true;
        for (auto& thread : submitters)
        {
            thread.join();
        }
        check(wrong == 0, "threads creating textures while others submit");
    }

#ifdef NGAPI_TEST_WRAP_DLSYM
    void testFailure(GpuDevice device)
    {
        Worker worker(device);
        void* memory[] = { textureMemory(device), textureMemory(device) };
        GpuTexture kept = gpuCreateTexture(device, desc, memory[0]);
        GpuTexture destroyed = gpuCreateTexture(device, desc, memory[1]);
        auto cb = worker.roundTrip(kept, 1);

        submitResult = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        const RESULT result = worker.submit(cb);
        check(realQueueSubmit2 != nullptr && result == RESULT_FAILURE && worker.submitNothing() == RESULT_FAILURE &&
                  gpuWaitSemaphore(worker.semaphore, 1, 0) == RESULT_FAILURE,
              "gpuSubmit tells when a submission fails");
        gpuWaitSemaphore(worker.queue, worker.semaphore, 0);
        const bool waited = worker.submitNothing() == RESULT_FAILURE && submitWaits == 1;
        gpuDestroyTexture(destroyed); // would wait forever for a submission that never was
        submitResult = VK_SUCCESS;
        check(worker.works(kept, 2), "a texture created before a failed submission is set up by the next");
        check(waited && submitWaits == 1 && worker.submitNothing() == RESULT_SUCCESS && submitWaits == 0, "which also waits for what the failed one would have waited for");

        // As with a GPU that crashed: said once, returned every time. What was submitted before is
        // done then, however long it takes, or validation complains about what is destroyed below.
        auto slow = worker.roundTrip(kept, 3);
        for (int i = 0; i < 20000; i++)
        {
            gpuBarrier(slow, STAGE_TRANSFER, STAGE_TRANSFER);
            gpuCopyFromTexture(slow, gpuHostToDevicePointer(device, worker.readback), kept);
        }
        check(worker.submit(slow) == RESULT_SUCCESS, "a submission that takes a while");
        submitResult = VK_ERROR_DEVICE_LOST;
        check(worker.submitNothing() == RESULT_FAILURE && worker.submitNothing() == RESULT_FAILURE, "and when the device is lost");
        submitResult = VK_SUCCESS;

        gpuDestroyTexture(kept);
        gpuFree(device, memory[0]);
        gpuFree(device, memory[1]);
    }
#endif
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);

    gpuCreateInstance();
    test::beginValidationCapture();
    auto device = gpuCreateDevice(args.device);
    if (!device)
    {
        std::cerr << "FAIL [submit]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    testCreation(device);
    testThreads(device);
#ifdef NGAPI_TEST_WRAP_DLSYM
    testFailure(device);
#endif

    // One that was never set up must not keep the device from going.
    void* memory = textureMemory(device);
    gpuDestroyTexture(gpuCreateTexture(device, desc, memory));
    gpuFree(device, memory);
    gpuDestroyDevice(device);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [submit]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [submit]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [submit]\n";
    return 0;
}
