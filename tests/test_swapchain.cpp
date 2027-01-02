// Swapchain checks. Unlike the other tests this one needs a window system;
// ci-run.sh gives it a virtual one (Xvfb).
#include "test_common.h"
#include "test_window.h"

#include "Utilities.h" // loadIR
#include "shaders/Commands.h"
#include "window.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <thread>

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
        if (!ok)
        {
            failures++;
        }
    }
} // namespace

int main(int argc, char** argv)
{
    test::Args args = test::parseArgs(argc, argv);

    gpuCreateInstance();
    test::beginValidationCapture();

    auto device = gpuCreateDevice(args.device);
    if (!device)
    {
        std::cerr << "FAIL [swapchain]: no suitable device at index " << args.device << "\n";
        return 1;
    }
    auto testWindow = std::make_unique<TestWindow>(device, "NoGraphicsAPI - swapchain test",
                                                   "It shows pictures in all the ways that there are, and in several sizes.\n"
                                                   "It should look like a red square that is sometimes larger.");
    auto window = testWindow->open(64, 64);
    auto surface = ngapi::createSurface(window);
    auto queue = gpuCreateQueue(device);
    {
        LinearAllocator allocator(device);
        auto indices = allocator.allocate<uint32_t>(6);
        const uint32_t quad[] = { 0, 1, 2, 2, 1, 3 };
        memcpy(indices.cpu, quad, sizeof(quad));
        auto rect = allocator.allocate<RectData>();
        *rect.cpu = { .rect = { -1, -1, 1, 1 } };
        auto color = allocator.allocate<RectColor>();
        color.cpu->color = { 1, 0, 0, 1 };
        auto noDepth = gpuCreateDepthStencilState({});

        auto vertexIR = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/RectVertex.spv");
        auto pixelIR = loadIR(std::string(NGAPI_TEST_SHADER_DIR) + "/tests/RectPixel.spv");

        struct Case
        {
            PRESENT_MODE mode;
            uint32_t images;
            const char* name;
        };
        const Case cases[] = {
            { PRESENT_MODE_FIFO, 0, "FIFO, default images" },
            { PRESENT_MODE_FIFO, 7, "FIFO, 7 images" },
            { PRESENT_MODE_MAILBOX, 2, "MAILBOX, 2 images" },
            { PRESENT_MODE_IMMEDIATE, 2, "IMMEDIATE, 2 images" }
        };
        size_t defaultImages = 0;
        for (const Case& c : cases)
        {
            testWindow->show(std::string("Right now: ") + c.name);
            auto swapchain = gpuCreateSwapchain(device, surface, c.images, c.mode);
            const FORMAT format = gpuSwapchainDesc(swapchain).format;
            auto formats = gpuSurfaceFormats(device, surface);
            check(format != FORMAT_NONE && std::find(formats.begin(), formats.end(), format) != formats.end(),
                  std::string(c.name) + ": the format is known, and one of the surface's");

            // A pipeline made for the format draws straight into the images.
            ColorTarget colorTarget = { .format = format };
            auto pipeline = gpuCreateGraphicsPipeline(device, ByteSpan(vertexIR), ByteSpan(pixelIR), { .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
            auto semaphore = gpuCreateSemaphore(device, 0);
            std::set<GpuTexture> images;
            for (uint64_t frame = 1; frame <= 32; frame++)
            {
                testWindow->stopIfClosed(failures > 0);
                GpuTexture image = gpuSwapchainImage(swapchain);
                images.insert(image);
                auto cb = gpuStartCommandRecording(queue);
                gpuSetPipeline(cb, pipeline);
                gpuSetDepthStencilState(cb, noDepth);
                gpuBeginRenderPass(cb, { .color = { { image } } });
                gpuDrawIndexedInstanced(cb, rect.gpu, color.gpu, indices.gpu, 6, 1);
                gpuEndRenderPass(cb);
                gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, frame);
                gpuPresent(swapchain, semaphore, frame);
                gpuWaitSemaphore(semaphore, frame);
            }
            std::cout << "       " << c.name << ": " << images.size() << " images used\n";
            if (c.images == 0)
            {
                defaultImages = images.size();
            }
            else if (c.mode == PRESENT_MODE_FIFO)
            {
                // FIFO goes round all of them.
#ifdef NGAPI_METAL
                // All a CAMetalLayer has are 3, also by default. A covered window gets other ones all the time,
                // and while the screen is locked there are only 2.
                check(images.size() >= 2 && defaultImages >= 2,
#else
                check(images.size() >= c.images && images.size() > defaultImages,
#endif
                      std::string(c.name) + ": the swapchain has the images asked for");
            }
            check(!test::validationFailed(), std::string(c.name) + ": drawing and presenting is valid");

            gpuDestroySwapchain(swapchain);
            gpuDestroySemaphore(semaphore);
            gpuFreePipeline(pipeline);
        }

        // A CPU that runs ahead of the GPU, in the ways an app can use an image
        // that may still be on screen when it is told to draw to it. The copies
        // keep the GPU a few frames behind.
        constexpr size_t COPIED = 32u << 20;
        void* from = gpuMalloc(device, COPIED, MEMORY_GPU);
        void* to = gpuMalloc(device, COPIED, MEMORY_GPU);
        for (PRESENT_MODE mode : { PRESENT_MODE_FIFO, PRESENT_MODE_MAILBOX })
        {
            const std::string name = mode == PRESENT_MODE_FIFO ? "FIFO" : "MAILBOX";
            testWindow->show("Right now: " + name + ", with the CPU ahead of the GPU");
            auto swapchain = gpuCreateSwapchain(device, surface, 3, mode);
            auto semaphore = gpuCreateSemaphore(device, 0);
            ColorTarget colorTarget = { .format = gpuSwapchainDesc(swapchain).format };
            auto pipeline = gpuCreateGraphicsPipeline(device, ByteSpan(vertexIR), ByteSpan(pixelIR), { .colorTargets = Span<ColorTarget>(&colorTarget, 1) });
            uint64_t submitted = 0;
            const auto submit = [&](GpuTexture image)
            {
                auto cb = gpuStartCommandRecording(queue);
                if (image != nullptr)
                {
                    gpuSetPipeline(cb, pipeline);
                    gpuBeginRenderPass(cb, { .color = { { image } } });
                    gpuDrawIndexedInstanced(cb, rect.gpu, color.gpu, indices.gpu, 6, 1);
                    gpuEndRenderPass(cb);
                }
                else
                {
                    gpuBarrier(cb, STAGE_TRANSFER, STAGE_TRANSFER);
                    gpuMemCpy(cb, to, from, COPIED);
                }
                gpuSubmit(queue, Span<GpuCommandBuffer>(&cb, 1), semaphore, ++submitted);
            };
            const auto waitForOlder = [&]
            {
                testWindow->stopIfClosed(failures > 0);
                if (submitted > 4)
                {
                    gpuWaitSemaphore(semaphore, submitted - 4);
                }
            };

            // Submissions from another thread may take the wait for the image along,
            // but not those to another queue.
            std::atomic<bool> done = false;
            std::thread other([&]
                              {
                                  auto ownSemaphore = gpuCreateSemaphore(device, 0);
                                  auto compute = gpuCreateQueue(device, QUEUE_COMPUTE);
                                  for (uint64_t value = 1; !done; value++)
                                  {
                                      const GpuQueue either = value % 2 == 0 ? queue : compute;
                                      auto cb = gpuStartCommandRecording(either);
                                      gpuSubmit(either, Span<GpuCommandBuffer>(&cb, 1), ownSemaphore, value);
                                      gpuWaitSemaphore(ownSemaphore, value);
                                  }
                                  gpuDestroyQueue(compute);
                                  gpuDestroySemaphore(ownSemaphore); });
            for (int frame = 0; frame < 60; frame++)
            {
                waitForOlder();
                GpuTexture image = gpuSwapchainImage(swapchain);
                submit(nullptr);
                submit(image);
                gpuPresent(swapchain, semaphore, submitted);
            }
            check(!test::validationFailed(), name + ": frames in flight, while another thread submits");

            for (int frame = 0; frame < 10; frame++)
            {
                waitForOlder();
                gpuSwapchainImage(swapchain);
                gpuPresent(swapchain, semaphore, submitted);
            }
            check(!test::validationFailed(), name + ": presenting without submitting anything");

            bool resized = true;
            for (int size : { 300, 200, 240 })
            {
                ngapi::resizeWindow(window, size, size);
                for (int frame = 0; frame < 20; frame++)
                {
                    waitForOlder();
                    submit(gpuSwapchainImage(swapchain));
                    gpuPresent(swapchain, semaphore, submitted);
                }
                resized = resized && gpuSwapchainDesc(swapchain).dimensions.x == static_cast<uint32_t>(size);
            }
            check(resized && !test::validationFailed(), name + ": the images follow the window's size");

            gpuSwapchainImage(swapchain);
            gpuDestroySwapchain(swapchain);
            done = true;
            other.join();
            check(!test::validationFailed(), name + ": destroying a swapchain with an image that was never presented");
            gpuWaitSemaphore(semaphore, submitted);
            gpuDestroySemaphore(semaphore);
            gpuFreePipeline(pipeline);
        }
        gpuFree(device, from);
        gpuFree(device, to);
        gpuFreeDepthStencilState(noDepth);
    }
    gpuDestroyQueue(queue);
    ngapi::destroySurface(window, surface);
    ngapi::destroyWindow(window);
    testWindow.reset();
    gpuDestroyDevice(device);
    test::endValidationCapture();
    gpuDestroyInstance();

    if (test::validationFailed())
    {
        std::cerr << "FAIL [swapchain]: Vulkan validation messages were emitted\n";
        return 1;
    }
    if (failures > 0)
    {
        std::cerr << "FAIL [swapchain]: " << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS [swapchain]\n";
    return 0;
}
