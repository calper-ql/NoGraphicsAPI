#include "test_window.h"
#include "test_common.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace
{
    constexpr int WIDTH = 800, HEIGHT = 600;
    constexpr int INNER_X = 20, INNER_Y = 200;
} // namespace

TestWindow::TestWindow(GpuDevice device, const std::string& title, const std::string& about)
    : device(device), title(title),
      about("This is a test of NoGraphicsAPI, a library for drawing with the GPU.\n" + about +
            "\nNothing is wrong with this computer. To stop the test, close this window or press Escape.")
{
    window = ngapi::createWindow(title.c_str(), WIDTH, HEIGHT);
    surface = ngapi::createSurface(window);
    swapchain = gpuCreateSwapchain(device, surface, 0, PRESENT_MODE_MAILBOX); // the test doesn't wait for the display
    queue = gpuCreateQueue(device);
    semaphore = gpuCreateSemaphore(device, 0);
    text = std::make_unique<MsdfTextRenderer>(device, gpuSwapchainDesc(swapchain).format, NGAPI_TEST_SHADER_DIR);
    const std::string inter = std::string(NGAPI_TEST_ASSET_DIR) + "/fonts/Inter/Inter-msdf";
    font = text->loadFont(inter + ".json", inter + ".png");
    show("");
}

TestWindow::~TestWindow()
{
    gpuWaitSemaphore(semaphore, frame);
    text.reset();
    gpuDestroySwapchain(swapchain);
    gpuDestroySemaphore(semaphore);
    gpuDestroyQueue(queue);
    ngapi::destroySurface(window, surface);
    ngapi::destroyWindow(window);
}

ngapi::Window* TestWindow::open(int width, int height)
{
    ngapi::Window* inner = ngapi::createWindowIn(window, INNER_X, INNER_Y, width, height);
    if (inner == nullptr)
    {
        std::cerr << "FAIL [window]: a window can only be inside another one on X11 and Wayland\n";
        std::_Exit(1);
    }
    return inner;
}

bool TestWindow::closed()
{
    ngapi::pollEvents(window);
    return ngapi::shouldClose(window) || ngapi::wasKeyPressed(window, ngapi::Key::Escape);
}

void TestWindow::stopIfClosed(bool failed)
{
    if (closed())
    {
        failed = failed || test::validationFailed();
        std::cout << "stopped: its window was closed. " << (failed ? "Something had failed before that" : "Nothing had failed until then") << std::endl;
        std::_Exit(failed ? 1 : EXIT_CODE_CLOSED);
    }
}

void TestWindow::show(const std::string& doing)
{
    gpuWaitSemaphore(semaphore, frame); // which still used the last text
    GpuTexture image = gpuSwapchainImage(swapchain);
    if (image == nullptr)
    {
        return; // minimized
    }
    const uint3 size = gpuSwapchainDesc(swapchain).dimensions;
    const float scale = std::min(static_cast<float>(size.x) / WIDTH, static_cast<float>(size.y) / HEIGHT); // for a display with many pixels
    const auto add = [&](const std::string& what, float y, float pixels, float4 color)
    { text->addText(font, what, INNER_X * scale, y * scale, pixels * scale, color); };
    text->clear();
    add(title, 42, 26, { 1, 1, 1, 1 });
    add(about, 72, 15, { 0.75f, 0.78f, 0.82f, 1 });
    add(doing, 160, 15, { 0.45f, 0.75f, 1, 1 });
    text->upload();

    GpuCommandBuffer commandBuffer = gpuStartCommandRecording(queue);
    gpuBeginRenderPass(commandBuffer, { .color = { { .texture = image, .loadOp = LOAD_OP_CLEAR, .clearColor = { 0.09f, 0.11f, 0.14f, 1 } } } });
    gpuEndRenderPass(commandBuffer);
    gpuBarrier(commandBuffer, STAGE_RASTER_COLOR_OUT, STAGE_RASTER_COLOR_OUT);
    text->render(commandBuffer, image, size.x, size.y, LOAD_OP_LOAD);
    gpuSubmit(queue, Span<GpuCommandBuffer>(&commandBuffer, 1), semaphore, ++frame);
    gpuPresent(swapchain, semaphore, frame);
}
