// The window of a test that somebody may see. It says what this is and what it is doing, so that
// nobody has to wonder, and closing it stops the test. What the test shows goes inside it, in a
// window from ngapi::createWindowIn, which can change its size as it likes.
#pragma once

#include "MsdfFont.h"
#include "NoGraphicsAPI.h"
#include "window.h"

#include <memory>
#include <string>

class TestWindow
{
public:
    // Where there is no text.
    static constexpr int INNER_X = 20, INNER_Y = 200, INNER_WIDTH = 760, INNER_HEIGHT = 380;
    // As for Ctrl+C: it didn't fail, but it wasn't finished either.
    static constexpr int EXIT_CODE_CLOSED = 130;

    TestWindow(GpuDevice device, const std::string& title, const std::string& about);
    ~TestWindow();
    TestWindow(const TestWindow&) = delete;
    TestWindow& operator=(const TestWindow&) = delete;

    // To call in every frame. True once the user closed the window, or pressed Escape in it.
    bool closed();
    // Draws it anew. `doing` can have several lines.
    void show(const std::string& doing);

    ngapi::Window* window = nullptr;

private:
    GpuDevice device;
    std::string title, about;
    GpuSurface surface = nullptr;
    GpuSwapchain swapchain = nullptr;
    GpuQueue queue = nullptr;
    GpuSemaphore semaphore = nullptr;
    uint64_t frame = 0;
    std::unique_ptr<MsdfTextRenderer> text;
    MsdfFont* font = nullptr;
};
