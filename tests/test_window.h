// The window of a test that somebody may see. It says what this is and what it is doing, so that
// nobody has to wonder, and closing it stops the test. What the test shows goes in a window inside
// it, which can change its size as it likes.
#pragma once

#include "MsdfFont.h"
#include "NoGraphicsAPI.h"
#include "window.h"

#include <memory>
#include <string>

class TestWindow
{
public:
    static constexpr int INNER_WIDTH = 760, INNER_HEIGHT = 380; // the most that fits below the text
    // As for Ctrl+C: it didn't fail, but it wasn't finished either.
    static constexpr int EXIT_CODE_CLOSED = 130;

    // `about` is what the test does and how it should look, in one line or two.
    TestWindow(GpuDevice device, const std::string& title, const std::string& about);
    ~TestWindow();
    TestWindow(const TestWindow&) = delete;
    TestWindow& operator=(const TestWindow&) = delete;

    // Opens a window for what the test shows. To be destroyed before this one.
    ngapi::Window* open(int width, int height);
    // To call in every frame. True once the user closed the window, or pressed Escape in it.
    bool closed();
    // Or this one, for a test that has nothing to finish: it ends the program then.
    void stopIfClosed(bool failed);
    // Draws it anew. `doing` can have several lines.
    void show(const std::string& doing);

private:
    GpuDevice device;
    ngapi::Window* window = nullptr;
    std::string title, about;
    GpuSurface surface = nullptr;
    GpuSwapchain swapchain = nullptr;
    GpuQueue queue = nullptr;
    GpuSemaphore semaphore = nullptr;
    uint64_t frame = 0;
    std::unique_ptr<MsdfTextRenderer> text;
    MsdfFont* font = nullptr;
};
