#ifndef NGAPI_INNER_WINDOW_H
#define NGAPI_INNER_WINDOW_H

#include <vulkan/vulkan.h>

// A window inside another one. GLFW and SDL have no such thing, so this asks X11 or Wayland.
namespace ngapi
{
    struct NativeWindow // of one of the two
    {
        void* waylandDisplay = nullptr;
        void* waylandSurface = nullptr;
        void* x11Display = nullptr;
        unsigned long x11Window = 0;
    };

    struct InnerWindow;

    // nullptr if this isn't X11 or Wayland.
    InnerWindow* createInnerWindow(const NativeWindow& parent, int x, int y, int width, int height);
    void destroyInnerWindow(InnerWindow* window);
    void resizeInnerWindow(InnerWindow* window, int width, int height);
    VkSurfaceKHR createInnerSurface(VkInstance instance, InnerWindow* window);
} // namespace ngapi

#endif // NGAPI_INNER_WINDOW_H
