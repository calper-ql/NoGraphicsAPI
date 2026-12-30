#define GPU_EXPOSE_INTERNAL
#include "window.h"
#include "inner_window.h"

// Vulkan only: without GLFW_INCLUDE_NONE, glfw3.h also pulls in GL/gl.h.
#define GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#ifdef NGAPI_WAYLAND
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#ifdef NGAPI_X11
#define GLFW_EXPOSE_NATIVE_X11
#endif
#include <GLFW/glfw3native.h>

#include <array>
#include <cstddef>

namespace ngapi
{
    struct Window
    {
        GLFWwindow* handle = nullptr;
        InnerWindow* inner = nullptr; // instead of `handle`: see createWindowIn
        int width = 0, height = 0;    // of `inner`
        GpuSurface surface = nullptr;
        std::array<bool, static_cast<size_t>(Key::Count)> down{};
        std::array<bool, static_cast<size_t>(Key::Count)> pressed{};
    };

    static int toGlfwKey(Key key)
    {
        switch (key)
        {
        case Key::A:
            return GLFW_KEY_A;
        case Key::S:
            return GLFW_KEY_S;
        case Key::T:
            return GLFW_KEY_T;
        case Key::R:
            return GLFW_KEY_R;
        case Key::X:
            return GLFW_KEY_X;
        case Key::Escape:
            return GLFW_KEY_ESCAPE;
        case Key::Up:
            return GLFW_KEY_UP;
        case Key::Down:
            return GLFW_KEY_DOWN;
        case Key::Left:
            return GLFW_KEY_LEFT;
        case Key::Right:
            return GLFW_KEY_RIGHT;
        default:
            return GLFW_KEY_UNKNOWN;
        }
    }

    Window* createWindow(const char* title, int width, int height)
    {
        glfwInit();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API); // Vulkan; no OpenGL context
        glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);   // samples use a fixed-size swapchain

        Window* window = new Window();
        window->handle = glfwCreateWindow(width, height, title, nullptr, nullptr);
        return window;
    }

    void destroyWindow(Window* window)
    {
        if (window == nullptr)
        {
            return;
        }
        if (window->inner != nullptr)
        {
            destroyInnerWindow(window->inner);
            delete window;
            return;
        }
        if (window->handle != nullptr)
        {
            glfwDestroyWindow(window->handle);
        }
        delete window;
        glfwTerminate();
    }

    // So that the swapchain has the window's size where the surface doesn't report it (Wayland).
    static void updateSurfaceSize(Window* window)
    {
        int width = window->width, height = window->height;
        if (window->inner == nullptr)
        {
            glfwGetFramebufferSize(window->handle, &width, &height);
        }
        gpuSetSurfaceSize(window->surface, static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    }

    void resizeWindow(Window* window, int width, int height)
    {
        if (window->inner != nullptr)
        {
            resizeInnerWindow(window->inner, width, height);
            window->width = width;
            window->height = height;
            return updateSurfaceSize(window);
        }
        glfwSetWindowSize(window->handle, width, height);
    }

    Window* createWindowIn(Window* parent, int x, int y, int width, int height)
    {
        NativeWindow native;
#ifdef NGAPI_WAYLAND
        if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND)
        {
            native = { .waylandDisplay = glfwGetWaylandDisplay(), .waylandSurface = glfwGetWaylandWindow(parent->handle) };
        }
#endif
#ifdef NGAPI_X11
        if (glfwGetPlatform() == GLFW_PLATFORM_X11)
        {
            native = { .x11Display = glfwGetX11Display(), .x11Window = glfwGetX11Window(parent->handle) };
        }
#endif
        InnerWindow* inner = createInnerWindow(native, x, y, width, height);
        return inner != nullptr ? new Window{ .inner = inner, .width = width, .height = height } : nullptr;
    }

    GpuSurface createSurface(Window* window)
    {
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        const auto instance = static_cast<VkInstance>(gpuVulkanInstance());
        if (window->inner != nullptr)
        {
            surface = createInnerSurface(instance, window->inner);
        }
        else
        {
            glfwCreateWindowSurface(instance, window->handle, nullptr, &surface);
        }
        window->surface = gpuCreateSurface(surface);
        updateSurfaceSize(window);
        return window->surface;
    }

    void destroySurface(Window* window, GpuSurface surface)
    {
        // GLFW has no surface-destroy helper; release the VkSurfaceKHR directly,
        // then free the wrapper (gpuDestroySurface only frees the wrapper).
        VkSurfaceKHR vkSurface = static_cast<VkSurfaceKHR>(gpuVulkanSurface(surface));
        vkDestroySurfaceKHR(static_cast<VkInstance>(gpuVulkanInstance()), vkSurface, nullptr);
        gpuDestroySurface(surface);
        window->surface = nullptr;
    }

    void pollEvents(Window* window)
    {
        glfwPollEvents();
        updateSurfaceSize(window);
        for (size_t i = 0; i < window->down.size(); i++)
        {
            bool now = glfwGetKey(window->handle, toGlfwKey(static_cast<Key>(i))) == GLFW_PRESS;
            window->pressed[i] = now && !window->down[i];
            window->down[i] = now;
        }
    }

    bool shouldClose(Window* window)
    {
        return glfwWindowShouldClose(window->handle);
    }

    bool isKeyDown(Window* window, Key key)
    {
        return window->down[static_cast<size_t>(key)];
    }

    bool wasKeyPressed(Window* window, Key key)
    {
        return window->pressed[static_cast<size_t>(key)];
    }
} // namespace ngapi
